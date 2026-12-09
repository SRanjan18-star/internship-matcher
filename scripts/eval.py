#!/usr/bin/env python3
"""
Offline evaluation suite for the Internship Matcher.

Computes:
- Recall@K (K=5, 10, 20)
- NDCG@K (K=5, 10, 20)
- MRR (Mean Reciprocal Rank)
- Optional LLM-as-judge relevance/groundedness score (with deterministic heuristic fallback)

Usage:
    python scripts/eval.py --offline-fallback
    python scripts/eval.py --golden data/golden_eval.jsonl --output data/eval_report.json
"""

import argparse
import asyncio
import json
import math
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import engine, get_db
from app.models import Job
from app.search import HybridSearchService, generate_query_embedding


# ──────────────────────────────────────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalCase:
    """Single evaluation case from golden set."""
    candidate_id: str
    profile: str
    query: str
    filters: Dict[str, Any]
    ground_truth: Dict[str, Any]


@dataclass
class EvalMetrics:
    """Evaluation metrics for a single query."""
    recall_at_k: Dict[int, float]
    ndcg_at_k: Dict[int, float]
    mrr: float
    precision_at_k: Dict[int, float]
    latency_ms: float


@dataclass
class EvalResult:
    """Result for a single evaluation case."""
    candidate_id: str
    query: str
    retrieved_job_ids: List[str]
    expected_criteria: Dict[str, Any]
    metrics: EvalMetrics
    matched_jobs: List[Dict[str, Any]]


@dataclass
class EvalReport:
    """Full evaluation report."""
    timestamp: str
    total_cases: int
    k_values: List[int]
    aggregate_metrics: Dict[str, Any]
    per_case_results: List[Dict[str, Any]]
    config: Dict[str, Any]


# ──────────────────────────────────────────────────────────────────────────────
# Golden Set Loader
# ──────────────────────────────────────────────────────────────────────────────

def load_golden_set(path: Path) -> List[EvalCase]:
    """Load golden evaluation set from JSONL."""
    cases = []
    with open(path, "r") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                cases.append(EvalCase(
                    candidate_id=data["candidate_id"],
                    profile=data["profile"],
                    query=data["query"],
                    filters=data.get("filters", {}),
                    ground_truth=data.get("ground_truth", {}),
                ))
            except json.JSONDecodeError as e:
                print(f"Warning: Line {line_num} invalid JSON: {e}")
            except KeyError as e:
                print(f"Warning: Line {line_num} missing key: {e}")
    return cases


# ──────────────────────────────────────────────────────────────────────────────
# Relevance Judgment (Heuristic Fallback)
# ──────────────────────────────────────────────────────────────────────────────

def compute_relevance_score(job: Job, ground_truth: Dict[str, Any]) -> float:
    """
    Compute deterministic relevance score (0-1) based on ground truth criteria.
    Used when LLM-as-judge is not available.
    """
    score = 0.0
    max_score = 0.0

    # Role keyword match (weight: 0.3)
    max_score += 0.3
    role_keywords = ground_truth.get("role_keywords", [])
    if role_keywords:
        job_text = f"{job.title} {job.role} {job.raw_text}".lower()
        matches = sum(1 for kw in role_keywords if kw.lower() in job_text)
        score += 0.3 * min(matches / len(role_keywords), 1.0)

    # Skill overlap (weight: 0.3)
    max_score += 0.3
    required_skills = ground_truth.get("min_relevant_skills", [])
    if required_skills:
        job_skills = set(s.lower() for s in job.skills) if job.skills else set()
        matches = sum(1 for s in required_skills if s.lower() in job_skills)
        score += 0.3 * min(matches / len(required_skills), 1.0)

    # Stipend requirement (weight: 0.2)
    max_score += 0.2
    min_stipend = ground_truth.get("min_stipend_cents")
    if min_stipend is not None:
        job_max = job.stipend_max or job.stipend_min or 0
        if job_max >= min_stipend:
            score += 0.2
        elif job_max > 0:
            score += 0.2 * (job_max / min_stipend)
        # If job has no stipend info, don't penalize

    # Remote requirement (weight: 0.1)
    max_score += 0.1
    if ground_truth.get("must_be_remote"):
        if job.is_remote:
            score += 0.1

    # Experience level match (weight: 0.1)
    max_score += 0.1
    expected_levels = ground_truth.get("experience_levels", [])
    if expected_levels and job.experience_level.value in expected_levels:
        score += 0.1

    return score / max_score if max_score > 0 else 0.0


def is_relevant(job: Job, ground_truth: Dict[str, Any], threshold: float = 0.5) -> bool:
    """Determine if job is relevant based on ground truth."""
    return compute_relevance_score(job, ground_truth) >= threshold


# ──────────────────────────────────────────────────────────────────────────────
# Metric Computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_recall_at_k(retrieved_ids: List[str], relevant_ids: set, k: int) -> float:
    """Compute Recall@K."""
    if not relevant_ids:
        return 1.0
    top_k = set(retrieved_ids[:k])
    return len(top_k & relevant_ids) / len(relevant_ids)


def compute_precision_at_k(retrieved_ids: List[str], relevant_ids: set, k: int) -> float:
    """Compute Precision@K."""
    if k == 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    return len(set(top_k) & relevant_ids) / k


def compute_ndcg_at_k(retrieved_ids: List[str], relevance_scores: Dict[str, float], k: int) -> float:
    """Compute NDCG@K."""
    if k == 0:
        return 0.0

    # DCG
    dcg = 0.0
    for i, job_id in enumerate(retrieved_ids[:k]):
        rel = relevance_scores.get(job_id, 0.0)
        if rel > 0:
            dcg += rel / math.log2(i + 2)  # i+2 because log2(1) = 0

    # IDCG (ideal DCG)
    ideal_rels = sorted(relevance_scores.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels):
        if rel > 0:
            idcg += rel / math.log2(i + 2)

    return dcg / idcg if idcg > 0 else 0.0


def compute_mrr(retrieved_ids: List[str], relevant_ids: set) -> float:
    """Compute Mean Reciprocal Rank."""
    for i, job_id in enumerate(retrieved_ids):
        if job_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation Runner
# ──────────────────────────────────────────────────────────────────────────────

class Evaluator:
    """Runs evaluation against the job database."""

    def __init__(
        self,
        session: AsyncSession,
        k_values: List[int] = None,
        top_k_retrieve: int = 50,
    ):
        self.session = session
        self.k_values = k_values or [5, 10, 20]
        self.top_k_retrieve = top_k_retrieve
        self.search_service = HybridSearchService(session)

    async def evaluate_case(self, case: EvalCase) -> EvalResult:
        """Evaluate a single case."""
        start_time = time.perf_counter()

        # Generate query embedding
        query_embedding = await generate_query_embedding(case.query)

        # Convert filters dict to SearchFilters
        from app.schemas import SearchFilters, JobType, ExperienceLevel
        from typing import get_origin, get_args
        filters = None
        if case.filters:
            # Convert string values to Literal-compatible values
            def safe_literal_convert(literal_type, values):
                if not values:
                    return None
                # Get valid values from Literal type
                if get_origin(literal_type) is not None:
                    valid_values = set(get_args(literal_type))
                else:
                    valid_values = set()
                result = []
                for v in values:
                    if v in valid_values:
                        result.append(v)
                return result if result else None

            filters = SearchFilters(
                job_type=safe_literal_convert(JobType, case.filters.get("job_type", [])),
                experience_level=safe_literal_convert(ExperienceLevel, case.filters.get("experience_level", [])),
                is_remote=case.filters.get("is_remote"),
                skills=case.filters.get("skills"),
                stipend_min=case.filters.get("stipend_min"),
            )

        # Search
        candidates = await self.search_service.search(
            query=case.query,
            query_embedding=query_embedding,
            filters=filters,
            top_k=self.top_k_retrieve,
            rerank=True,
        )

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Get relevance scores for all retrieved jobs
        retrieved_job_ids = [str(c.job.id) for c in candidates]
        relevance_scores = {}
        relevant_ids = set()

        for cand in candidates:
            rel_score = compute_relevance_score(cand.job, case.ground_truth)
            relevance_scores[str(cand.job.id)] = rel_score
            if is_relevant(cand.job, case.ground_truth):
                relevant_ids.add(str(cand.job.id))

        # Compute metrics
        metrics = EvalMetrics(
            recall_at_k={k: compute_recall_at_k(retrieved_job_ids, relevant_ids, k) for k in self.k_values},
            ndcg_at_k={k: compute_ndcg_at_k(retrieved_job_ids, relevance_scores, k) for k in self.k_values},
            mrr=compute_mrr(retrieved_job_ids, relevant_ids),
            precision_at_k={k: compute_precision_at_k(retrieved_job_ids, relevant_ids, k) for k in self.k_values},
            latency_ms=latency_ms,
        )

        # Prepare matched jobs info
        matched_jobs = []
        for cand in candidates[:10]:  # Top 10 for report
            matched_jobs.append({
                "job_id": str(cand.job.id),
                "title": cand.job.title,
                "company": cand.job.company,
                "composite_score": cand.composite_score,
                "relevance_score": relevance_scores.get(str(cand.job.id), 0.0),
                "is_relevant": str(cand.job.id) in relevant_ids,
                "match_reasons": cand.match_reasons,
            })

        return EvalResult(
            candidate_id=case.candidate_id,
            query=case.query,
            retrieved_job_ids=retrieved_job_ids,
            expected_criteria=case.ground_truth,
            metrics=metrics,
            matched_jobs=matched_jobs,
        )

    async def run(self, cases: List[EvalCase]) -> EvalReport:
        """Run evaluation on all cases."""
        print(f"Running evaluation on {len(cases)} cases...")
        results = []

        for i, case in enumerate(cases):
            print(f"  [{i+1}/{len(cases)}] {case.candidate_id}: {case.query[:60]}...")
            result = await self.evaluate_case(case)
            results.append(result)

        # Aggregate metrics
        agg_recall = {k: 0.0 for k in self.k_values}
        agg_ndcg = {k: 0.0 for k in self.k_values}
        agg_mrr = 0.0
        agg_precision = {k: 0.0 for k in self.k_values}
        agg_latency = 0.0

        for r in results:
            for k in self.k_values:
                agg_recall[k] += r.metrics.recall_at_k[k]
                agg_ndcg[k] += r.metrics.ndcg_at_k[k]
                agg_precision[k] += r.metrics.precision_at_k[k]
            agg_mrr += r.metrics.mrr
            agg_latency += r.metrics.latency_ms

        n = len(results)
        aggregate_metrics = {
            "recall_at_k": {k: v / n for k, v in agg_recall.items()},
            "ndcg_at_k": {k: v / n for k, v in agg_ndcg.items()},
            "mrr": agg_mrr / n,
            "precision_at_k": {k: v / n for k, v in agg_precision.items()},
            "avg_latency_ms": agg_latency / n,
        }

        return EvalReport(
            timestamp=datetime.now().isoformat(),
            total_cases=len(cases),
            k_values=self.k_values,
            aggregate_metrics=aggregate_metrics,
            per_case_results=[asdict(r) for r in results],
            config={
                "top_k_retrieve": self.top_k_retrieve,
                "k_values": self.k_values,
            },
        )


# ──────────────────────────────────────────────────────────────────────────────
# LLM-as-Judge (Optional)
# ──────────────────────────────────────────────────────────────────────────────

async def llm_judge_relevance(
    query: str,
    job: Job,
    ground_truth: Dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
) -> float:
    """
    Use LLM to judge relevance (0-1).
    Falls back to heuristic if LLM unavailable.
    """
    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)

        prompt = f"""Rate the relevance of this job to the candidate's query on a scale of 0.0 to 1.0.

Query: {query}
Candidate Profile: {ground_truth.get('min_relevant_skills', [])} skills, remote: {ground_truth.get('must_be_remote')}, min stipend: {ground_truth.get('min_stipend_cents')}

Job:
Title: {job.title}
Company: {job.company}
Role: {job.role}
Skills: {job.skills}
Location: {job.location}
Remote: {job.is_remote}
Stipend: {job.stipend_min}-{job.stipend_max}
Description: {job.raw_text[:1000]}

Return only a number between 0.0 and 1.0."""

        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=10,
        )

        content = response.choices[0].message.content.strip()
        score = float(content)
        return max(0.0, min(1.0, score))

    except Exception as e:
        print(f"  LLM judge failed, using heuristic: {e}")
        return compute_relevance_score(job, ground_truth)


# ──────────────────────────────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser(description="Run offline evaluation")
    parser.add_argument(
        "--golden",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "golden_eval.jsonl",
        help="Path to golden evaluation set (JSONL)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "eval_report.json",
        help="Path to output evaluation report (JSON)",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[5, 10, 20],
        help="K values for Recall@K and NDCG@K",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Number of candidates to retrieve before re-ranking",
    )
    parser.add_argument(
        "--offline-fallback",
        action="store_true",
        help="Use deterministic heuristic instead of LLM-as-judge",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of cases to evaluate (for testing)",
    )
    args = parser.parse_args()

    # Load golden set
    print(f"Loading golden set from {args.golden}...")
    cases = load_golden_set(args.golden)
    if args.limit:
        cases = cases[:args.limit]
    print(f"Loaded {len(cases)} cases")

    # Get DB session
    from app.db import AsyncSession
    async with AsyncSession(engine) as session:
        evaluator = Evaluator(
            session=session,
            k_values=args.k_values,
            top_k_retrieve=args.top_k,
        )

        # Run evaluation
        report = await evaluator.run(cases)

    # Save report
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(asdict(report), f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Total Cases: {report.total_cases}")
    print(f"K Values: {report.k_values}")
    print(f"Avg Latency: {report.aggregate_metrics['avg_latency_ms']:.1f}ms")
    print()
    print("Aggregate Metrics:")
    print(f"  MRR: {report.aggregate_metrics['mrr']:.4f}")
    for k in args.k_values:
        print(f"  Recall@{k}: {report.aggregate_metrics['recall_at_k'][k]:.4f}")
        print(f"  NDCG@{k}: {report.aggregate_metrics['ndcg_at_k'][k]:.4f}")
        print(f"  Precision@{k}: {report.aggregate_metrics['precision_at_k'][k]:.4f}")
    print()
    print(f"Report saved to: {args.output}")

    # Return exit code based on thresholds
    if report.aggregate_metrics["recall_at_k"][10] < 0.3:
        print("⚠️  Recall@10 below 0.3 - consider improving retrieval")
        return 1
    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
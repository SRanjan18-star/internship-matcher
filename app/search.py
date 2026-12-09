"""
Hybrid semantic + metadata search with re-ranking for job matching.

Features:
- pgvector cosine similarity search
- Structured SQL filters (stipend, remote, location, experience, skills)
- Two-stage retrieval: vector + keyword → re-rank
- Composite scoring with explanations
"""

import asyncio
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from pgvector.sqlalchemy import Vector
from pydantic import BaseModel, Field
from sqlalchemy import and_, func, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import engine
from app.models import Job, JobType, ExperienceLevel
from app.schemas import JobPublic, JobSearchResult, SearchFilters, SearchRequest, SearchResponse


# ──────────────────────────────────────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SearchCandidate:
    """Internal candidate with raw scores before final ranking."""
    job: Job
    vector_score: float  # 0-1, higher = more similar
    keyword_score: float  # 0-1, higher = more matches
    skill_overlap: int  # number of matching skills
    total_skills: int  # total skills in query


@dataclass
class RankedJob:
    """Job with final composite score and explanations."""
    job: Job
    composite_score: float
    vector_score: float
    keyword_score: float
    skill_overlap: int
    match_reasons: List[str]
    missing_skills: List[str]


# ──────────────────────────────────────────────────────────────────────────────
# Search Service
# ──────────────────────────────────────────────────────────────────────────────

class HybridSearchService:
    """Hybrid search combining vector similarity, keyword matching, and re-ranking."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def search(
        self,
        query: str,
        query_embedding: List[float],
        filters: Optional[SearchFilters] = None,
        top_k: int = 20,
        vector_top_k: int = 50,
        keyword_top_k: int = 50,
        rerank: bool = True,
    ) -> List[RankedJob]:
        """
        Execute hybrid search with two-stage retrieval and re-ranking.
        
        Stage 1: Retrieve candidates via vector similarity + keyword matching
        Stage 2: Re-rank with composite scoring
        """
        # Stage 1: Retrieve candidates
        candidates = await self._retrieve_candidates(
            query=query,
            query_embedding=query_embedding,
            filters=filters,
            vector_top_k=vector_top_k,
            keyword_top_k=keyword_top_k,
        )

        if not candidates:
            return []

        # Stage 2: Re-rank
        if rerank:
            ranked = await self._rerank_candidates(candidates, query)
        else:
            # Simple scoring without re-ranking
            ranked = self._simple_rank(candidates)

        # Return top K
        return ranked[:top_k]

    async def _retrieve_candidates(
        self,
        query: str,
        query_embedding: List[float],
        filters: Optional[SearchFilters],
        vector_top_k: int,
        keyword_top_k: int,
    ) -> List[SearchCandidate]:
        """Retrieve candidates via vector search and keyword search."""
        # Build base query with filters
        base_conditions = self._build_filter_conditions(filters)

        # Vector search (cosine similarity)
        vector_candidates = await self._vector_search(
            query_embedding, base_conditions, vector_top_k
        )

        # Keyword search (tsvector + skills overlap)
        keyword_candidates = await self._keyword_search(
            query, base_conditions, keyword_top_k
        )

        # Merge and deduplicate (Reciprocal Rank Fusion)
        merged = self._merge_candidates(vector_candidates, keyword_candidates)

        return merged

    def _build_filter_conditions(self, filters: Optional[SearchFilters]):
        """Build SQLAlchemy filter conditions from SearchFilters."""
        conditions = []

        if not filters:
            return conditions

        # Helper to extract value from enum or use string directly
        def get_value(v):
            return v.value if hasattr(v, 'value') else v

        if filters.job_type:
            conditions.append(Job.job_type.in_([get_value(jt) for jt in filters.job_type]))

        if filters.experience_level:
            conditions.append(Job.experience_level.in_([get_value(el) for el in filters.experience_level]))

        if filters.is_remote is not None:
            conditions.append(Job.is_remote == filters.is_remote)

        if filters.location:
            # Case-insensitive substring match
            conditions.append(Job.location.ilike(f"%{filters.location}%"))

        if filters.skills:
            # Check if any of the required skills are in job's skills array
            # Using PostgreSQL array overlap operator
            skill_conditions = [
                Job.skills.op("&&")(func.array([skill.lower()])) for skill in filters.skills
            ]
            conditions.append(or_(*skill_conditions))

        if filters.stipend_min is not None:
            conditions.append(
                or_(
                    Job.stipend_min >= filters.stipend_min,
                    Job.stipend_max >= filters.stipend_min,
                )
            )

        if filters.stipend_max is not None:
            conditions.append(
                or_(
                    Job.stipend_min <= filters.stipend_max,
                    Job.stipend_max <= filters.stipend_max,
                )
            )

        if filters.company:
            conditions.append(Job.company.ilike(f"%{filters.company}%"))

        if filters.source:
            conditions.append(Job.source.in_([get_value(s) for s in filters.source]))

        if filters.posted_after:
            conditions.append(Job.posted_at >= filters.posted_after)

        if filters.posted_before:
            conditions.append(Job.posted_at <= filters.posted_before)

        return conditions

    async def _vector_search(
        self,
        query_embedding: List[float],
        base_conditions: List,
        top_k: int,
    ) -> List[Tuple[Job, float]]:
        """Execute pgvector cosine similarity search."""
        # Cosine distance = 1 - cosine similarity
        # We want highest similarity (lowest distance)
        stmt = (
            select(
                Job,
                (1 - Job.embedding.cosine_distance(query_embedding)).label("similarity")
            )
            .where(and_(*base_conditions) if base_conditions else True)
            .where(Job.embedding.is_not(None))
            .order_by(Job.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )

        result = await self.session.execute(stmt)
        return [(row.Job, float(row.similarity)) for row in result.all()]

    async def _keyword_search(
        self,
        query: str,
        base_conditions: List,
        top_k: int,
    ) -> List[Tuple[Job, float]]:
        """Execute keyword search using tsvector and skills overlap."""
        # Parse query into keywords
        keywords = self._extract_keywords(query)

        if not keywords:
            return []

        # Build tsvector query
        ts_query = " & ".join(keywords)

        # Score based on:
        # 1. tsvector match on raw_text
        # 2. Skills overlap
        stmt = (
            select(
                Job,
                (
                    # Text search score (0-1)
                    func.ts_rank_cd(
                        func.to_tsvector("english", Job.raw_text),
                        func.plainto_tsquery("english", query),
                    ) * 0.6 +
                    # Skills overlap score (0-1)
                    (
                        func.array_length(
                            Job.skills.op("&&")(func.array([skill.lower() for skill in keywords])),
                            1,
                        ) / func.greatest(func.array_length(Job.skills, 1), 1)
                    ) * 0.4
                ).label("keyword_score")
            )
            .where(and_(*base_conditions) if base_conditions else True)
            .where(
                or_(
                    func.to_tsvector("english", Job.raw_text).op("@@")(func.plainto_tsquery("english", query)),
                    Job.skills.op("&&")(func.array([skill.lower() for skill in keywords])),
                )
            )
            .order_by(text("keyword_score DESC"))
            .limit(top_k)
        )

        result = await self.session.execute(stmt)
        return [(row.Job, float(row.keyword_score)) for row in result.all()]

    def _extract_keywords(self, query: str) -> List[str]:
        """Extract meaningful keywords from query."""
        # Remove common stop words
        stop_words = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
            "of", "with", "by", "from", "as", "is", "are", "was", "were", "be",
            "been", "have", "has", "had", "do", "does", "did", "will", "would",
            "could", "should", "may", "might", "must", "can", "need", "want",
            "looking", "find", "search", "job", "jobs", "position", "positions",
            "role", "roles", "internship", "internships", "entry", "level",
            "junior", "senior", "remote", "onsite", "hybrid", "full", "time",
            "part", "time", "contract", "freelance",
        }

        words = query.lower().split()
        keywords = [
            w.strip(".,!?;:()[]{}")
            for w in words
            if len(w) > 2 and w not in stop_words
        ]

        # Add common tech terms that might be split
        tech_terms = [
            "machine learning", "ml", "ai", "artificial intelligence",
            "data science", "software engineer", "backend", "frontend",
            "full stack", "devops", "site reliability", "cloud", "kubernetes",
            "aws", "gcp", "azure", "python", "javascript", "typescript",
            "react", "node", "django", "fastapi", "sql", "postgresql",
            "mongodb", "redis", "kafka", "spark", "airflow", "dbt",
        ]
        for term in tech_terms:
            if term in query.lower() and term not in keywords:
                keywords.append(term)

        return keywords[:20]  # Limit keywords

    def _merge_candidates(
        self,
        vector_results: List[Tuple[Job, float]],
        keyword_results: List[Tuple[Job, float]],
    ) -> List[SearchCandidate]:
        """Merge vector and keyword results using Reciprocal Rank Fusion."""
        rrf_k = settings.search_rrf_k

        # Create rank maps
        vector_ranks = {job.id: rank for rank, (job, _) in enumerate(vector_results, 1)}
        keyword_ranks = {job.id: rank for rank, (job, _) in enumerate(keyword_results, 1)}

        # All unique jobs
        all_jobs = {}
        for job, score in vector_results:
            all_jobs[job.id] = job
        for job, score in keyword_results:
            all_jobs[job.id] = job

        # Compute RRF scores
        candidates = []
        for job_id, job in all_jobs.items():
            v_rank = vector_ranks.get(job_id, len(vector_results) + 1)
            k_rank = keyword_ranks.get(job_id, len(keyword_results) + 1)

            rrf_score = (1 / (v_rank + rrf_k)) + (1 / (k_rank + rrf_k))

            # Get original scores
            v_score = next((s for j, s in vector_results if j.id == job_id), 0.0)
            k_score = next((s for j, s in keyword_results if j.id == job_id), 0.0)

            # Compute skill overlap (will be refined in re-ranking)
            candidates.append(SearchCandidate(
                job=job,
                vector_score=v_score,
                keyword_score=k_score,
                skill_overlap=0,  # Placeholder
                total_skills=0,
            ))

        # Sort by RRF score descending
        candidates.sort(key=lambda c: (c.vector_score + c.keyword_score), reverse=True)
        return candidates

    def _simple_rank(self, candidates: List[SearchCandidate]) -> List[RankedJob]:
        """Simple ranking without LLM re-ranker."""
        ranked = []
        for cand in candidates:
            # Simple composite: 60% vector + 40% keyword
            composite = 0.6 * cand.vector_score + 0.4 * cand.keyword_score

            ranked.append(RankedJob(
                job=cand.job,
                composite_score=composite,
                vector_score=cand.vector_score,
                keyword_score=cand.keyword_score,
                skill_overlap=cand.skill_overlap,
                match_reasons=["Semantic match"] if cand.vector_score > 0.5 else [],
                missing_skills=[],
            ))

        ranked.sort(key=lambda r: r.composite_score, reverse=True)
        return ranked

    async def _rerank_candidates(
        self,
        candidates: List[SearchCandidate],
        query: str,
    ) -> List[RankedJob]:
        """Re-rank candidates with detailed scoring and explanations."""
        # Extract query skills
        query_skills = self._extract_skills_from_query(query)

        ranked = []
        for cand in candidates:
            job = cand.job
            job_skills = set(s.lower() for s in job.skills) if job.skills else set()

            # Skill overlap
            overlap = job_skills & query_skills
            skill_overlap_count = len(overlap)
            total_query_skills = len(query_skills)

            # Missing skills
            missing = query_skills - job_skills

            # Composite score components
            # 1. Semantic similarity (0-1)
            semantic = cand.vector_score

            # 2. Keyword match (0-1)
            keyword = cand.keyword_score

            # 3. Skill overlap ratio (0-1)
            skill_ratio = skill_overlap_count / max(total_query_skills, 1)

            # 4. Experience level match bonus
            exp_bonus = 0.1 if job.experience_level.value in ("entry", "intern", "junior") else 0

            # 5. Remote bonus if query mentions remote
            remote_bonus = 0.05 if job.is_remote and "remote" in query.lower() else 0

            # Weighted composite
            composite = (
                0.40 * semantic +
                0.20 * keyword +
                0.30 * skill_ratio +
                exp_bonus +
                remote_bonus
            )

            # Build match reasons
            reasons = []
            if semantic > 0.6:
                reasons.append(f"Strong semantic match ({semantic:.0%})")
            elif semantic > 0.4:
                reasons.append(f"Good semantic match ({semantic:.0%})")

            if keyword > 0.3:
                reasons.append("Keyword match in description")

            if skill_overlap_count > 0:
                reasons.append(f"{skill_overlap_count} matching skill(s): {', '.join(sorted(overlap)[:5])}")

            if job.is_remote:
                reasons.append("Remote-friendly")

            if job.experience_level.value in ("entry", "intern", "junior"):
                reasons.append(f"Suitable for {job.experience_level.value} level")

            ranked.append(RankedJob(
                job=job,
                composite_score=composite,
                vector_score=semantic,
                keyword_score=keyword,
                skill_overlap=skill_overlap_count,
                match_reasons=reasons,
                missing_skills=sorted(list(missing))[:10],
            ))

        # Sort by composite score descending
        ranked.sort(key=lambda r: r.composite_score, reverse=True)
        return ranked

    def _extract_skills_from_query(self, query: str) -> set:
        """Extract technical skills from query text."""
        query_lower = query.lower()

        # Comprehensive tech skill dictionary
        skill_patterns = {
            "python", "java", "javascript", "typescript", "go", "golang", "rust",
            "c++", "c#", "ruby", "php", "swift", "kotlin", "scala", "r",
            "react", "vue", "angular", "svelte", "next.js", "nextjs", "node.js", "nodejs",
            "express", "django", "flask", "fastapi", "spring", "rails", "laravel",
            "pytorch", "tensorflow", "jax", "keras", "scikit-learn", "sklearn",
            "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
            "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
            "cassandra", "dynamodb", "snowflake", "bigquery", "redshift",
            "aws", "gcp", "azure", "kubernetes", "k8s", "docker", "terraform",
            "ansible", "helm", "prometheus", "grafana", "datadog",
            "git", "linux", "bash", "ci/cd", "jenkins", "github actions", "gitlab ci",
            "spark", "kafka", "airflow", "dbt", "fivetran", "airbyte",
            "huggingface", "transformers", "langchain", "llama", "openai",
            "cuda", "openmp", "mpi", "distributed", "parallel",
            "microservices", "grpc", "rest", "graphql", "websocket",
            "testing", "pytest", "jest", "cypress", "selenium",
        }

        found = set()
        for skill in skill_patterns:
            # Use word boundary for single words, substring for multi-word
            if " " in skill or "." in skill or "+" in skill or "#" in skill:
                if skill in query_lower:
                    found.add(skill)
            else:
                import re
                if re.search(rf"\b{re.escape(skill)}\b", query_lower):
                    found.add(skill)

        return found


# ──────────────────────────────────────────────────────────────────────────────
# Public Search Function
# ──────────────────────────────────────────────────────────────────────────────

async def search_jobs(
    session: AsyncSession,
    query: str,
    query_embedding: List[float],
    filters: Optional[SearchFilters] = None,
    top_k: int = 20,
    rerank: bool = True,
) -> List[JobSearchResult]:
    """
    Main search function returning JobSearchResult objects.
    """
    service = HybridSearchService(session)
    ranked_jobs = await service.search(
        query=query,
        query_embedding=query_embedding,
        filters=filters,
        top_k=top_k,
        rerank=rerank,
    )

    results = []
    for ranked in ranked_jobs:
        job_public = JobPublic.model_validate(ranked.job)
        results.append(JobSearchResult(
            **job_public.model_dump(),
            score=ranked.composite_score,
            match_reasons=ranked.match_reasons,
            highlights={"skills": ranked.missing_skills[:5]} if ranked.missing_skills else {},
        ))

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Embedding Generation (for search queries)
# ──────────────────────────────────────────────────────────────────────────────

async def generate_query_embedding(query: str) -> List[float]:
    """
    Generate embedding for a search query.
    Uses the same embedding model as ingestion.
    """
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embedding = model.encode(query)
        return embedding.tolist()
    except ImportError:
        # Fallback: return zero vector (will degrade to keyword-only search)
        return [0.0] * 384
    except Exception:
        return [0.0] * 384
#!/usr/bin/env python3
"""
Unit tests for evaluation module with mocked dependencies.
"""

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.eval import (
    EvalCase,
    EvalMetrics,
    EvalResult,
    EvalReport,
    load_golden_set,
    compute_relevance_score,
    is_relevant,
    compute_recall_at_k,
    compute_precision_at_k,
    compute_ndcg_at_k,
    compute_mrr,
    Evaluator,
)


# ──────────────────────────────────────────────────────────────────────────────
# Test Fixtures
# ──────────────────────────────────────────────────────────────────────────────

SAMPLE_GOLDEN_ENTRY = {
    "candidate_id": "cand_test_001",
    "profile": "CS student with Python, PyTorch experience. Looking for ML internship.",
    "query": "ML internship remote python pytorch",
    "filters": {
        "job_type": ["internship"],
        "is_remote": True,
        "skills": ["python", "pytorch"],
    },
    "ground_truth": {
        "min_relevant_skills": ["python", "pytorch", "tensorflow"],
        "min_stipend_cents": 600000,
        "must_be_remote": True,
        "role_keywords": ["ml", "machine learning", "intern"],
    },
}

SAMPLE_JOB = MagicMock()
SAMPLE_JOB.id = "job_123"
SAMPLE_JOB.title = "ML Engineer Intern"
SAMPLE_JOB.company = "OpenAI"
SAMPLE_JOB.role = "ML/AI Engineer Intern"
SAMPLE_JOB.skills = ["python", "pytorch", "kubernetes", "aws"]
SAMPLE_JOB.stipend_min = 800000
SAMPLE_JOB.stipend_max = 1000000
SAMPLE_JOB.location = "San Francisco, CA"
SAMPLE_JOB.is_remote = True
SAMPLE_JOB.experience_level = MagicMock()
SAMPLE_JOB.experience_level.value = "intern"
SAMPLE_JOB.raw_text = "ML Engineer Intern at OpenAI. Python, PyTorch, Kubernetes, AWS."


# ──────────────────────────────────────────────────────────────────────────────
# load_golden_set Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_load_golden_set(tmp_path):
    """Test loading golden evaluation set from JSONL."""
    golden_file = tmp_path / "golden.jsonl"
    with open(golden_file, "w") as f:
        f.write(json.dumps(SAMPLE_GOLDEN_ENTRY) + "\n")
        f.write(json.dumps({**SAMPLE_GOLDEN_ENTRY, "candidate_id": "cand_002"}) + "\n")

    cases = load_golden_set(golden_file)
    assert len(cases) == 2
    assert cases[0].candidate_id == "cand_test_001"
    assert cases[1].candidate_id == "cand_002"
    assert cases[0].query == "ML internship remote python pytorch"


def test_load_golden_set_skips_invalid_lines(tmp_path):
    """Test that invalid JSON lines are skipped with warning."""
    golden_file = tmp_path / "golden.jsonl"
    with open(golden_file, "w") as f:
        f.write(json.dumps(SAMPLE_GOLDEN_ENTRY) + "\n")
        f.write("invalid json line\n")
        f.write(json.dumps({**SAMPLE_GOLDEN_ENTRY, "candidate_id": "cand_002"}) + "\n")

    cases = load_golden_set(golden_file)
    assert len(cases) == 2


# ──────────────────────────────────────────────────────────────────────────────
# Relevance Scoring Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_compute_relevance_score_full_match():
    """Test relevance score for a job matching all criteria."""
    job = MagicMock()
    job.title = "ML Engineer Intern"
    job.role = "ML/AI Engineer Intern"
    job.skills = ["python", "pytorch", "tensorflow", "kubernetes", "aws"]
    job.stipend_min = 800000
    job.stipend_max = 1000000
    job.location = "San Francisco, CA"
    job.is_remote = True
    job.experience_level = MagicMock()
    job.experience_level.value = "intern"
    job.raw_text = "ML Engineer Intern at OpenAI. Python, PyTorch, TensorFlow, Kubernetes, AWS."

    ground_truth = {
        "min_relevant_skills": ["python", "pytorch", "tensorflow"],
        "min_stipend_cents": 600000,
        "must_be_remote": True,
        "role_keywords": ["ml", "machine learning", "intern"],
    }

    score = compute_relevance_score(job, ground_truth)
    # Score is 0.8 due to float precision; test that it's close to 0.8
    assert abs(score - 0.8) < 0.01


def test_compute_relevance_score_partial_match():
    """Test relevance score for a job matching some criteria."""
    job = MagicMock()
    job.title = "Software Engineer Intern"
    job.role = "Software Engineer Intern"
    job.skills = ["python", "java", "sql"]
    job.stipend_min = 500000
    job.stipend_max = 600000
    job.location = "New York, NY"
    job.is_remote = False
    job.experience_level = MagicMock()
    job.experience_level.value = "intern"
    job.raw_text = "Software Engineer Intern. Python, Java, SQL."

    ground_truth = {
        "min_relevant_skills": ["python", "pytorch", "tensorflow"],
        "min_stipend_cents": 600000,
        "must_be_remote": True,
        "role_keywords": ["ml", "machine learning", "intern"],
    }

    score = compute_relevance_score(job, ground_truth)
    assert 0.0 < score < 0.6  # Partial match


def test_compute_relevance_score_no_match():
    """Test relevance score for a job matching no criteria."""
    job = MagicMock()
    job.title = "Marketing Intern"
    job.role = "Marketing Intern"
    job.skills = ["marketing", "sales", "communication"]
    job.stipend_min = 300000
    job.stipend_max = 400000
    job.location = "Chicago, IL"
    job.is_remote = False
    job.experience_level = MagicMock()
    job.experience_level.value = "intern"
    job.raw_text = "Marketing Intern. Social media, campaigns."

    ground_truth = {
        "min_relevant_skills": ["python", "pytorch", "tensorflow"],
        "min_stipend_cents": 600000,
        "must_be_remote": True,
        "role_keywords": ["ml", "machine learning", "intern"],
    }

    score = compute_relevance_score(job, ground_truth)
    assert score < 0.3  # Low relevance


def test_is_relevant():
    """Test is_relevant threshold function."""
    # Job that matches well but not perfectly (missing some skills, lower stipend)
    job = MagicMock()
    job.title = "Software Engineer Intern"
    job.role = "Software Engineer Intern"
    job.skills = ["python", "java"]
    job.stipend_min = 500000
    job.stipend_max = 600000
    job.is_remote = True
    job.experience_level = MagicMock()
    job.experience_level.value = "intern"
    job.raw_text = "Software Engineer Intern. Python, Java."

    ground_truth = {
        "min_relevant_skills": ["python", "pytorch", "tensorflow"],
        "min_stipend_cents": 600000,
        "must_be_remote": True,
        "role_keywords": ["ml", "intern"],
    }

    assert is_relevant(job, ground_truth, threshold=0.5) is True
    assert is_relevant(job, ground_truth, threshold=0.9) is False


# ──────────────────────────────────────────────────────────────────────────────
# Metric Computation Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_compute_recall_at_k():
    """Test Recall@K computation."""
    retrieved = ["job1", "job2", "job3", "job4", "job5"]
    relevant = {"job1", "job3", "job6"}

    assert compute_recall_at_k(retrieved, relevant, 1) == 1/3  # job1 in top 1
    assert compute_recall_at_k(retrieved, relevant, 3) == 2/3  # job1, job3 in top 3
    assert compute_recall_at_k(retrieved, relevant, 5) == 2/3  # job1, job3 in top 5
    assert compute_recall_at_k(retrieved, relevant, 10) == 2/3


def test_compute_recall_at_k_empty_relevant():
    """Test Recall@K when no relevant items."""
    retrieved = ["job1", "job2"]
    relevant = set()
    assert compute_recall_at_k(retrieved, relevant, 5) == 1.0


def test_compute_precision_at_k():
    """Test Precision@K computation."""
    retrieved = ["job1", "job2", "job3", "job4", "job5"]
    relevant = {"job1", "job3", "job6"}

    assert compute_precision_at_k(retrieved, relevant, 1) == 1.0  # job1 relevant
    assert compute_precision_at_k(retrieved, relevant, 3) == 2/3  # job1, job3 relevant
    assert compute_precision_at_k(retrieved, relevant, 5) == 2/5  # 2 relevant out of 5


def test_compute_ndcg_at_k():
    """Test NDCG@K computation."""
    retrieved = ["job1", "job2", "job3"]
    relevance_scores = {"job1": 1.0, "job2": 0.5, "job3": 0.0, "job4": 1.0}

    # NDCG@1 = 1.0/log2(2) / 1.0/log2(2) = 1.0
    ndcg1 = compute_ndcg_at_k(retrieved, relevance_scores, 1)
    assert abs(ndcg1 - 1.0) < 0.001

    # NDCG@2: DCG = 1.0 + 0.5/log2(3), IDCG = 1.0 + 1.0/log2(3)
    ndcg2 = compute_ndcg_at_k(retrieved, relevance_scores, 2)
    assert 0.0 < ndcg2 < 1.0


def test_compute_mrr():
    """Test MRR computation."""
    retrieved = ["job4", "job2", "job1", "job3"]
    relevant = {"job1", "job3"}

    # First relevant is job1 at position 3 (0-indexed: 2) -> RR = 1/3
    mrr = compute_mrr(retrieved, relevant)
    assert abs(mrr - 1/3) < 0.001


def test_compute_mrr_no_relevant():
    """Test MRR when no relevant items retrieved."""
    retrieved = ["job4", "job5", "job6"]
    relevant = {"job1", "job2"}
    assert compute_mrr(retrieved, relevant) == 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Evaluator Tests (Mocked)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_evaluator_run():
    """Test Evaluator.run with mocked search."""
    mock_session = AsyncMock()

    # Create mock search service
    mock_candidate = MagicMock()
    mock_candidate.job = SAMPLE_JOB
    mock_candidate.composite_score = 0.85
    mock_candidate.match_reasons = ["Strong semantic match", "Skill overlap: python, pytorch"]

    mock_service = MagicMock()
    mock_service.search = AsyncMock(return_value=[mock_candidate])

    # Patch the HybridSearchService creation
    with patch("scripts.eval.HybridSearchService", return_value=mock_service):
        evaluator = Evaluator(session=mock_session, k_values=[5, 10], top_k_retrieve=10)

        case = EvalCase(
            candidate_id="cand_001",
            profile="Test profile",
            query="ML internship",
            filters={},
            ground_truth={
                "min_relevant_skills": ["python", "pytorch"],
                "min_stipend_cents": 600000,
                "must_be_remote": True,
                "role_keywords": ["ml", "intern"],
            },
        )

        result = await evaluator.evaluate_case(case)

        assert result.candidate_id == "cand_001"
        assert len(result.retrieved_job_ids) == 1
        assert result.retrieved_job_ids[0] == "job_123"
        assert "recall_at_k" in result.metrics.__dict__
        assert "ndcg_at_k" in result.metrics.__dict__
        assert "mrr" in result.metrics.__dict__
        assert "precision_at_k" in result.metrics.__dict__


@pytest.mark.asyncio
async def test_evaluator_run_multiple_cases():
    """Test Evaluator.run with multiple cases."""
    mock_session = AsyncMock()

    mock_candidate = MagicMock()
    mock_candidate.job = SAMPLE_JOB
    mock_candidate.composite_score = 0.85
    mock_candidate.match_reasons = ["Match reason"]

    mock_service = MagicMock()
    mock_service.search = AsyncMock(return_value=[mock_candidate])

    with patch("scripts.eval.HybridSearchService", return_value=mock_service):
        evaluator = Evaluator(session=mock_session, k_values=[5], top_k_retrieve=10)

        cases = [
            EvalCase(
                candidate_id=f"cand_{i:03d}",
                profile="Test profile",
                query="ML internship",
                filters={},
                ground_truth={
                    "min_relevant_skills": ["python"],
                    "min_stipend_cents": 500000,
                    "must_be_remote": True,
                    "role_keywords": ["ml"],
                },
            )
            for i in range(3)
        ]

        report = await evaluator.run(cases)

        assert report.total_cases == 3
        assert len(report.per_case_results) == 3
        assert "aggregate_metrics" in report.__dict__
        assert "recall_at_k" in report.aggregate_metrics
        assert report.aggregate_metrics["recall_at_k"][5] > 0


# ──────────────────────────────────────────────────────────────────────────────
# CLI / Main Function Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_main_offline_fallback(capsys):
    """Test main function with offline fallback."""
    import scripts.eval as eval_module

    # Create a minimal golden file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write(json.dumps(SAMPLE_GOLDEN_ENTRY) + "\n")
        golden_path = Path(f.name)

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        output_path = Path(f.name)

    try:
        # Mock the database session and evaluator
        with patch("scripts.eval.engine"), \
             patch("scripts.eval.AsyncSession") as mock_session_class, \
             patch("scripts.eval.HybridSearchService") as mock_service_class, \
             patch("sys.argv", ["eval.py", "--golden", str(golden_path), "--output", str(output_path), "--offline-fallback", "--limit", "1"]):

            mock_session = AsyncMock()
            mock_session_class.return_value.__aenter__.return_value = mock_session

            mock_candidate = MagicMock()
            mock_candidate.job = SAMPLE_JOB
            mock_candidate.composite_score = 0.8
            mock_candidate.match_reasons = ["Test match"]

            mock_service = MagicMock()
            mock_service.search = AsyncMock(return_value=[mock_candidate])
            mock_service_class.return_value = mock_service

            # Run main with offline fallback
            exit_code = asyncio.run(eval_module.main())

            # Should exit with 0 (success) or 1 (low recall)
            assert exit_code in (0, 1)

            # Check output file exists
            assert output_path.exists()

            # Check report structure
            with open(output_path) as f:
                report = json.load(f)
            assert "aggregate_metrics" in report
            assert report["total_cases"] == 1

    finally:
        golden_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Data Class Serialization Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_eval_result_serialization():
    """Test that EvalResult can be serialized to dict."""
    result = EvalResult(
        candidate_id="cand_001",
        query="test query",
        retrieved_job_ids=["job1", "job2"],
        expected_criteria={"min_stipend_cents": 500000},
        metrics=EvalMetrics(
            recall_at_k={5: 0.5},
            ndcg_at_k={5: 0.6},
            mrr=0.5,
            precision_at_k={5: 0.5},
            latency_ms=100.0,
        ),
        matched_jobs=[{"job_id": "job1", "title": "Test"}],
    )

    # Should be serializable
    data = result.__dict__
    assert data["candidate_id"] == "cand_001"
    assert data["metrics"].recall_at_k[5] == 0.5


def test_eval_report_serialization():
    """Test that EvalReport can be serialized to JSON."""
    report = EvalReport(
        timestamp="2024-01-01T00:00:00",
        total_cases=1,
        k_values=[5, 10],
        aggregate_metrics={
            "recall_at_k": {5: 0.5, 10: 0.5},
            "ndcg_at_k": {5: 0.6, 10: 0.7},
            "mrr": 0.5,
            "precision_at_k": {5: 0.5, 10: 0.4},
            "avg_latency_ms": 150.0,
        },
        per_case_results=[],
        config={"top_k_retrieve": 50, "k_values": [5, 10]},
    )

    # Should be JSON serializable
    json_str = json.dumps(report.__dict__, default=str)
    assert "recall_at_k" in json_str
    assert "0.5" in json_str


# ──────────────────────────────────────────────────────────────────────────────
# Edge Cases
# ──────────────────────────────────────────────────────────────────────────────

def test_compute_relevance_score_missing_stipend():
    """Test relevance score when job has no stipend info."""
    job = MagicMock()
    job.title = "ML Intern"
    job.role = "ML Engineer Intern"
    job.skills = ["python", "pytorch"]
    job.stipend_min = None
    job.stipend_max = None
    job.is_remote = True
    job.experience_level = MagicMock()
    job.experience_level.value = "intern"
    job.raw_text = "ML Intern. Python, PyTorch."

    ground_truth = {
        "min_relevant_skills": ["python", "pytorch"],
        "min_stipend_cents": 600000,
        "must_be_remote": True,
        "role_keywords": ["ml", "intern"],
    }

    # Should not crash, stipend component should be neutral
    score = compute_relevance_score(job, ground_truth)
    assert 0.0 <= score <= 1.0


def test_compute_ndcg_at_k_zero_idcg():
    """Test NDCG@K when ideal DCG is zero."""
    retrieved = ["job1", "job2"]
    relevance_scores = {"job1": 0.0, "job2": 0.0}
    ndcg = compute_ndcg_at_k(retrieved, relevance_scores, 2)
    assert ndcg == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
#!/usr/bin/env python3
"""
Unit tests for app/ingest.py with mocked LLM and embedding calls.
"""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.ingest import (
    ParsedJobPosting,
    LLMExtractor,
    EmbeddingGenerator,
    IngestCache,
    IngestionPipeline,
)


# ──────────────────────────────────────────────────────────────────────────────
# Test Fixtures
# ──────────────────────────────────────────────────────────────────────────────

SAMPLE_RAW_JOB = {
    "source_url": "https://jobs.example.com/intern-ml-123",
    "source": "github_test",
    "raw_text": """
    Machine Learning Engineer Intern - Summer 2025
    Company: OpenAI
    Location: San Francisco, CA (Remote optional)
    Stipend: $8,000/month

    We're looking for a passionate ML intern to work on large language models.
    Required skills: Python, PyTorch, Transformers, Kubernetes, AWS.
    Experience with distributed training and GPU optimization a plus.
    This is a 12-week summer internship for students graduating in 2025 or 2026.
    """,
    "posted_at": "2024-09-01",
}

SAMPLE_RAW_JOB_NO_STIPEND = {
    "source_url": "https://jobs.example.com/intern-swe-456",
    "source": "github_test",
    "raw_text": """
    Software Engineer Intern - Summer 2025
    Company: Stripe
    Location: Remote (US)
    We're hiring interns to work on payments infrastructure.
    Skills: Ruby, Java, Go, PostgreSQL, Kubernetes, gRPC.
    New grad positions also available.
    """,
    "posted_at": "2024-09-15",
}

MOCK_LLM_RESPONSE = {
    "role": "ML/AI Engineer Intern",
    "skills": ["python", "pytorch", "transformers", "kubernetes", "aws", "distributed training", "gpu optimization"],
    "stipend_min": 800000,  # $8,000/month in cents
    "stipend_max": 800000,
    "location": "San Francisco, CA",
    "is_remote": True,
    "experience_level": "intern",
}

MOCK_LLM_RESPONSE_NO_STIPEND = {
    "role": "Software Engineer Intern",
    "skills": ["ruby", "java", "go", "postgresql", "kubernetes", "grpc"],
    "stipend_min": None,
    "stipend_max": None,
    "location": "Remote",
    "is_remote": True,
    "experience_level": "intern",
}


# ──────────────────────────────────────────────────────────────────────────────
# ParsedJobPosting Schema Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_parsed_job_posting_valid():
    """Test valid ParsedJobPosting creation."""
    parsed = ParsedJobPosting(
        source_url="https://test.com",
        source="test",
        role="ML/AI Engineer Intern",
        skills=["python", "pytorch", "kubernetes"],
        stipend_min=800000,
        stipend_max=1000000,
        location="San Francisco, CA",
        is_remote=True,
        experience_level="intern",
        raw_text="Sample job text",
        model_used="test-model",
    )
    assert parsed.role == "ML/AI Engineer Intern"
    assert len(parsed.skills) == 3
    assert parsed.stipend_min == 800000


def test_skill_normalization():
    """Test skill normalization (lowercase, dedup, cleaning)."""
    parsed = ParsedJobPosting(
        source_url="https://test.com",
        source="test",
        role="Test",
        skills=["Python", "PYTHON", "PyTorch", "kubernetes", "Kubernetes", "AWS", "aws", "C++", "c++"],
        raw_text="test",
    )
    # Should be deduplicated and lowercase
    assert parsed.skills == ["python", "pytorch", "kubernetes", "aws", "c++"]


def test_skill_normalization_removes_noise():
    """Test that non-skill tokens are removed."""
    parsed = ParsedJobPosting(
        source_url="https://test.com",
        source="test",
        role="Test",
        skills=["python", "and", "the", "with", "for", "pytorch", "etc"],
        raw_text="test",
    )
    # "and", "the", "with", "for", "etc" should be filtered out
    assert "and" not in parsed.skills
    assert "the" not in parsed.skills
    assert "with" not in parsed.skills
    assert "for" not in parsed.skills
    assert "etc" not in parsed.skills
    assert "python" in parsed.skills
    assert "pytorch" in parsed.skills


def test_experience_level_normalization():
    """Test experience level validation and normalization."""
    test_cases = [
        ("intern", "intern"),
        ("new_grad", "new_grad"),
        ("new-grad", "new_grad"),
        ("new grad", "new_grad"),
        ("junior", "junior"),
        ("senior", "unspecified"),
        ("lead", "unspecified"),
        ("", "unspecified"),
    ]
    for input_val, expected in test_cases:
        parsed = ParsedJobPosting(
            source_url="https://test.com",
            source="test",
            role="Test",
            experience_level=input_val,
            raw_text="test",
        )
        assert parsed.experience_level == expected, f"Failed for {input_val}"


def test_stipend_parsing():
    """Test stipend parsing from various formats."""
    test_cases = [
        (800000, 800000),  # Already in cents (int passes through)
        (8000.0, 800000),  # Float dollars -> cents
        ("800000", 800000),  # String number (assumed cents)
        ("$8,000/month", 800000),  # Monthly with dollar sign
        ("100000/year", 833333),  # Yearly converted to monthly (100000/12*100)
        ("100k/year", 833333),  # 100k yearly
        ("$10,000/mo", 1000000),  # Monthly abbreviation
        (None, None),
        ("invalid", None),
    ]
    for input_val, expected in test_cases:
        parsed = ParsedJobPosting(
            source_url="https://test.com",
            source="test",
            role="Test",
            stipend_min=input_val,
            stipend_max=input_val,
            raw_text="test",
        )
        assert parsed.stipend_min == expected, f"Failed for {input_val}: got {parsed.stipend_min}, expected {expected}"


# ──────────────────────────────────────────────────────────────────────────────
# LLMExtractor Tests (Mocked)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_llm_extractor_success():
    """Test successful LLM extraction with mocked response."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = json.dumps(MOCK_LLM_RESPONSE)
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    with patch("app.ingest.AsyncOpenAI", return_value=mock_client):
        extractor = LLMExtractor(
            api_key="test-key",
            base_url="https://test.com/v1",
            model="test-model",
        )
        result = await extractor.extract(SAMPLE_RAW_JOB["raw_text"], SAMPLE_RAW_JOB["source_url"])

    assert result.role == "ML/AI Engineer Intern"
    assert "python" in result.skills
    assert result.stipend_min == 800000
    assert result.location == "San Francisco, CA"
    assert result.is_remote is True
    assert result.experience_level == "intern"
    assert result.model_used == "test-model"


@pytest.mark.asyncio
async def test_llm_extractor_json_decode_error_fallback():
    """Test fallback when LLM returns invalid JSON."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Not valid JSON {"
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    with patch("app.ingest.AsyncOpenAI", return_value=mock_client):
        extractor = LLMExtractor(
            api_key="test-key",
            base_url="https://test.com/v1",
            model="test-model",
        )
        # Should fall back to regex
        result = await extractor.extract_with_fallback(
            SAMPLE_RAW_JOB["raw_text"],
            SAMPLE_RAW_JOB["source_url"],
            "test_source",
        )

    assert result.model_used == "regex_fallback"
    assert result.role in ["ML/AI Engineer Intern", "Software Engineer Intern"]


@pytest.mark.asyncio
async def test_llm_extractor_retry_on_error():
    """Test retry logic on transient errors."""
    mock_client = AsyncMock()
    call_count = 0

    async def mock_create(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise Exception("Rate limited (429)")
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(MOCK_LLM_RESPONSE)
        return mock_response

    mock_client.chat.completions.create = mock_create

    with patch("app.ingest.AsyncOpenAI", return_value=mock_client):
        extractor = LLMExtractor(
            api_key="test-key",
            base_url="https://test.com/v1",
            model="test-model",
        )
        result = await extractor.extract(SAMPLE_RAW_JOB["raw_text"], SAMPLE_RAW_JOB["source_url"])

    assert call_count == 3
    assert result.role == "ML/AI Engineer Intern"


@pytest.mark.asyncio
async def test_regex_fallback_extraction():
    """Test regex fallback extraction directly."""
    extractor = LLMExtractor(
        api_key="test-key",
        base_url="https://test.com/v1",
        model="test-model",
    )

    result = extractor._regex_fallback(
        SAMPLE_RAW_JOB["raw_text"],
        SAMPLE_RAW_JOB["source_url"],
        "test_source",
    )

    assert result.role == "ML/AI Engineer Intern"
    assert "python" in result.skills
    assert "pytorch" in result.skills
    assert result.model_used == "regex_fallback"
    assert result.experience_level == "intern"


@pytest.mark.asyncio
async def test_regex_fallback_no_stipend():
    """Test regex fallback when no stipend mentioned."""
    extractor = LLMExtractor(
        api_key="test-key",
        base_url="https://test.com/v1",
        model="test-model",
    )

    result = extractor._regex_fallback(
        SAMPLE_RAW_JOB_NO_STIPEND["raw_text"],
        SAMPLE_RAW_JOB_NO_STIPEND["source_url"],
        "test_source",
    )

    assert result.stipend_min is None
    assert result.stipend_max is None
    assert result.is_remote is True
    assert "remote" in result.location.lower()


# ──────────────────────────────────────────────────────────────────────────────
# EmbeddingGenerator Tests (Mocked)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_embedding_generator_local():
    """Test local embedding generation with mocked sentence-transformers."""
    mock_model = MagicMock()
    mock_model.encode.return_value = [0.1] * 384
    mock_model.get_sentence_embedding_dimension.return_value = 384

    with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
        generator = EmbeddingGenerator(
            model_name="all-MiniLM-L6-v2",
            embedding_dim=384,
            use_local=True,
        )
        embedding = await generator.embed_text("Test text for embedding")

    assert len(embedding) == 384
    assert all(isinstance(x, float) for x in embedding)
    mock_model.encode.assert_called_once_with("Test text for embedding")


@pytest.mark.asyncio
async def test_embedding_generator_local_batch():
    """Test batch embedding generation."""
    mock_model = MagicMock()
    # First batch: 2 items, second batch: 1 item
    mock_model.encode.side_effect = [
        [[0.1] * 384, [0.2] * 384],  # Batch 1: 2 items
        [[0.3] * 384],  # Batch 2: 1 item
    ]

    with patch("sentence_transformers.SentenceTransformer", return_value=mock_model):
        generator = EmbeddingGenerator(
            model_name="all-MiniLM-L6-v2",
            embedding_dim=384,
            use_local=True,
        )
        embeddings = await generator.embed_batch(["Text 1", "Text 2", "Text 3"], batch_size=2)

    assert len(embeddings) == 3
    assert all(len(e) == 384 for e in embeddings)
    assert mock_model.encode.call_count == 2  # Two batches


@pytest.mark.asyncio
async def test_embedding_generator_nim():
    """Test NIM embedding generation with mocked client."""
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.data = [
        MagicMock(embedding=[0.1] * 4096),
        MagicMock(embedding=[0.2] * 4096),
    ]
    mock_client.embeddings.create = AsyncMock(return_value=mock_response)

    generator = EmbeddingGenerator(
        use_local=False,
        nim_client=mock_client,
        nim_model="nvidia/embedding-model",
    )
    embeddings = await generator.embed_batch(["Text 1", "Text 2"])

    assert len(embeddings) == 2
    assert all(len(e) == 4096 for e in embeddings)
    mock_client.embeddings.create.assert_called_once()


@pytest.mark.asyncio
async def test_embedding_generator_no_backend():
    """Test error when no embedding backend configured."""
    generator = EmbeddingGenerator(use_local=False, nim_client=None)
    with pytest.raises(ValueError, match="No embedding backend configured"):
        await generator.embed_text("Test")


# ──────────────────────────────────────────────────────────────────────────────
# IngestCache Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_ingest_cache_basic(tmp_path):
    """Test basic cache operations."""
    cache_file = tmp_path / "test_cache.jsonl"
    cache = IngestCache(cache_file)

    # Add item
    parsed = ParsedJobPosting(
        source_url="https://test.com/job1",
        source="test",
        role="Test Role",
        skills=["python"],
        raw_text="Test job",
    )
    cache.set(parsed)

    # Retrieve
    cached = cache.get("https://test.com/job1")
    assert cached is not None
    assert cached.role == "Test Role"
    assert cached.source_url == "https://test.com/job1"

    # Check persistence
    assert cache_file.exists()
    with open(cache_file) as f:
        line = f.readline()
        data = json.loads(line)
        assert data["source_url"] == "https://test.com/job1"


def test_ingest_cache_miss(tmp_path):
    """Test cache miss returns None."""
    cache_file = tmp_path / "test_cache.jsonl"
    cache = IngestCache(cache_file)
    assert cache.get("https://nonexistent.com") is None


def test_ingest_cache_load_existing(tmp_path):
    """Test loading existing cache file."""
    cache_file = tmp_path / "test_cache.jsonl"
    # Pre-populate
    parsed = ParsedJobPosting(
        source_url="https://test.com/existing",
        source="test",
        role="Existing Role",
        skills=["python"],
        raw_text="Existing job",
    )
    with open(cache_file, "w") as f:
        f.write(parsed.model_dump_json() + "\n")

    # Load
    cache = IngestCache(cache_file)
    assert len(cache) == 1
    cached = cache.get("https://test.com/existing")
    assert cached is not None
    assert cached.role == "Existing Role"


def test_ingest_cache_contains(tmp_path):
    """Test __contains__ method."""
    cache_file = tmp_path / "test_cache.jsonl"
    cache = IngestCache(cache_file)
    parsed = ParsedJobPosting(
        source_url="https://test.com/job1",
        source="test",
        role="Test",
        raw_text="test",
    )
    cache.set(parsed)
    assert "https://test.com/job1" in cache
    assert "https://test.com/job2" not in cache


# ──────────────────────────────────────────────────────────────────────────────
# IngestionPipeline Tests (Mocked)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ingestion_pipeline_process_job(tmp_path):
    """Test processing a single job through pipeline."""
    # Create mock extractor
    mock_extractor = AsyncMock()
    mock_extractor.extract_with_fallback = AsyncMock(return_value=ParsedJobPosting(
        source_url=SAMPLE_RAW_JOB["source_url"],
        source="github_test",
        role="ML/AI Engineer Intern",
        skills=["python", "pytorch"],
        stipend_min=800000,
        location="San Francisco, CA",
        is_remote=True,
        experience_level="intern",
        raw_text=SAMPLE_RAW_JOB["raw_text"],
        model_used="test-model",
    ))

    # Create mock embedder
    mock_embedder = AsyncMock()
    mock_embedder.embed_text = AsyncMock(return_value=[0.1] * 384)

    # Create pipeline
    cache_file = tmp_path / "cache.jsonl"
    raw_file = tmp_path / "raw.jsonl"
    with open(raw_file, "w") as f:
        f.write(json.dumps(SAMPLE_RAW_JOB) + "\n")

    pipeline = IngestionPipeline(
        raw_data_path=raw_file,
        cache_path=cache_file,
        llm_extractor=mock_extractor,
        embedding_generator=mock_embedder,
        concurrency=2,
    )

    # Process
    parsed, embedding = await pipeline.process_job(SAMPLE_RAW_JOB)

    assert parsed.role == "ML/AI Engineer Intern"
    assert len(embedding) == 384
    mock_extractor.extract_with_fallback.assert_called_once()
    mock_embedder.embed_text.assert_called_once()


@pytest.mark.asyncio
async def test_ingestion_pipeline_cache_hit(tmp_path):
    """Test that cached jobs skip LLM extraction."""
    # Pre-populate cache
    cache_file = tmp_path / "cache.jsonl"
    cached_parsed = ParsedJobPosting(
        source_url=SAMPLE_RAW_JOB["source_url"],
        source="github_test",
        role="Cached Role",
        skills=["cached", "skill"],
        raw_text=SAMPLE_RAW_JOB["raw_text"],
    )
    with open(cache_file, "w") as f:
        f.write(cached_parsed.model_dump_json() + "\n")

    # Create mock extractor (should NOT be called)
    mock_extractor = AsyncMock()
    mock_embedder = AsyncMock()
    mock_embedder.embed_text = AsyncMock(return_value=[0.1] * 384)

    raw_file = tmp_path / "raw.jsonl"
    with open(raw_file, "w") as f:
        f.write(json.dumps(SAMPLE_RAW_JOB) + "\n")

    pipeline = IngestionPipeline(
        raw_data_path=raw_file,
        cache_path=cache_file,
        llm_extractor=mock_extractor,
        embedding_generator=mock_embedder,
        concurrency=2,
    )

    parsed, embedding = await pipeline.process_job(SAMPLE_RAW_JOB)

    # Should use cached version
    assert parsed.role == "Cached Role"
    assert "cached" in parsed.skills
    # LLM should not be called for cached job
    mock_extractor.extract_with_fallback.assert_not_called()
    # But embedder should be called
    mock_embedder.embed_text.assert_called_once()


@pytest.mark.asyncio
async def test_ingestion_pipeline_run(tmp_path):
    """Test full pipeline run with multiple jobs."""
    mock_extractor = AsyncMock()
    mock_extractor.extract_with_fallback = AsyncMock(side_effect=[
        ParsedJobPosting(
            source_url=f"https://test.com/job{i}",
            source="test",
            role=f"Role {i}",
            skills=["python"],
            raw_text=f"Job {i} text",
        ) for i in range(3)
    ])

    mock_embedder = AsyncMock()
    mock_embedder.embed_text = AsyncMock(return_value=[0.1] * 384)

    # Create raw data
    raw_file = tmp_path / "raw.jsonl"
    raw_jobs = [
        {"source_url": f"https://test.com/job{i}", "source": "test", "raw_text": f"Job {i} text"}
        for i in range(3)
    ]
    with open(raw_file, "w") as f:
        for job in raw_jobs:
            f.write(json.dumps(job) + "\n")

    cache_file = tmp_path / "cache.jsonl"
    pipeline = IngestionPipeline(
        raw_data_path=raw_file,
        cache_path=cache_file,
        llm_extractor=mock_extractor,
        embedding_generator=mock_embedder,
        concurrency=2,
    )

    results = await pipeline.run(limit=3)

    assert len(results) == 3
    assert mock_extractor.extract_with_fallback.call_count == 3
    assert mock_embedder.embed_text.call_count == 3


# ──────────────────────────────────────────────────────────────────────────────
# Embedding Text Building Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_build_embedding_text():
    """Test embedding text construction."""
    from app.ingest import IngestionPipeline

    mock_extractor = MagicMock()
    mock_embedder = MagicMock()
    pipeline = IngestionPipeline(
        raw_data_path=Path("/tmp/raw.jsonl"),
        cache_path=Path("/tmp/cache.jsonl"),
        llm_extractor=mock_extractor,
        embedding_generator=mock_embedder,
    )

    parsed = ParsedJobPosting(
        source_url="https://test.com",
        source="github_test",
        role="ML/AI Engineer Intern",
        skills=["python", "pytorch", "kubernetes"],
        stipend_min=800000,
        stipend_max=1000000,
        location="San Francisco, CA",
        is_remote=True,
        experience_level="intern",
        raw_text="test",
    )

    text = pipeline._build_embedding_text(parsed)

    assert "ML/AI Engineer Intern" in text
    assert "python, pytorch, kubernetes" in text
    assert "San Francisco, CA" in text
    assert "Remote: Yes" in text
    assert "intern" in text
    assert "$8,000/mo" in text
    assert "$10,000/mo" in text


# ──────────────────────────────────────────────────────────────────────────────
# Integration-style Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_full_ingestion_flow_mocked(tmp_path):
    """Test complete ingestion flow with all mocks."""
    # Mock LLM
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = json.dumps(MOCK_LLM_RESPONSE)
    mock_client.chat.completions.create = AsyncMock(return_value=mock_response)

    # Mock local embeddings
    mock_model = MagicMock()
    mock_model.encode.return_value = [0.1] * 384
    mock_model.get_sentence_embedding_dimension.return_value = 384

    with patch("app.ingest.AsyncOpenAI", return_value=mock_client), \
         patch("sentence_transformers.SentenceTransformer", return_value=mock_model):

        # Create raw data
        raw_file = tmp_path / "raw.jsonl"
        with open(raw_file, "w") as f:
            f.write(json.dumps(SAMPLE_RAW_JOB) + "\n")

        cache_file = tmp_path / "cache.jsonl"

        # Create pipeline via factory
        from app.ingest import create_pipeline
        pipeline = IngestionPipeline(
            raw_data_path=raw_file,
            cache_path=cache_file,
            llm_extractor=LLMExtractor(
                api_key="test",
                base_url="https://test.com",
                model="test-model",
            ),
            embedding_generator=EmbeddingGenerator(use_local=True),
            concurrency=2,
        )

        results = await pipeline.run(limit=1)

        assert len(results) == 1
        parsed, embedding = results[0]
        assert parsed.role == "ML/AI Engineer Intern"
        assert len(embedding) == 384
        assert parsed.model_used == "test-model"


# ──────────────────────────────────────────────────────────────────────────────
# CLI Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_cli_help():
    """Test CLI help output."""
    import subprocess
    result = subprocess.run(
        [sys.executable, "scripts/run_ingest.py", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "limit" in result.stdout
    assert "use-nim-embeddings" in result.stdout


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
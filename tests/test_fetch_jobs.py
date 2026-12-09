#!/usr/bin/env python3
"""
Unit tests for fetch_jobs.py using mocked HTTP responses.
Tests don't depend on live internet.
"""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from fetch_jobs import (
    FetchClient,
    parse_simplify_json,
    parse_pittcsc_json,
    parse_awesome_internships_json,
    parse_greenhouse_json,
    parse_lever_json,
    normalize_job,
    deduplicate_jobs,
    is_internship_or_entry,
    is_tech_role,
    normalize_location,
    INTERNSHIP_KEYWORDS,
    TECH_KEYWORDS,
)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures: Mock HTTP Responses
# ──────────────────────────────────────────────────────────────────────────────

SIMPLIFY_JSON_RESPONSE = [
    {
        "title": "Software Engineering Intern - Summer 2025",
        "company_name": "OpenAI",
        "locations": ["San Francisco, CA", "Remote"],
        "url": "https://jobs.openai.com/intern-swe-2025",
        "description": "Join our team to build AGI. Python, PyTorch, distributed systems.",
        "date_posted": "2024-09-01",
    },
    {
        "title": "Machine Learning Research Intern",
        "company_name": "Anthropic",
        "locations": ["San Francisco, CA"],
        "url": "https://jobs.anthropic.com/ml-intern-2025",
        "description": "Research on constitutional AI. PhD preferred.",
        "date_posted": "2024-09-15",
    },
    {
        "title": "Senior Software Engineer",  # Not internship
        "company_name": "Google",
        "locations": ["Mountain View, CA"],
        "url": "https://jobs.google.com/senior-swe",
        "description": "Lead backend systems. 5+ years experience.",
        "date_posted": "2024-08-01",
    },
]

PITTCSC_JSON_RESPONSE = [
    {
        "name": "Software Engineer Intern - Summer 2025",
        "company": "Stripe",
        "location": "San Francisco, CA",
        "url": "https://stripe.com/jobs/intern-swe-2025",
        "description": "Build payments infrastructure. Ruby, Java, Scala.",
    },
    {
        "name": "Data Science Intern",
        "company": "Databricks",
        "location": "Remote",
        "url": "https://databricks.com/jobs/intern-ds",
        "description": "Work on Spark MLlib. Python, SQL, MLflow.",
    },
]

AWESOME_INTERNSHIPS_RESPONSE = [
    {
        "title": "Backend Engineering Intern",
        "company": "Vercel",
        "location": "Remote",
        "url": "https://vercel.com/jobs/backend-intern",
        "description": "Edge runtime, TypeScript, Rust.",
    },
    {
        "role": "ML Platform Intern",  # Different field name
        "company_name": "Cohere",  # Different field name
        "locations": ["Toronto", "Remote"],
        "link": "https://cohere.com/jobs/ml-platform-intern",
        "notes": "Large language models, distributed training.",
    },
]

GREENHOUSE_RESPONSE = {
    "name": "OpenAI",
    "jobs": [
        {
            "title": "Software Engineering Intern - Summer 2025",
            "location": {"name": "San Francisco, CA"},
            "absolute_url": "https://boards.greenhouse.io/openai/jobs/12345",
            "content": "Build ChatGPT. Python, Rust, Kubernetes.",
            "updated_at": "2024-09-01T00:00:00Z",
        },
        {
            "title": "Research Scientist Intern",
            "location": {"name": "New York, NY"},
            "absolute_url": "https://boards.greenhouse.io/openai/jobs/12346",
            "content": "LLM alignment research. PhD required.",
            "updated_at": "2024-09-10T00:00:00Z",
        },
        {
            "title": "Senior Product Manager",  # Not internship
            "location": {"name": "San Francisco, CA"},
            "absolute_url": "https://boards.greenhouse.io/openai/jobs/12347",
            "content": "Lead product strategy. 7+ years exp.",
            "updated_at": "2024-08-01T00:00:00Z",
        },
    ],
}

LEVER_RESPONSE = [
    {
        "text": "Software Engineer Intern - Summer 2025",
        "categories": {"location": "San Francisco, CA"},
        "hostedUrl": "https://jobs.lever.co/anthropic/abc123",
        "descriptionPlain": "Constitutional AI research. Python, JAX.",
        "createdAt": 1725148800000,
    },
    {
        "text": "ML Engineering Intern",
        "categories": {"location": "Remote"},
        "hostedUrl": "https://jobs.lever.co/anthropic/def456",
        "descriptionPlain": "Scale Claude. Distributed training, TPUs.",
        "createdAt": 1725235200000,
    },
    {
        "text": "Senior DevOps Engineer",  # Not internship
        "categories": {"location": "New York, NY"},
        "hostedUrl": "https://jobs.lever.co/anthropic/ghi789",
        "descriptionPlain": "Infrastructure at scale. 5+ years exp.",
        "createdAt": 1722816000000,
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# Parser Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_parse_simplify_json():
    jobs = parse_simplify_json(SIMPLIFY_JSON_RESPONSE, "github_test")
    assert len(jobs) == 3
    assert jobs[0]["title"] == "Software Engineering Intern - Summer 2025"
    assert jobs[0]["company"] == "OpenAI"
    assert "San Francisco" in jobs[0]["location"]
    assert jobs[0]["source"] == "github_test"
    assert "AGI" in jobs[0]["raw_text"]


def test_parse_pittcsc_json():
    jobs = parse_pittcsc_json(PITTCSC_JSON_RESPONSE, "github_pittcsc")
    assert len(jobs) == 2
    assert jobs[0]["title"] == "Software Engineer Intern - Summer 2025"
    assert jobs[0]["company"] == "Stripe"
    assert jobs[1]["location"] == "Remote"


def test_parse_awesome_internships_json():
    jobs = parse_awesome_internships_json(AWESOME_INTERNSHIPS_RESPONSE, "github_awesome")
    assert len(jobs) == 2
    # First item uses standard fields
    assert jobs[0]["title"] == "Backend Engineering Intern"
    assert jobs[0]["company"] == "Vercel"
    # Second item uses alternative field names
    assert jobs[1]["title"] == "ML Platform Intern"
    assert jobs[1]["company"] == "Cohere"
    assert "Toronto" in jobs[1]["location"]


def test_parse_greenhouse_json():
    jobs = parse_greenhouse_json(GREENHOUSE_RESPONSE, "greenhouse_openai")
    assert len(jobs) == 3
    assert jobs[0]["title"] == "Software Engineering Intern - Summer 2025"
    assert jobs[0]["company"] == "OpenAI"
    assert jobs[0]["source"] == "greenhouse_openai"
    assert "ChatGPT" in jobs[0]["raw_text"]


def test_parse_lever_json():
    jobs = parse_lever_json(LEVER_RESPONSE, "lever_anthropic")
    assert len(jobs) == 3
    assert jobs[0]["title"] == "Software Engineer Intern - Summer 2025"
    assert jobs[0]["company"] == "anthropic"
    assert jobs[0]["source"] == "lever_anthropic"
    assert "Constitutional AI" in jobs[0]["raw_text"]


# ──────────────────────────────────────────────────────────────────────────────
# Filter/Normalization Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("Software Engineering Intern", True),
    ("Summer 2025 Internship", True),
    ("New Grad Software Engineer", True),
    ("Entry Level Developer", True),
    ("Junior Engineer", True),
    ("Co-op Student", True),
    ("University Grad Role", True),
    ("Senior Software Engineer", False),
    ("Principal Architect", False),
    ("Staff Engineer", False),
    ("Director of Engineering", False),
])
def test_is_internship_or_entry(text, expected):
    assert is_internship_or_entry(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Software Engineer", True),
    ("Machine Learning Engineer", True),
    ("Data Scientist", True),
    ("Backend Developer", True),
    ("DevOps Engineer", True),
    ("ML Researcher", True),
    ("Product Manager", False),
    ("Sales Representative", False),
    ("Marketing Manager", False),
    ("HR Coordinator", False),
])
def test_is_tech_role(text, expected):
    assert is_tech_role(text) == expected


@pytest.mark.parametrize("input_loc,expected", [
    ("San Francisco, CA", "San Francisco, CA"),
    ("  Remote  ", "Remote"),
    ("New York, NY, USA", "New York, NY, USA"),
    ("United States of America", "USA"),
    ("United States", "USA"),
    ("", "Remote"),
    (None, "Remote"),
])
def test_normalize_location(input_loc, expected):
    assert normalize_location(input_loc) == expected


def test_normalize_job_valid():
    job = {
        "title": "Software Engineering Intern",
        "company": "OpenAI",
        "location": "San Francisco, CA",
        "source_url": "https://jobs.openai.com/intern",
        "raw_text": "Software Engineering Intern at OpenAI. Python, PyTorch.",
        "source": "github_test",
    }
    result = normalize_job(job)
    assert result is not None
    assert result["title"] == "Software Engineering Intern"
    assert result["company"] == "OpenAI"
    assert result["location"] == "San Francisco, CA"
    assert "fetched_at" in result


def test_normalize_job_missing_fields():
    # Missing title
    assert normalize_job({"company": "X", "source_url": "u", "raw_text": "t", "source": "s"}) is None
    # Missing company
    assert normalize_job({"title": "X", "source_url": "u", "raw_text": "t", "source": "s"}) is None
    # Missing URL
    assert normalize_job({"title": "X", "company": "Y", "raw_text": "t", "source": "s"}) is None


def test_normalize_job_non_tech():
    job = {
        "title": "Marketing Intern",
        "company": "OpenAI",
        "location": "SF",
        "source_url": "https://x.com",
        "raw_text": "Marketing internship",
        "source": "test",
    }
    assert normalize_job(job) is None


def test_normalize_job_non_internship():
    job = {
        "title": "Senior Software Engineer",
        "company": "OpenAI",
        "location": "SF",
        "source_url": "https://x.com",
        "raw_text": "Senior Software Engineer. 10 years exp.",
        "source": "test",
    }
    assert normalize_job(job) is None


def test_normalize_job_allows_new_grad():
    job = {
        "title": "New Grad Software Engineer",
        "company": "OpenAI",
        "location": "SF",
        "source_url": "https://x.com",
        "raw_text": "New Grad Software Engineer. Python.",
        "source": "test",
    }
    result = normalize_job(job)
    assert result is not None


# ──────────────────────────────────────────────────────────────────────────────
# Deduplication Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_deduplicate_by_url():
    jobs = [
        {"source_url": "https://same.com/1", "title": "A", "company": "X", "location": "SF", "source": "s", "raw_text": "t"},
        {"source_url": "https://same.com/1", "title": "A", "company": "X", "location": "SF", "source": "s", "raw_text": "t"},  # Duplicate URL
        {"source_url": "https://diff.com/2", "title": "B", "company": "Y", "location": "NYC", "source": "s", "raw_text": "t"},
    ]
    unique = deduplicate_jobs(jobs)
    assert len(unique) == 2


def test_deduplicate_by_composite():
    jobs = [
        {"source_url": "https://a.com/1", "title": "Software Engineer Intern", "company": "OpenAI", "location": "SF", "source": "s1", "raw_text": "t"},
        {"source_url": "https://b.com/2", "title": "Software Engineer Intern", "company": "OpenAI", "location": "SF", "source": "s2", "raw_text": "t"},  # Same title+company+location
    ]
    unique = deduplicate_jobs(jobs)
    assert len(unique) == 1


def test_deduplicate_allows_different_location():
    jobs = [
        {"source_url": "https://a.com/1", "title": "Software Engineer Intern", "company": "OpenAI", "location": "SF", "source": "s1", "raw_text": "t"},
        {"source_url": "https://b.com/2", "title": "Software Engineer Intern", "company": "OpenAI", "location": "NYC", "source": "s2", "raw_text": "t"},
    ]
    unique = deduplicate_jobs(jobs)
    assert len(unique) == 2


# ──────────────────────────────────────────────────────────────────────────────
# FetchClient Tests (Mocked)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_fetch_client_get_json_success():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"key": "value"}
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        async with FetchClient() as client:
            result = await client.get_json("https://test.com/api")
        assert result == {"key": "value"}


@pytest.mark.asyncio
async def test_fetch_client_get_json_404():
    mock_response = MagicMock()
    mock_response.status_code = 404

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.return_value = mock_response
        async with FetchClient() as client:
            result = await client.get_json("https://test.com/404")
        assert result is None


@pytest.mark.asyncio
async def test_fetch_client_retry_on_error():
    call_count = 0

    async def mock_get_impl(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise httpx.RequestError("Connection failed")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"success": True}
        mock_response.raise_for_status = MagicMock()
        return mock_response

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
        mock_get.side_effect = mock_get_impl
        async with FetchClient() as client:
            result = await client.get_json("https://test.com/api")
        assert result == {"success": True}
        assert call_count == 3


# ──────────────────────────────────────────────────────────────────────────────
# Integration-style Tests (Full Pipeline Mock)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_full_github_pipeline():
    """Test fetching and parsing GitHub sources end-to-end with mocks."""
    from fetch_jobs import fetch_github_sources, normalize_job

    async def mock_get_json(url):
        if "Summer2025-Internships" in url:
            return SIMPLIFY_JSON_RESPONSE
        if "New-Grad-Positions" in url:
            return SIMPLIFY_JSON_RESPONSE
        if "Summer2024-Internships" in url and "pittcsc" in url:
            return PITTCSC_JSON_RESPONSE
        if "awesome-internships" in url:
            return AWESOME_INTERNSHIPS_RESPONSE
        return None

    with patch.object(FetchClient, "get_json", side_effect=mock_get_json):
        async with FetchClient() as client:
            raw_jobs = await fetch_github_sources(client)

    # Should have parsed jobs from all successful sources
    assert len(raw_jobs) > 0

    # Normalize and filter
    normalized = [normalize_job(j) for j in raw_jobs]
    normalized = [j for j in normalized if j is not None]

    # Check we got internship jobs (not senior roles)
    assert len(normalized) > 0
    titles = [j["title"] for j in normalized]
    assert any("Intern" in t for t in titles)
    assert not any("Senior" in t for t in titles)


@pytest.mark.asyncio
async def test_full_greenhouse_pipeline():
    """Test fetching and parsing Greenhouse sources end-to-end with mocks."""
    from fetch_jobs import fetch_greenhouse_sources

    async def mock_get_json(url):
        if "openai" in url:
            return GREENHOUSE_RESPONSE
        return None  # Simulate 404 for other companies

    with patch.object(FetchClient, "get_json", side_effect=mock_get_json):
        async with FetchClient() as client:
            jobs = await fetch_greenhouse_sources(client)

    # Should have parsed jobs from openai only
    assert len(jobs) == 3
    assert all(j["source"] == "greenhouse_openai" for j in jobs)


@pytest.mark.asyncio
async def test_full_lever_pipeline():
    """Test fetching and parsing Lever sources end-to-end with mocks."""
    from fetch_jobs import fetch_lever_sources

    async def mock_get_json(url):
        if "anthropic" in url:
            return LEVER_RESPONSE
        return None  # Simulate 404 for other companies

    with patch.object(FetchClient, "get_json", side_effect=mock_get_json):
        async with FetchClient() as client:
            jobs = await fetch_lever_sources(client)

    # Should have parsed jobs from anthropic only
    assert len(jobs) == 3
    assert all(j["source"] == "lever_anthropic" for j in jobs)


# ──────────────────────────────────────────────────────────────────────────────
# Keyword Coverage Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_internship_keywords_comprehensive():
    """Ensure INTERNSHIP_KEYWORDS covers common variations."""
    test_cases = [
        "intern", "internship", "co-op", "coop", "new grad", "new-grad",
        "newgrad", "entry level", "entry-level", "junior", "university grad",
        "university-grad", "graduate", "fellowship", "apprentice",
        "apprenticeship", "student", "summer 2025", "fall 2024",
        "2025 intern", "2024 intern",
    ]
    for kw in test_cases:
        assert kw in INTERNSHIP_KEYWORDS, f"Missing keyword: {kw}"


def test_tech_keywords_comprehensive():
    """Ensure TECH_KEYWORDS covers major tech roles."""
    categories = {
        "software": ["software", "engineer", "developer"],
        "ml_ai": ["machine learning", "ml", "ai", "artificial intelligence"],
        "web": ["frontend", "backend", "fullstack", "full-stack", "react", "typescript", "javascript"],
        "languages": ["python", "go", "golang", "rust", "java", "cpp", "c++"],
        "infra": ["devops", "sre", "site reliability", "platform", "infrastructure", "cloud", "kubernetes", "k8s"],
        "data": ["data", "analytics", "etl", "pipeline", "warehouse", "bi", "business intelligence"],
        "mobile": ["mobile", "ios", "android"],
        "specialized": ["distributed systems", "compilers", "security", "crypto", "blockchain"],
    }
    for cat, keywords in categories.items():
        for kw in keywords:
            assert kw in TECH_KEYWORDS, f"Missing {cat} keyword: {kw}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
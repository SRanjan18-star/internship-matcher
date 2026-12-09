#!/usr/bin/env python3
"""
Unit and integration tests for search and agent modules with mocked dependencies.
"""

import json
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

# Add project root to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.agent import (
    CareerAgent,
    CareerTools,
    AgentState,
    SearchJobsArgs,
    CompareResumeGapArgs,
    SaveApplicationArgs,
    SearchJobsResult,
    CompareResumeGapResult,
    SaveApplicationResult,
    SkillGap,
    AgentChatResponse,
)
from app.schemas import ApplicationPublic, JobType, ExperienceLevel, JobSource
from app.main import app
from app.models import Application, ApplicationStatus, Job, JobType, ExperienceLevel
from app.search import HybridSearchService, generate_query_embedding, search_jobs
from app.schemas import SearchFilters, JobSearchResult


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_session():
    """Create a mock AsyncSession."""
    session = AsyncMock(spec=AsyncSession)
    return session


@pytest.fixture
def sample_job():
    """Create a sample Job instance."""
    job = MagicMock(spec=Job)
    job.id = uuid.uuid4()
    job.title = "ML Engineer Intern"
    job.company = "OpenAI"
    job.role = "ML/AI Engineer Intern"
    job.skills = ["python", "pytorch", "kubernetes", "aws"]
    job.stipend_min = 800000
    job.stipend_max = 1000000
    job.location = "San Francisco, CA"
    job.is_remote = True
    job.job_type = JobType.INTERNSHIP
    job.experience_level = ExperienceLevel.ENTRY
    job.source_url = "https://jobs.openai.com/intern-ml"
    job.raw_text = "ML Engineer Intern at OpenAI. Python, PyTorch, Kubernetes, AWS."
    job.embedding = [0.1] * 384
    job.posted_at = datetime.now(timezone.utc)
    job.fetched_at = datetime.now(timezone.utc)
    job.created_at = datetime.now(timezone.utc)
    job.updated_at = datetime.now(timezone.utc)
    job.metadata = {}
    return job


@pytest.fixture
def sample_jobs(sample_job):
    """Create multiple sample jobs."""
    jobs = [sample_job]
    for i in range(3):
        job = MagicMock(spec=Job)
        job.id = uuid.uuid4()
        job.title = f"Software Engineer Intern {i}"
        job.company = f"Company {i}"
        job.role = "Software Engineer Intern"
        job.skills = ["python", "java", "sql"] if i % 2 == 0 else ["react", "typescript", "node.js"]
        job.stipend_min = 600000
        job.stipend_max = 800000
        job.location = "Remote" if i % 2 == 0 else "New York, NY"
        job.is_remote = i % 2 == 0
        job.job_type = JobType.INTERNSHIP
        job.experience_level = ExperienceLevel.ENTRY
        job.source_url = f"https://jobs.example.com/intern-{i}"
        job.raw_text = f"Software Engineer Intern at Company {i}. Python, Java."
        job.embedding = [0.1] * 384
        job.posted_at = datetime.now(timezone.utc)
        job.fetched_at = datetime.now(timezone.utc)
        job.created_at = datetime.now(timezone.utc)
        job.updated_at = datetime.now(timezone.utc)
        job.metadata = {}
        jobs.append(job)
    return jobs


# ──────────────────────────────────────────────────────────────────────────────
# Search Service Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_hybrid_search_service_initialization(mock_session):
    """Test HybridSearchService can be initialized."""
    service = HybridSearchService(mock_session)
    assert service.session == mock_session


@pytest.mark.asyncio
async def test_search_jobs_empty_results(mock_session, sample_job):
    """Test search_jobs returns empty list when no results."""
    # Mock session.execute to return empty results
    mock_result = MagicMock()
    mock_result.all.return_value = []
    mock_result.scalar_one_or_none.return_value = None
    mock_session.execute = AsyncMock(return_value=mock_result)

    service = HybridSearchService(mock_session)

    # Mock the internal methods
    with patch.object(service, '_retrieve_candidates', new_callable=AsyncMock) as mock_retrieve:
        mock_retrieve.return_value = []
        results = await service.search(
            query="test query",
            query_embedding=[0.1] * 384,
            top_k=10,
        )

    assert results == []


@pytest.mark.asyncio
async def test_generate_query_embedding():
    """Test query embedding generation."""
    # Test with sentence-transformers available
    with patch("sentence_transformers.SentenceTransformer") as mock_st:
        mock_model = MagicMock()
        mock_model.encode.return_value = [0.1] * 384
        mock_st.return_value = mock_model

        embedding = await generate_query_embedding("test query")
        assert len(embedding) == 384
        assert all(isinstance(x, float) for x in embedding)


@pytest.mark.asyncio
async def test_generate_query_embedding_fallback():
    """Test query embedding fallback when sentence-transformers not available."""
    with patch("sentence_transformers.SentenceTransformer", side_effect=ImportError):
        embedding = await generate_query_embedding("test query")
        assert len(embedding) == 384
        assert all(x == 0.0 for x in embedding)


# ──────────────────────────────────────────────────────────────────────────────
# CareerTools Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_career_tools_search_jobs(mock_session, sample_jobs):
    """Test CareerTools.search_jobs tool."""
    tools = CareerTools(mock_session)

    # Mock search_jobs function
    with patch("app.agent.search_jobs", new_callable=AsyncMock) as mock_search:
        mock_results = [
            JobSearchResult(
                id=job.id,
                title=job.title,
                company=job.company,
                role=job.role,
                skills=job.skills,
                stipend_min=job.stipend_min,
                stipend_max=job.stipend_max,
                location=job.location,
                is_remote=job.is_remote,
                job_type="internship",
                experience_level="entry",
                source="github",
                source_id="test-123",
                source_url=job.source_url,
                raw_text=job.raw_text,
                posted_at=job.posted_at,
                expires_at=None,
                fetched_at=job.fetched_at,
                created_at=job.created_at,
                updated_at=job.updated_at,
                score=0.8,
                match_reasons=["Test match"],
                highlights={},
            )
            for job in sample_jobs[:2]
        ]
        mock_search.return_value = mock_results

        args = SearchJobsArgs(
            query="ML internship",
            min_stipend=500000,
            remote_only=True,
            skills=["python", "pytorch"],
            limit=5,
        )
        result = await tools.search_jobs(args)

        assert isinstance(result, SearchJobsResult)
        assert len(result.jobs) == 2
        assert result.total_found == 2
        assert result.query == "ML internship"


@pytest.mark.asyncio
async def test_career_tools_compare_resume_gap_with_job_id(mock_session, sample_job):
    """Test CareerTools.compare_resume_gap with job_id."""
    tools = CareerTools(mock_session)

    # Mock session.execute to return the job
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = sample_job
    mock_session.execute = AsyncMock(return_value=mock_result)

    args = CompareResumeGapArgs(
        resume_text="Experienced Python developer with 3 years. Skills: Python, SQL, AWS.",
        job_id=sample_job.id,
    )
    result = await tools.compare_resume_gap(args)

    assert isinstance(result, CompareResumeGapResult)
    assert "python" in result.matching_skills
    assert result.overall_fit in ["excellent", "good", "fair", "poor"]
    assert len(result.recommendations) > 0


@pytest.mark.asyncio
async def test_career_tools_compare_resume_gap_job_not_found(mock_session):
    """Test CareerTools.compare_resume_gap with non-existent job_id."""
    tools = CareerTools(mock_session)

    # Mock session.execute to return None
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_session.execute = AsyncMock(return_value=mock_result)

    args = CompareResumeGapArgs(
        resume_text="Python developer with 3 years experience in web development",
        job_id=uuid.uuid4(),
    )
    result = await tools.compare_resume_gap(args)

    assert result.overall_fit == "poor"
    assert len(result.missing_skills) > 0
    assert result.missing_skills[0].skill == "Job not found"


@pytest.mark.asyncio
async def test_career_tools_compare_resume_gap_with_query(mock_session, sample_job):
    """Test CareerTools.compare_resume_gap with job_query."""
    tools = CareerTools(mock_session)

    # Mock search_jobs to return a job
    with patch("app.agent.search_jobs", new_callable=AsyncMock) as mock_search:
        mock_search.return_value = [
            JobSearchResult(
                id=sample_job.id,
                title=sample_job.title,
                company=sample_job.company,
                role=sample_job.role,
                skills=sample_job.skills,
                stipend_min=sample_job.stipend_min,
                stipend_max=sample_job.stipend_max,
                location=sample_job.location,
                is_remote=sample_job.is_remote,
                job_type="internship",
                experience_level="entry",
                source="github",
                source_id="test-123",
                source_url=sample_job.source_url,
                raw_text=sample_job.raw_text,
                posted_at=sample_job.posted_at,
                expires_at=None,
                fetched_at=sample_job.fetched_at,
                created_at=sample_job.created_at,
                updated_at=sample_job.updated_at,
                score=0.8,
                match_reasons=[],
                highlights={},
            )
        ]

        # Mock session.execute for the job lookup (after search_jobs returns)
        mock_job_result = MagicMock()
        mock_job_result.scalar_one_or_none.return_value = sample_job
        mock_session.execute = AsyncMock(return_value=mock_job_result)

        args = CompareResumeGapArgs(
            resume_text="Python developer with ML experience and strong coding skills",
            job_query="ML internship remote",
        )
        result = await tools.compare_resume_gap(args)

        assert isinstance(result, CompareResumeGapResult)
        assert "python" in result.matching_skills


@pytest.mark.asyncio
async def test_career_tools_save_application_status_new(mock_session, sample_job):
    """Test CareerTools.save_application_status creating new application."""
    tools = CareerTools(mock_session, user_id=uuid.uuid4())

    # Mock session.execute for job lookup
    mock_job_result = MagicMock()
    mock_job_result.scalar_one_or_none.return_value = sample_job

    # Mock session.execute for existing application check
    mock_app_result = MagicMock()
    mock_app_result.scalar_one_or_none.return_value = None

    mock_session.execute = AsyncMock(side_effect=[mock_job_result, mock_app_result])
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()

    # Capture the application object that gets added
    added_app = {}

    def capture_add(app):
        added_app['app'] = app
        # Simulate refresh by setting an ID
        app.id = uuid.uuid4()

    mock_session.add = MagicMock(side_effect=capture_add)

    args = SaveApplicationArgs(
        job_id=sample_job.id,
        status="applied",
        notes="Applied via referral",
    )
    result = await tools.save_application_status(args)

    assert result.success is True
    assert result.application_id is not None
    assert "Saved application" in result.message
    assert result.application_id == added_app['app'].id


@pytest.mark.asyncio
async def test_career_tools_save_application_status_update(mock_session, sample_job):
    """Test CareerTools.save_application_status updating existing application."""
    user_id = uuid.uuid4()
    tools = CareerTools(mock_session, user_id=user_id)

    existing_app = MagicMock(spec=Application)
    existing_app.id = uuid.uuid4()
    existing_app.job_id = sample_job.id
    existing_app.user_id = user_id
    existing_app.status = ApplicationStatus.SAVED
    existing_app.applied_at = None

    # Mock session.execute for job lookup
    mock_job_result = MagicMock()
    mock_job_result.scalar_one_or_none.return_value = sample_job

    # Mock session.execute for existing application check
    mock_app_result = MagicMock()
    mock_app_result.scalar_one_or_none.return_value = existing_app

    mock_session.execute = AsyncMock(side_effect=[mock_job_result, mock_app_result])

    args = SaveApplicationArgs(
        job_id=sample_job.id,
        status="interviewing",
        notes="Phone screen scheduled",
    )
    result = await tools.save_application_status(args)

    assert result.success is True
    assert result.application_id == existing_app.id
    assert "Updated application" in result.message


@pytest.mark.asyncio
async def test_career_tools_save_application_invalid_status(mock_session, sample_job):
    """Test CareerTools.save_application_status with invalid status."""
    tools = CareerTools(mock_session)

    mock_job_result = MagicMock()
    mock_job_result.scalar_one_or_none.return_value = sample_job
    mock_session.execute = AsyncMock(return_value=mock_job_result)

    args = SaveApplicationArgs(
        job_id=sample_job.id,
        status="invalid_status",
    )
    result = await tools.save_application_status(args)

    assert result.success is False
    assert "Invalid status" in result.message


# ──────────────────────────────────────────────────────────────────────────────
# CareerAgent Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_career_agent_initialization(mock_session):
    """Test CareerAgent initialization."""
    agent = CareerAgent(mock_session, user_id=uuid.uuid4())
    assert agent.session == mock_session
    assert agent.user_id is not None


@pytest.mark.asyncio
async def test_career_agent_initialize_session_new(mock_session):
    """Test CareerAgent.initialize_session creates new session."""
    agent = CareerAgent(mock_session, user_id=uuid.uuid4())

    # Mock session.execute to return no existing conversation
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_session.execute = AsyncMock(return_value=mock_result)

    state = await agent.initialize_session("test-session-123", resume_text="My resume")

    assert state.session_id == "test-session-123"
    assert state.resume_text == "My resume"
    assert state.messages == []


@pytest.mark.asyncio
async def test_career_agent_initialize_session_existing(mock_session):
    """Test CareerAgent.initialize_session loads existing conversation."""
    agent = CareerAgent(mock_session, user_id=uuid.uuid4())

    # Mock existing conversation
    existing_conv = MagicMock()
    existing_conv.messages = [
        {"role": "user", "content": "Hello", "timestamp": "2024-01-01T00:00:00"},
        {"role": "assistant", "content": "Hi there!", "timestamp": "2024-01-01T00:00:01"},
    ]
    existing_conv.context = {"resume_text": "Previous resume"}
    existing_conv.user_id = uuid.uuid4()

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = existing_conv
    mock_session.execute = AsyncMock(return_value=mock_result)

    state = await agent.initialize_session("existing-session")

    assert state.session_id == "existing-session"
    assert len(state.messages) == 2
    assert state.resume_text == "Previous resume"


@pytest.mark.asyncio
async def test_career_agent_chat_no_tools(mock_session):
    """Test CareerAgent.chat without tool calls."""
    agent = CareerAgent(mock_session)

    # Initialize session
    mock_conv_result = MagicMock()
    mock_conv_result.scalar_one_or_none.return_value = None
    mock_session.execute = AsyncMock(return_value=mock_conv_result)
    await agent.initialize_session("test-session")

    # Mock LLM response without tool calls
    mock_llm_response = MagicMock()
    mock_llm_response.choices = [MagicMock()]
    mock_llm_response.choices[0].message = MagicMock()
    mock_llm_response.choices[0].message.content = "Hello! How can I help you find an internship?"
    mock_llm_response.choices[0].message.tool_calls = None

    agent.client = AsyncMock()
    agent.client.chat.completions.create = AsyncMock(return_value=mock_llm_response)

    # Mock _save_conversation
    agent._save_conversation = AsyncMock()

    response = await agent.chat("Hi, I'm looking for internships")

    assert isinstance(response, AgentChatResponse)
    assert response.session_id == "test-session"
    assert "internship" in response.message.lower()


@pytest.mark.asyncio
async def test_career_agent_chat_with_search_tool(mock_session, sample_jobs):
    """Test CareerAgent.chat with search_jobs tool call."""
    agent = CareerAgent(mock_session)

    # Initialize session
    mock_conv_result = MagicMock()
    mock_conv_result.scalar_one_or_none.return_value = None
    mock_session.execute = AsyncMock(return_value=mock_conv_result)
    await agent.initialize_session("test-session")

    # Mock LLM responses: first with tool call, second with final response
    mock_tool_call = MagicMock()
    mock_tool_call.id = "call_123"
    mock_tool_call.function.name = "search_jobs"
    mock_tool_call.function.arguments = json.dumps({
        "query": "ML internship remote",
        "min_stipend": 500000,
        "remote_only": True,
        "skills": ["python", "pytorch"],
        "limit": 5,
    })

    mock_first_response = MagicMock()
    mock_first_response.choices = [MagicMock()]
    mock_first_response.choices[0].message = MagicMock()
    mock_first_response.choices[0].message.content = "I'll search for ML internships for you."
    mock_first_response.choices[0].message.tool_calls = [mock_tool_call]

    mock_final_response = MagicMock()
    mock_final_response.choices = [MagicMock()]
    mock_final_response.choices[0].message = MagicMock()
    mock_final_response.choices[0].message.content = "I found 2 ML internships matching your criteria."

    agent.client = AsyncMock()
    agent.client.chat.completions.create = AsyncMock(
        side_effect=[mock_first_response, mock_final_response]
    )

    # Mock search_jobs tool
    with patch("app.agent.search_jobs", new_callable=AsyncMock) as mock_search:
        mock_search.return_value = [
            JobSearchResult(
                id=job.id,
                title=job.title,
                company=job.company,
                role=job.role,
                skills=job.skills,
                stipend_min=job.stipend_min,
                stipend_max=job.stipend_max,
                location=job.location,
                is_remote=job.is_remote,
                job_type="internship",
                experience_level="entry",
                source="github",
                source_id="test-123",
                source_url=job.source_url,
                raw_text=job.raw_text,
                posted_at=job.posted_at,
                expires_at=None,
                fetched_at=job.fetched_at,
                created_at=job.created_at,
                updated_at=job.updated_at,
                score=0.8,
                match_reasons=["Semantic match"],
                highlights={},
            )
            for job in sample_jobs[:2]
        ]

        agent._save_conversation = AsyncMock()

        response = await agent.chat("Find me ML internships remote with $5000/month stipend")

        assert isinstance(response, AgentChatResponse)
        assert len(response.tools_used) == 1
        assert response.tools_used[0].tool == "search_jobs"
        assert response.tools_used[0].result is not None
        assert len(response.retrieved_jobs) == 2


@pytest.mark.asyncio
async def test_career_agent_chat_with_compare_tool(mock_session, sample_job):
    """Test CareerAgent.chat with compare_resume_gap tool call."""
    agent = CareerAgent(mock_session)

    # Initialize with resume
    mock_conv_result = MagicMock()
    mock_conv_result.scalar_one_or_none.return_value = None
    mock_session.execute = AsyncMock(return_value=mock_conv_result)
    await agent.initialize_session("test-session", resume_text="Python developer with 2 years experience")

    # Mock LLM responses
    mock_tool_call = MagicMock()
    mock_tool_call.id = "call_456"
    mock_tool_call.function.name = "compare_resume_gap"
    mock_tool_call.function.arguments = json.dumps({
        "resume_text": "Python developer with 2 years experience",
        "job_query": "ML internship",
    })

    mock_first_response = MagicMock()
    mock_first_response.choices = [MagicMock()]
    mock_first_response.choices[0].message = MagicMock()
    mock_first_response.choices[0].message.content = "Let me compare your resume against ML internships."
    mock_first_response.choices[0].message.tool_calls = [mock_tool_call]

    mock_final_response = MagicMock()
    mock_final_response.choices = [MagicMock()]
    mock_final_response.choices[0].message = MagicMock()
    mock_final_response.choices[0].message.content = "You have a good match but are missing PyTorch."

    agent.client = AsyncMock()
    agent.client.chat.completions.create = AsyncMock(
        side_effect=[mock_first_response, mock_final_response]
    )

    # Mock search_jobs for the compare tool to find a job
    with patch("app.agent.search_jobs", new_callable=AsyncMock) as mock_search:
        mock_search.return_value = [
            JobSearchResult(
                id=sample_job.id,
                title=sample_job.title,
                company=sample_job.company,
                role=sample_job.role,
                skills=sample_job.skills,
                stipend_min=sample_job.stipend_min,
                stipend_max=sample_job.stipend_max,
                location=sample_job.location,
                is_remote=sample_job.is_remote,
                job_type="internship",
                experience_level="entry",
                source="github",
                source_id="test-123",
                source_url=sample_job.source_url,
                raw_text=sample_job.raw_text,
                posted_at=sample_job.posted_at,
                expires_at=None,
                fetched_at=sample_job.fetched_at,
                created_at=sample_job.created_at,
                updated_at=sample_job.updated_at,
                score=0.8,
                match_reasons=[],
                highlights={},
            )
        ]

        agent._save_conversation = AsyncMock()

        response = await agent.chat("How does my resume match ML internships?")

        assert isinstance(response, AgentChatResponse)
        assert len(response.tools_used) == 1
        assert response.tools_used[0].tool == "compare_resume_gap"


# ──────────────────────────────────────────────────────────────────────────────
# API Endpoint Tests (using TestClient)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def test_client():
    """Create FastAPI test client."""
    from fastapi.testclient import TestClient
    return TestClient(app)


def test_health_endpoint(test_client):
    """Test GET /health endpoint."""
    with patch("app.main.check_database_connection", new_callable=AsyncMock) as mock_check:
        mock_check.return_value = True
        response = test_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]
        assert "database" in data


def test_search_endpoint(test_client):
    """Test POST /search endpoint."""
    mock_jobs = [
        JobSearchResult(
            id=uuid.uuid4(),
            title="ML Intern",
            company="OpenAI",
            role="ML/AI Engineer Intern",
            skills=["python", "pytorch"],
            stipend_min=800000,
            stipend_max=1000000,
            location="San Francisco, CA",
            is_remote=True,
            job_type="internship",
            experience_level="entry",
            source="github",
            source_id="test-123",
            source_url="https://jobs.openai.com/ml-intern",
            raw_text="ML Intern at OpenAI",
            posted_at=datetime.now(timezone.utc),
            expires_at=None,
            fetched_at=datetime.now(timezone.utc),
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            score=0.85,
            match_reasons=["Strong semantic match"],
            highlights={},
        )
    ]

    with patch("app.main.search_jobs", new_callable=AsyncMock) as mock_search, \
         patch("app.main.generate_query_embedding", new_callable=AsyncMock) as mock_embed:
        mock_embed.return_value = [0.1] * 384
        mock_search.return_value = mock_jobs

        response = test_client.post("/search", json={
            "query": "ML internship remote",
            "top_k": 10,
            "rerank": True,
        })

        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert len(data["results"]) == 1
        assert data["results"][0]["title"] == "ML Intern"


def test_chat_endpoint(test_client):
    """Test POST /chat endpoint."""
    from app.main import app, get_career_agent

    mock_agent = AsyncMock()
    mock_agent.initialize_session = AsyncMock()
    mock_agent.chat = AsyncMock(return_value=AgentChatResponse(
        message="I found some great internships for you!",
        session_id="test-session",
        tools_used=[],
        retrieved_jobs=[],
        suggestions=["Compare your resume", "Apply to top matches"],
    ))

    async def mock_get_agent():
        return mock_agent

    app.dependency_overrides[get_career_agent] = mock_get_agent

    try:
        response = test_client.post("/chat", json={
            "message": "Find me internships",
            "session_id": "test-session",
        })

        assert response.status_code == 200
        data = response.json()
        assert "internships" in data["message"].lower()
        assert data["session_id"] == "test-session"
    finally:
        app.dependency_overrides.clear()


@pytest.mark.skip(reason="Requires test database setup - integration test")
def test_applications_list_endpoint(test_client):
    """Test GET /applications endpoint - skipped, requires test database."""
    pass


@pytest.mark.skip(reason="Requires test database setup - integration test")
def test_applications_create_endpoint(test_client):
    """Test POST /applications endpoint - skipped, requires test database."""
    pass


# ──────────────────────────────────────────────────────────────────────────────
# Schema Validation Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_search_jobs_args_validation():
    """Test SearchJobsArgs validation."""
    args = SearchJobsArgs(
        query="ML internship",
        min_stipend=500000,
        remote_only=True,
        skills=["python", "pytorch"],
        limit=10,
    )
    assert args.query == "ML internship"
    assert args.min_stipend == 500000
    assert args.remote_only is True


def test_search_jobs_args_defaults():
    """Test SearchJobsArgs defaults."""
    args = SearchJobsArgs(query="test")
    assert args.limit == 10
    assert args.min_stipend is None
    assert args.remote_only is None
    assert args.skills is None


def test_compare_resume_gap_args_validation():
    """Test CompareResumeGapArgs validation."""
    args = CompareResumeGapArgs(
        resume_text="Python developer with 3 years experience in web development and ML",
        job_query="ML internship",
    )
    assert args.resume_text == "Python developer with 3 years experience in web development and ML"
    assert args.job_query == "ML internship"
    assert args.job_id is None


def test_save_application_args_validation():
    """Test SaveApplicationArgs validation."""
    job_id = uuid.uuid4()
    args = SaveApplicationArgs(
        job_id=job_id,
        status="applied",
        notes="Applied via referral",
    )
    assert args.job_id == job_id
    assert args.status == "applied"


def test_skill_gap_schema():
    """Test SkillGap schema."""
    gap = SkillGap(
        skill="pytorch",
        importance="critical",
        suggestion="Complete PyTorch tutorials",
    )
    assert gap.skill == "pytorch"
    assert gap.importance == "critical"


# ──────────────────────────────────────────────────────────────────────────────
# AgentState Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_agent_state_creation():
    """Test AgentState dataclass creation."""
    session_id = "test-session"
    state = AgentState(
        session_id=session_id,
        user_id=uuid.uuid4(),
        resume_text="My resume",
    )
    assert state.session_id == session_id
    assert state.resume_text == "My resume"
    assert state.messages == []
    assert state.tools_used == []
    assert state.retrieved_jobs == []


# ──────────────────────────────────────────────────────────────────────────────
# Integration-style Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_full_search_flow(mock_session, sample_jobs):
    """Test complete search flow from query to ranked results."""
    # Mock database responses
    mock_vector_result = MagicMock()
    mock_vector_result.all.return_value = [(job, 0.8) for job in sample_jobs[:2]]

    mock_keyword_result = MagicMock()
    mock_keyword_result.all.return_value = [(job, 0.6) for job in sample_jobs[1:3]]

    mock_session.execute = AsyncMock(side_effect=[mock_vector_result, mock_keyword_result])

    service = HybridSearchService(mock_session)

    # Mock the internal methods that do the actual work
    with patch.object(service, '_retrieve_candidates', new_callable=AsyncMock) as mock_retrieve:
        from app.search import SearchCandidate
        mock_retrieve.return_value = [
            SearchCandidate(
                job=sample_jobs[0],
                vector_score=0.8,
                keyword_score=0.6,
                skill_overlap=2,
                total_skills=4,
            ),
            SearchCandidate(
                job=sample_jobs[1],
                vector_score=0.7,
                keyword_score=0.5,
                skill_overlap=1,
                total_skills=3,
            ),
        ]

        results = await service.search(
            query="ML internship python pytorch",
            query_embedding=[0.1] * 384,
            top_k=5,
        )

        assert len(results) == 2
        assert results[0].composite_score > results[1].composite_score
        assert "python" in " ".join(results[0].match_reasons).lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
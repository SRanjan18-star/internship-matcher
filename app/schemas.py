"""Pydantic schemas for API requests, responses, and validation."""

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Literal

from pydantic import BaseModel, Field, HttpUrl, EmailStr


# ---------------------------------------------------------------------------
# Enums (matching database)
# ---------------------------------------------------------------------------
JobType = Literal["internship", "full-time", "contract", "part-time", "volunteer"]
ExperienceLevel = Literal["entry", "junior", "mid", "senior", "lead", "principal"]
ApplicationStatus = Literal["saved", "applied", "interviewing", "offer", "rejected", "withdrawn"]
JobSource = Literal["github", "remoteok", "arbeitnow", "jobicy", "adzuna", "jsearch", "linkedin", "company_career", "manual"]


# ---------------------------------------------------------------------------
# Job Schemas
# ---------------------------------------------------------------------------
class JobBase(BaseModel):
    """Base job fields."""

    title: str = Field(..., min_length=1, max_length=300)
    company: str = Field(..., min_length=1, max_length=200)
    role: str = Field(..., min_length=1, max_length=200)
    skills: List[str] = Field(default_factory=list)
    stipend_min: Optional[int] = Field(default=None, ge=0, description="Monthly stipend in USD cents")
    stipend_max: Optional[int] = Field(default=None, ge=0, description="Monthly stipend in USD cents")
    location: Optional[str] = Field(default=None, max_length=200)
    is_remote: bool = False
    job_type: JobType = "full-time"
    experience_level: ExperienceLevel = "entry"
    source_url: HttpUrl
    raw_text: str = Field(..., min_length=1)
    posted_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None


class JobCreate(JobBase):
    """Schema for creating a job."""

    source: JobSource
    source_id: str = Field(..., min_length=1, max_length=200)
    embedding: Optional[List[float]] = Field(default=None, min_length=4096, max_length=4096)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class JobUpdate(BaseModel):
    """Schema for updating a job."""

    title: Optional[str] = Field(default=None, min_length=1, max_length=300)
    company: Optional[str] = Field(default=None, min_length=1, max_length=200)
    role: Optional[str] = Field(default=None, min_length=1, max_length=200)
    skills: Optional[List[str]] = None
    stipend_min: Optional[int] = Field(default=None, ge=0)
    stipend_max: Optional[int] = Field(default=None, ge=0)
    location: Optional[str] = Field(default=None, max_length=200)
    is_remote: Optional[bool] = None
    job_type: Optional[JobType] = None
    experience_level: Optional[ExperienceLevel] = None
    raw_text: Optional[str] = Field(default=None, min_length=1)
    embedding: Optional[List[float]] = Field(default=None, min_length=4096, max_length=4096)
    metadata: Optional[Dict[str, Any]] = None


class JobPublic(JobBase):
    """Public job representation (API response)."""

    id: uuid.UUID
    source: JobSource
    source_id: str
    fetched_at: datetime
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class JobDetail(JobPublic):
    """Detailed job with metadata."""

    metadata: Dict[str, Any]


class JobSearchResult(JobPublic):
    """Job search result with relevance scoring."""

    score: float = Field(..., ge=0.0, le=1.0)
    match_reasons: List[str] = Field(default_factory=list)
    highlights: Dict[str, List[str]] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Search Schemas
# ---------------------------------------------------------------------------
class SearchFilters(BaseModel):
    """Search filter parameters."""

    job_type: Optional[List[JobType]] = None
    experience_level: Optional[List[ExperienceLevel]] = None
    is_remote: Optional[bool] = None
    location: Optional[str] = None
    skills: Optional[List[str]] = None
    stipend_min: Optional[int] = Field(default=None, ge=0)
    stipend_max: Optional[int] = Field(default=None, ge=0)
    company: Optional[str] = None
    source: Optional[List[JobSource]] = None
    posted_after: Optional[datetime] = None
    posted_before: Optional[datetime] = None


class SearchRequest(BaseModel):
    """Search request payload."""

    query: str = Field(..., min_length=1, max_length=500)
    filters: Optional[SearchFilters] = None
    top_k: int = Field(default=20, ge=1, le=100)
    include_vector: bool = False
    include_keyword: bool = True
    rerank: bool = True


class SearchResponse(BaseModel):
    """Search response."""

    results: List[JobSearchResult]
    total: int
    query: str
    took_ms: float
    filters_applied: Optional[SearchFilters] = None


# ---------------------------------------------------------------------------
# Application Schemas
# ---------------------------------------------------------------------------
class ApplicationBase(BaseModel):
    """Base application fields."""

    status: ApplicationStatus = "saved"
    notes: Optional[str] = None
    cover_letter: Optional[str] = None
    resume_version: Optional[str] = None


class ApplicationCreate(ApplicationBase):
    """Create application."""

    job_id: uuid.UUID


class ApplicationUpdate(BaseModel):
    """Update application."""

    status: Optional[ApplicationStatus] = None
    notes: Optional[str] = None
    cover_letter: Optional[str] = None
    resume_version: Optional[str] = None
    applied_at: Optional[datetime] = None


class ApplicationPublic(ApplicationBase):
    """Public application representation."""

    id: uuid.UUID
    job_id: uuid.UUID
    user_id: uuid.UUID
    applied_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class ApplicationWithJob(ApplicationPublic):
    """Application with job details."""

    job: JobPublic


class ApplicationsListResponse(BaseModel):
    """List of applications response."""

    applications: List[ApplicationWithJob]
    total: int


# ---------------------------------------------------------------------------
# User Schemas
# ---------------------------------------------------------------------------
class UserBase(BaseModel):
    """Base user fields."""

    email: Optional[str] = Field(default=None, max_length=255)
    preferences: Dict[str, Any] = Field(default_factory=dict)


class UserCreate(UserBase):
    """Create user."""

    pass


class UserUpdate(UserBase):
    """Update user."""

    resume_text: Optional[str] = None


class UserPublic(UserBase):
    """Public user representation."""

    id: uuid.UUID
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Resume Analysis Schemas
# ---------------------------------------------------------------------------
class ResumeAnalysisRequest(BaseModel):
    """Request to analyze resume."""

    resume_text: str = Field(..., min_length=50, max_length=50000)
    target_roles: Optional[List[str]] = None


class SkillGap(BaseModel):
    """Identified skill gap."""

    skill: str
    importance: Literal["critical", "important", "nice-to-have"]
    suggestion: str


class ResumeAnalysisResponse(BaseModel):
    """Resume analysis response."""

    extracted_skills: List[str]
    skill_gaps: List[SkillGap]
    suggested_roles: List[str]
    experience_level: ExperienceLevel
    embedding: Optional[List[float]] = None


# ---------------------------------------------------------------------------
# Agent Schemas
# ---------------------------------------------------------------------------
class ChatMessage(BaseModel):
    """Chat message."""

    role: Literal["user", "assistant", "system", "tool"]
    content: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class AgentChatRequest(BaseModel):
    """Agent chat request."""

    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(..., min_length=1, max_length=100)
    user_id: Optional[uuid.UUID] = None
    resume_text: Optional[str] = None
    context: Optional[Dict[str, Any]] = None


class AgentToolCall(BaseModel):
    """Agent tool call."""

    tool: str
    args: Dict[str, Any]
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class AgentChatResponse(BaseModel):
    """Agent chat response."""

    message: str
    session_id: str
    tools_used: List[AgentToolCall] = Field(default_factory=list)
    retrieved_jobs: List[JobSearchResult] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    database: bool
    embedding_service: bool
    llm_service: bool
    timestamp: datetime


# ---------------------------------------------------------------------------
# Error Schemas
# ---------------------------------------------------------------------------
class ErrorDetail(BaseModel):
    """Error detail."""

    field: Optional[str] = None
    message: str
    code: str


class ErrorResponse(BaseModel):
    """Error response."""

    error: str
    details: List[ErrorDetail] = Field(default_factory=list)
    request_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Ingestion Schemas
# ---------------------------------------------------------------------------
class IngestJobRaw(BaseModel):
    """Raw job from fetcher."""

    source: JobSource
    source_id: str
    title: str
    company: str
    role: str
    description: str
    requirements: Optional[str] = None
    responsibilities: Optional[str] = None
    skills: List[str] = Field(default_factory=list)
    location: Optional[str] = None
    is_remote: bool = False
    job_type: JobType = "full-time"
    experience_level: ExperienceLevel = "entry"
    stipend_min: Optional[int] = None
    stipend_max: Optional[int] = None
    currency: str = "USD"
    url: HttpUrl
    posted_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IngestStats(BaseModel):
    """Ingestion statistics."""

    total: int
    created: int
    updated: int
    skipped: int
    errors: int
    duration_seconds: float


# ---------------------------------------------------------------------------
# Evaluation Schemas
# ---------------------------------------------------------------------------
class EvalQuery(BaseModel):
    """Evaluation query."""

    query: str
    expected_job_ids: List[uuid.UUID] = Field(default_factory=list)
    filters: Optional[SearchFilters] = None
    k_values: List[int] = Field(default_factory=lambda: [5, 10, 20])


class EvalMetrics(BaseModel):
    """Evaluation metrics."""

    recall_at_k: Dict[int, float]
    ndcg_at_k: Dict[int, float]
    mrr: float
    precision_at_k: Dict[int, float]
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float


class EvalResult(BaseModel):
    """Single evaluation result."""

    query: str
    retrieved_ids: List[uuid.UUID]
    expected_ids: List[uuid.UUID]
    metrics: EvalMetrics


class EvalReport(BaseModel):
    """Full evaluation report."""

    total_queries: int
    aggregate_metrics: EvalMetrics
    per_query_results: List[EvalResult]
    timestamp: datetime


# ---------------------------------------------------------------------------
# Auth Schemas
# ---------------------------------------------------------------------------
class OTPRequest(BaseModel):
    """Request to send OTP."""

    email: EmailStr = Field(..., description="User's email address")


class OTPVerify(BaseModel):
    """Request to verify OTP."""

    email: EmailStr = Field(..., description="User's email address")
    otp: str = Field(..., min_length=6, max_length=6, pattern=r"^\d{6}$", description="6-digit OTP")


class AuthResponse(BaseModel):
    """Authentication response."""

    success: bool
    message: str
    dev_otp_preview: Optional[str] = None  # Only in dev mode with DEV_OTP_PREVIEW=true


class MeResponse(BaseModel):
    """Current user info."""

    email: str
    user_id: uuid.UUID
    created_at: datetime


# ---------------------------------------------------------------------------
# Resume Parsing Schemas
# ---------------------------------------------------------------------------
class ResumeUploadResponse(BaseModel):
    """Response from resume parsing."""

    success: bool
    extracted_text: str
    parsed_profile: Optional["ParsedCandidateProfile"] = None
    message: str


class ParsedCandidateProfile(BaseModel):
    """Structured candidate profile extracted from resume."""

    target_roles: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    experience_highlights: List[str] = Field(default_factory=list)
    preferred_locations: List[str] = Field(default_factory=list)
    remote_preference: Optional[bool] = None
    min_stipend_cents: Optional[int] = None
    experience_years: Optional[float] = None
    education: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)


class ResumeParseRequest(BaseModel):
    """Request to parse resume text directly."""

    resume_text: str = Field(..., min_length=50, max_length=50000)


# ---------------------------------------------------------------------------
# Match Breakdown & Skill-Gap Schemas
# ---------------------------------------------------------------------------
class SkillGapDetail(BaseModel):
    """Detailed skill gap with learning roadmap."""

    skill: str
    importance: Literal["critical", "important", "nice-to-have"]
    matched: bool
    suggestion: str
    learning_order: int  # 1, 2, 3...
    mini_project_idea: Optional[str] = None
    practice_resources: List[str] = Field(default_factory=list)


class MatchBreakdown(BaseModel):
    """Transparent match score breakdown."""

    semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    skill_overlap_percentage: float = Field(..., ge=0.0, le=1.0)
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[SkillGapDetail] = Field(default_factory=list)
    filter_alignment: Dict[str, bool] = Field(default_factory=dict)
    preference_alignment: Dict[str, bool] = Field(default_factory=dict)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    match_reasons: List[str] = Field(default_factory=list)


class JobWithBreakdown(JobSearchResult):
    """Job with detailed match breakdown."""

    breakdown: Optional[MatchBreakdown] = None


# ---------------------------------------------------------------------------
# Application Tracking Schemas
# ---------------------------------------------------------------------------
class ApplicationListResponse(BaseModel):
    """List of applications with job details."""

    applications: List["ApplicationWithJob"]
    total: int


class ApplicationStatusUpdate(BaseModel):
    """Request to update application status."""

    status: ApplicationStatus
    notes: Optional[str] = None


# ---------------------------------------------------------------------------
# Demo Preset Schemas
# ---------------------------------------------------------------------------
class DemoPreset(BaseModel):
    """One-click demo candidate preset."""

    id: str
    name: str
    description: str
    resume_text: str
    target_roles: List[str]
    skills: List[str]
    preferred_locations: List[str]
    remote_preference: bool
    min_stipend_cents: Optional[int] = None


# ---------------------------------------------------------------------------
# Recruiter Mode Schemas
# ---------------------------------------------------------------------------
class RecruiterModeConfig(BaseModel):
    """Recruiter/Interview mode configuration."""

    enabled: bool
    show_retrieval_details: bool = True
    show_agent_tools: bool = True
    show_latency_tokens: bool = True


class SearchTransparencyDetail(BaseModel):
    """Transparent search retrieval details."""

    retrieved_candidate_count: int
    vector_top_k: int
    keyword_top_k: int
    rrf_k: int
    rerank_enabled: bool
    filter_clauses_applied: List[str]
    vector_search_latency_ms: Optional[float] = None
    keyword_search_latency_ms: Optional[float] = None
    rerank_latency_ms: Optional[float] = None


class AgentTransparencyDetail(BaseModel):
    """Transparent agent tool calls."""

    tool_calls: List[Dict[str, Any]]
    total_latency_ms: float
    total_tokens: Optional[int] = None
    model_used: str


# Update the ApplicationWithJob to include notes and status properly
# (already defined above, just noting it's used)
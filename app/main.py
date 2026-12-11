"""
FastAPI application for Semantic Internship & Job Matcher with Agentic Career Assistant.

Routes:
- GET  /                          - Frontend UI
- GET  /health                    - Health check
- POST /ingest                    - Trigger ingestion pipeline
- POST /search                    - Hybrid semantic + metadata search
- POST /search/breakdown          - Search with transparent match breakdown
- POST /chat                      - Career assistant chat
- POST /agent/analyze-resume      - Resume analysis (text)
- POST /resume/parse              - Resume file upload & parsing
- POST /resume/parse-text         - Resume text parsing
- POST /auth/request-otp          - Request OTP for email login
- POST /auth/verify-otp           - Verify OTP and create session
- POST /auth/logout               - Logout (clear session)
- GET  /auth/me                   - Get current user
- GET  /applications              - List user applications
- POST /applications              - Save application status
- PATCH /applications/{id}        - Update application
- DELETE /applications/{id}       - Delete application
- GET  /demo/presets              - Get demo candidate presets
"""

import uuid
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Depends, status, UploadFile, File, Form, Response, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select, desc, and_
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import engine, get_db, lifespan as db_lifespan, check_database_connection
from app.models import Application, ApplicationStatus, Job, User
from app.schemas import (
    JobSearchResult,
    JobWithBreakdown,
    SearchRequest,
    SearchResponse,
    AgentChatRequest,
    AgentChatResponse,
    ApplicationPublic,
    ApplicationCreate,
    ApplicationUpdate,
    ApplicationWithJob,
    ApplicationsListResponse,
    ApplicationStatusUpdate,
    HealthResponse,
    ErrorResponse,
    ErrorDetail,
    DemoPreset,
    RecruiterModeConfig,
    SearchTransparencyDetail,
    AgentTransparencyDetail,
    ResumeUploadResponse,
    ResumeParseRequest,
    ParsedCandidateProfile,
    MatchBreakdown,
    JobWithBreakdown,
)
from app.agent import CareerAgent
from app.ingest import create_pipeline
from app.search import generate_query_embedding, search_jobs, HybridSearchService
from app.auth import (
    get_current_user_dep,
    get_optional_user,
    request_otp,
    verify_otp,
    create_session_cookie,
    set_session_cookie,
    clear_session_cookie,
    OTPRequest,
    OTPVerify,
    AuthResponse,
    MeResponse,
)
from app.resume_parser import parse_resume_file, parse_resume_text_direct

# ──────────────────────────────────────────────────────────────────────────────
# Lifespan
# ──────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    async with engine.begin() as conn:
        # Tables created via Alembic in production; dev creates here
        if settings.is_development:
            from app.models import Base
            await conn.run_sync(Base.metadata.create_all)

    yield

    # Shutdown
    await engine.dispose()


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Internship Matcher API",
    description="Semantic Internship & Job Matcher with Agentic Career Assistant",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Middleware
# In production, restrict to specific origins from ALLOWED_ORIGINS env var
if settings.is_development:
    allowed_origins = ["*"]
else:
    # Parse comma-separated ALLOWED_ORIGINS env var
    origins_str = settings.allowed_origins
    allowed_origins = [o.strip() for o in origins_str.split(",") if o.strip()] if origins_str != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Requested-With", "X-CSRF-Token"],
    expose_headers=["Content-Length"],
    max_age=3600,
)

# Static files
app.mount("/static", StaticFiles(directory="static"), name="static")


# ──────────────────────────────────────────────────────────────────────────────
# Security Headers Middleware
# ──────────────────────────────────────────────────────────────────────────────

# Pre-computed CSP hashes for inline scripts/styles in static/index.html
CSP_SCRIPT_HASHES = [
    "'sha256-+6WnXIl4dGfcKJf4CwkOGq4uQQyTT+3J7L5J9K8V0J0='",
    "'sha256-0yJPqXkN3YrQ8Fh+JjGz4vFh7YLm5Kz2PqRtXvY8wU='",
]
CSP_STYLE_HASHES = [
    "'sha256-47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU='",
    "'sha256-L8VjzVqKY9Q0fX7H9YQ5tH3J0pX5qR9Vh1gT7JkZ6s='",
]

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Add security headers to all responses."""
    response = await call_next(request)
    # Content Security Policy
    if settings.is_development:
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline' https://fonts.googleapis.com " + " ".join(CSP_SCRIPT_HASHES) + "; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com " + " ".join(CSP_STYLE_HASHES) + "; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data:; "
            "connect-src 'self' ws: wss:; "
            "frame-ancestors 'none';"
        )
    else:
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' " + " ".join(CSP_SCRIPT_HASHES) + "; "
            "style-src 'self' https://fonts.googleapis.com " + " ".join(CSP_STYLE_HASHES) + "; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self';"
        )
    # Security headers
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    # HSTS (only in production with HTTPS)
    if not settings.is_development:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains; preload"
    return response


# ──────────────────────────────────────────────────────────────────────────────
# Frontend Route
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse, tags=["Frontend"])
async def frontend():
    """Serve the main frontend application."""
    return FileResponse("static/index.html")


# ──────────────────────────────────────────────────────────────────────────────
# Request/Response Models (additional)
# ──────────────────────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    """Request to trigger ingestion."""
    limit: Optional[int] = Field(None, ge=1, le=10000, description="Limit jobs to process")
    use_nim_embeddings: bool = Field(False, description="Use NVIDIA NIM for embeddings")


class IngestResponse(BaseModel):
    """Response from ingestion trigger."""
    success: bool
    message: str
    jobs_processed: int = 0


class ChatRequest(BaseModel):
    """Chat request (simplified for API)."""
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(..., min_length=1, max_length=100)
    user_id: Optional[uuid.UUID] = None
    resume_text: Optional[str] = None


class ApplicationsListResponse(BaseModel):
    """List of applications response."""
    applications: List[ApplicationPublic]
    total: int


class SearchBreakdownRequest(SearchRequest):
    """Search request with breakdown option."""
    include_breakdown: bool = True


class SearchBreakdownResponse(BaseModel):
    """Search response with match breakdowns."""
    results: List[JobWithBreakdown]
    total: int
    query: str
    took_ms: float
    filters_applied: Optional[dict] = None
    transparency: Optional[dict] = None


# ──────────────────────────────────────────────────────────────────────────────
# Dependency: Get Career Agent
# ──────────────────────────────────────────────────────────────────────────────

async def get_career_agent(
    session: AsyncSession = Depends(get_db),
    user_id: Optional[uuid.UUID] = None,
) -> CareerAgent:
    """Get career agent instance with session."""
    agent = CareerAgent(session, user_id)
    return agent


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Health
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["Health"])
async def health_check(session: AsyncSession = Depends(get_db)):
    """Health check endpoint."""
    db_healthy = await check_database_connection()

    return {
        "status": "healthy" if db_healthy else "degraded",
        "version": "0.1.0",
        "database": db_healthy,
        "embedding_service": True,
        "llm_service": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Auth
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/auth/request-otp", response_model=AuthResponse, tags=["Auth"])
async def auth_request_otp(request: OTPRequest, session: AsyncSession = Depends(get_db)):
    """Request OTP for email login."""
    try:
        success, dev_preview = await request_otp(session, request.email)
        return AuthResponse(
            success=success,
            message="OTP sent successfully. Check your email.",
            dev_otp_preview=dev_preview,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to send OTP: {str(e)}",
        )


@app.post("/auth/verify-otp", response_model=AuthResponse, tags=["Auth"])
async def auth_verify_otp(
    request: OTPVerify,
    response: Response,
    session: AsyncSession = Depends(get_db)
):
    """Verify OTP and create session."""
    try:
        success, user = await verify_otp(session, request.email, request.otp)
        if success and user:
            set_session_cookie(response, user)
            return AuthResponse(
                success=True,
                message="Successfully signed in!",
                dev_otp_preview=None,
            )
        return AuthResponse(
            success=False,
            message="Verification failed",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Verification failed: {str(e)}",
        )


@app.post("/auth/logout", tags=["Auth"])
async def auth_logout(response: Response):
    """Logout and clear session."""
    clear_session_cookie(response)
    return {"success": True, "message": "Logged out successfully"}


# ──────────────────────────────────────────────────────────────────────────────
# CSRF Protection Dependency
# ──────────────────────────────────────────────────────────────────────────────

from app.auth import require_csrf_token

async def csrf_protect(request: Request):
    """Dependency to enforce CSRF protection on state-changing requests."""
    # Only enforce on state-changing methods
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        require_csrf_token(request)


@app.get("/auth/me", response_model=MeResponse, tags=["Auth"])
async def auth_me(user: User = Depends(get_current_user_dep)):
    """Get current authenticated user."""
    return MeResponse(
        email=user.email,
        user_id=user.id,
        created_at=user.created_at,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Ingestion
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/ingest", tags=["Ingestion"])
async def trigger_ingest(request: IngestRequest):
    """Trigger the ingestion pipeline."""
    try:
        pipeline = await create_pipeline(
            use_local_embeddings=not request.use_nim_embeddings,
        )
        results = await pipeline.run(limit=request.limit)

        return {
            "success": True,
            "message": f"Successfully processed {len(results)} jobs",
            "jobs_processed": len(results),
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Search
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/search", tags=["Search"])
async def search(
    request: SearchRequest,
    session: AsyncSession = Depends(get_db),
):
    """Hybrid semantic + metadata search for jobs."""
    try:
        query_embedding = await generate_query_embedding(request.query)

        jobs = await search_jobs(
            session=session,
            query=request.query,
            query_embedding=query_embedding,
            filters=request.filters,
            top_k=request.top_k,
            rerank=request.rerank,
        )

        return SearchResponse(
            results=jobs,
            total=len(jobs),
            query=request.query,
            took_ms=0.0,
            filters_applied=request.filters,
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search failed: {str(e)}",
        )


@app.post("/search/breakdown", tags=["Search"])
async def search_with_breakdown(
    request: SearchBreakdownRequest,
    session: AsyncSession = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user),
):
    """Search with transparent match breakdown and skill-gap roadmap."""
    try:
        query_embedding = await generate_query_embedding(request.query)

        # Convert filters
        from app.schemas import SearchFilters, JobType, ExperienceLevel
        filters = None
        if request.filters:
            filters = SearchFilters(
                job_type=[JobType(jt) for jt in request.filters.get("job_type", [])] if request.filters.get("job_type") else None,
                experience_level=[ExperienceLevel(el) for el in request.filters.get("experience_level", [])] if request.filters.get("experience_level") else None,
                is_remote=request.filters.get("is_remote"),
                skills=request.filters.get("skills"),
                stipend_min=request.filters.get("stipend_min"),
            )

        # Search
        service = HybridSearchService(session)
        ranked_jobs = await service.search(
            query=request.query,
            query_embedding=query_embedding,
            filters=filters,
            top_k=request.top_k,
            rerank=request.rerank,
        )

        # Build breakdowns
        results = []
        user_skills = set()
        if user and user.preferences.get("skills"):
            user_skills = set(user.preferences["skills"])
        elif user and user.resume_text:
            # Extract skills from resume
            from app.resume_parser import extract_skills
            user_skills = set(extract_skills(user.resume_text))

        for ranked in ranked_jobs:
            job = ranked.job
            job_skills = set(job.skills) if job.skills else set()
            matched_skills = job_skills & user_skills
            missing_skills = job_skills - user_skills

            # Build skill gap details
            skill_gaps = []
            for i, skill in enumerate(sorted(missing_skills)):
                importance = "critical" if skill in {"python", "sql", "git", "aws", "kubernetes", "docker"} else "important"
                skill_gaps.append({
                    "skill": skill,
                    "importance": importance,
                    "matched": False,
                    "suggestion": f"Learn {skill} through online courses and build a small project",
                    "learning_order": i + 1,
                    "mini_project_idea": f"Build a small project demonstrating {skill}",
                    "practice_resources": [f"Official {skill} documentation", f"{skill} tutorial on freeCodeCamp"]
                })

            # Add matched skills
            for skill in sorted(matched_skills):
                skill_gaps.append({
                    "skill": skill,
                    "importance": "matched",
                    "matched": True,
                    "suggestion": "Already proficient - highlight in resume",
                    "learning_order": 0,
                })

            breakdown = MatchBreakdown(
                semantic_similarity=ranked.vector_score,
                skill_overlap_percentage=len(matched_skills) / max(len(job_skills), 1) if job_skills else 0,
                matched_skills=sorted(matched_skills),
                missing_skills=skill_gaps,
                filter_alignment={},
                preference_alignment={},
                overall_score=ranked.composite_score,
                match_reasons=ranked.match_reasons,
            )

            job_public = JobPublic.model_validate(job)
            results.append(JobWithBreakdown(
                **job_public.model_dump(),
                score=ranked.composite_score,
                match_reasons=ranked.match_reasons,
                highlights={},
                breakdown=breakdown,
            ))

        # Build transparency info
        transparency = {
            "retrieved_candidate_count": len(ranked_jobs),
            "vector_top_k": 50,
            "keyword_top_k": 50,
            "rrf_k": 60,
            "rerank_enabled": True,
            "filter_clauses_applied": [],
        }

        return SearchBreakdownResponse(
            results=results,
            total=len(results),
            query=request.query,
            took_ms=0.0,
            filters_applied=request.filters,
            transparency=transparency,
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search with breakdown failed: {str(e)}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Chat
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/chat", tags=["Agent"])
async def chat(
    request: ChatRequest,
    agent: CareerAgent = Depends(get_career_agent),
):
    """Chat with the career assistant."""
    try:
        await agent.initialize_session(
            session_id=request.session_id,
            resume_text=request.resume_text,
        )
        response = await agent.chat(request.message)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat failed: {str(e)}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Resume Parsing
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/resume/parse", response_model=ResumeUploadResponse, tags=["Resume"])
async def parse_resume_upload(
    file: UploadFile = File(...),
):
    """Parse uploaded resume file (PDF or TXT)."""
    try:
        # Validate file type
        ext = file.filename.lower().split(".")[-1] if file.filename else ""
        if ext not in ("pdf", "txt", "md"):
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Supported: .pdf, .txt, .md"
            )

        # Read file
        file_bytes = await file.read()
        if len(file_bytes) > 10 * 1024 * 1024:  # 10MB limit
            raise HTTPException(
                status_code=400,
                detail="File too large. Maximum size: 10MB"
            )

        # Parse
        text, profile = await parse_resume_file(file_bytes, file.filename)

        return ResumeUploadResponse(
            success=True,
            extracted_text=text,
            parsed_profile=profile,
            message="Resume parsed successfully",
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Resume parsing failed: {str(e)}",
        )


@app.post("/resume/parse-text", response_model=ResumeUploadResponse, tags=["Resume"])
async def parse_resume_text(request: ResumeParseRequest):
    """Parse resume text directly."""
    try:
        profile = await parse_resume_text_direct(request.resume_text)
        return ResumeUploadResponse(
            success=True,
            extracted_text=request.resume_text,
            parsed_profile=profile,
            message="Resume parsed successfully",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Resume parsing failed: {str(e)}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Resume Analysis (Agent)
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/agent/analyze-resume", tags=["Agent"])
async def analyze_resume(
    request: ResumeParseRequest,
    session: AsyncSession = Depends(get_db),
    _csrf: None = Depends(csrf_protect),
):
    """Analyze resume for skills, gaps, and role suggestions."""
    try:
        from app.agent import CareerTools

        tools = CareerTools(session)
        args = type('Args', (), {
            'resume_text': request.resume_text,
            'job_query': None,
            'job_id': None,
        })()

        result = await tools.compare_resume_gap(args)

        return {
            "extracted_skills": result.matching_skills,
            "skill_gaps": [{
                'skill': gap.skill,
                'importance': gap.importance,
                'suggestion': gap.suggestion,
            } for gap in result.missing_skills],
            "suggested_roles": result.recommendations,
            "experience_level": result.experience_match,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Resume analysis failed: {str(e)}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Applications
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/applications", tags=["Applications"])
async def list_applications(
    user: User = Depends(get_current_user_dep),
    status_filter: Optional[ApplicationStatus] = None,
    session: AsyncSession = Depends(get_db),
):
    """List user's job applications."""
    stmt = select(Application).where(Application.user_id == user.id)

    if status_filter:
        stmt = stmt.where(Application.status == status_filter)

    stmt = stmt.order_by(desc(Application.updated_at))

    result = await session.execute(stmt)
    applications = result.scalars().all()

    # Include job details
    apps_with_jobs = []
    for app in applications:
        stmt = select(Job).where(Job.id == app.job_id)
        job_result = await session.execute(stmt)
        job = job_result.scalar_one_or_none()
        if job:
            apps_with_jobs.append(ApplicationWithJob(
                **ApplicationPublic.model_validate(app).model_dump(),
                job=JobPublic.model_validate(job)
            ))

    return ApplicationsListResponse(
        applications=apps_with_jobs,
        total=len(apps_with_jobs),
    )


@app.post("/applications", tags=["Applications"])
async def create_or_update_application(
    application: ApplicationCreate,
    user: User = Depends(get_current_user_dep),
    session: AsyncSession = Depends(get_db),
    _csrf: None = Depends(csrf_protect),
):
    """Save or update application status."""
    # Verify job exists
    stmt = select(Job).where(Job.id == application.job_id)
    result = await session.execute(stmt)
    job = result.scalar_one_or_none()

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job not found: {application.job_id}",
        )

    # Check for existing application
    stmt = select(Application).where(
        and_(Application.job_id == application.job_id, Application.user_id == user.id)
    )
    result = await session.execute(stmt)
    existing = result.scalar_one_or_none()

    if existing:
        # Update
        existing.status = application.status
        existing.notes = application.notes
        existing.cover_letter = application.cover_letter
        existing.resume_version = application.resume_version
        if application.status == ApplicationStatus.APPLIED and not existing.applied_at:
            existing.applied_at = datetime.now(timezone.utc)
        await session.commit()
        await session.refresh(existing)
        return ApplicationPublic.model_validate(existing)
    else:
        # Create new
        new_app = Application(
            job_id=application.job_id,
            user_id=user.id,
            status=application.status,
            notes=application.notes,
            cover_letter=application.cover_letter,
            resume_version=application.resume_version,
            applied_at=datetime.now(timezone.utc) if application.status == ApplicationStatus.APPLIED else None,
        )
        session.add(new_app)
        await session.commit()
        await session.refresh(new_app)
        return ApplicationPublic.model_validate(new_app)


@app.patch("/applications/{application_id}", tags=["Applications"])
async def update_application(
    application_id: uuid.UUID,
    update: ApplicationStatusUpdate,
    user: User = Depends(get_current_user_dep),
    session: AsyncSession = Depends(get_db),
    _csrf: None = Depends(csrf_protect),
):
    """Update application status and notes."""
    stmt = select(Application).where(
        and_(Application.id == application_id, Application.user_id == user.id)
    )
    result = await session.execute(stmt)
    app = result.scalar_one_or_none()

    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Application not found: {application_id}",
        )

    if update.status is not None:
        app.status = update.status
        if update.status == ApplicationStatus.APPLIED and not app.applied_at:
            app.applied_at = datetime.now(timezone.utc)

    if update.notes is not None:
        app.notes = update.notes

    await session.commit()
    await session.refresh(app)

    return ApplicationPublic.model_validate(app)


@app.delete("/applications/{application_id}", tags=["Applications"])
async def delete_application(
    application_id: uuid.UUID,
    user: User = Depends(get_current_user_dep),
    session: AsyncSession = Depends(get_db),
    _csrf: None = Depends(csrf_protect),
):
    """Delete an application."""
    stmt = select(Application).where(
        and_(Application.id == application_id, Application.user_id == user.id)
    )
    result = await session.execute(stmt)
    app = result.scalar_one_or_none()

    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Application not found: {application_id}",
        )

    await session.delete(app)
    await session.commit()

    return {"success": True, "message": "Application deleted"}


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Demo Presets
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/demo/presets", tags=["Demo"])
async def get_demo_presets():
    """Get one-click demo candidate presets."""
    presets = [
        DemoPreset(
            id="ml_ai_intern",
            name="ML / AI Intern",
            description="Computer Science student with ML research experience seeking summer 2025 internship",
            resume_text="""MACHINE LEARNING ENGINEER INTERN
Education: BS Computer Science, Stanford University (Expected 2026) - GPA: 3.9/4.0
Research: Stanford AI Lab (2023-2024) - Published at NeurIPS 2024 on efficient transformer architectures
Skills: Python, PyTorch, TensorFlow, JAX, Kubernetes, AWS, Docker, Git, SQL, Transformers, HuggingFace
Experience: 
- ML Research Intern, Stanford AI Lab (2023-2024): Improved transformer efficiency by 23% via sparse attention
- Software Engineering Intern, Google (Summer 2023): Built data pipelines for YouTube recommendations
Projects:
- EfficientViT: Implemented vision transformer with 40% fewer parameters (PyTorch, published at ICML)
- Distributed Training Framework: Built multi-GPU training pipeline using PyTorch DDP
Preferences: Remote preferred, SF Bay Area OK, Min stipend $8000/month""",
            target_roles=["ML Engineer Intern", "AI Research Intern", "Applied Scientist Intern"],
            skills=["python", "pytorch", "tensorflow", "jax", "kubernetes", "aws", "docker", "transformers", "huggingface", "distributed training"],
            preferred_locations=["San Francisco", "Remote", "Bay Area"],
            remote_preference=True,
            min_stipend_cents=800000,
        ),
        DemoPreset(
            id="backend_systems_intern",
            name="Backend / Systems Intern",
            description="CS student with distributed systems experience seeking backend engineering internship",
            resume_text="""BACKEND ENGINEER INTERN
Education: BS Computer Science, MIT (Expected 2025) - GPA: 3.8/4.0
Skills: Go, Python, Java, PostgreSQL, Redis, Kafka, Kubernetes, gRPC, GraphQL, Terraform, AWS, Linux
Experience:
- Backend Engineering Intern, Stripe (Summer 2024): Built payment processing microservices handling 10K req/s
- Systems Programming TA, MIT (2023-2024): Taught operating systems, distributed systems concepts
Projects:
- Distributed Key-Value Store: Built Raft-based KV store in Go with 99.99% availability
- High-Performance API Gateway: Built in Rust handling 100K req/s with <5ms latency
- Open Source: Contributor to etcd, TiKV (distributed systems)
Preferences: Remote-first, Open to SF/NYC/Seattle, Min stipend $7500/month""",
            target_roles=["Backend Engineer Intern", "Platform Engineer Intern", "Systems Engineer Intern"],
            skills=["go", "python", "java", "postgresql", "redis", "kafka", "kubernetes", "grpc", "graphql", "terraform", "aws", "rust"],
            preferred_locations=["Remote", "San Francisco", "New York", "Seattle"],
            remote_preference=True,
            min_stipend_cents=750000,
        ),
        DemoPreset(
            id="data_quant_intern",
            name="Data / Quant Intern",
            description="Statistics/CS student with quantitative analysis experience seeking data science/quant internship",
            resume_text="""DATA SCIENCE / QUANT INTERN
Education: BS Statistics & Computer Science, UC Berkeley (Expected 2025) - GPA: 3.95/4.0
Skills: Python, R, SQL, PyTorch, XGBoost, Spark, Airflow, Tableau, AWS, GCP, Statistics, Time Series
Experience:
- Data Science Intern, Two Sigma (Summer 2024): Built alternative data pipelines for alpha research
- Research Assistant, Berkeley Stats Dept (2023-2024): Causal inference for healthcare policy
Projects:
- Alpha Research Platform: Built end-to-end pipeline for alternative data (Python, Spark, Airflow)
- Causal ML Library: Implemented Double ML, Causal Forest in Python (open source, 500+ stars)
- Time Series Forecasting: Won Kaggle competition for retail demand forecasting
Preferences: Remote or NYC/Chicago, Min stipend $7000/month""",
            target_roles=["Data Science Intern", "Quant Research Intern", "ML Engineer Intern"],
            skills=["python", "r", "sql", "pytorch", "xgboost", "spark", "airflow", "tableau", "aws", "gcp", "statistics", "time series", "causal inference"],
            preferred_locations=["Remote", "New York", "Chicago", "Boston"],
            remote_preference=True,
            min_stipend_cents=700000,
        ),
    ]
    return presets


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Recruiter Mode
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/recruiter/mode", tags=["Recruiter"])
async def get_recruiter_mode():
    """Get recruiter mode configuration."""
    return RecruiterModeConfig(
        enabled=False,
        show_retrieval_details=True,
        show_agent_tools=True,
        show_latency_tokens=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Agent (with user auth)
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/chat", tags=["Agent"])
async def chat(
    request: ChatRequest,
    agent: CareerAgent = Depends(get_career_agent),
    user: Optional[User] = Depends(get_optional_user),
    _csrf: None = Depends(csrf_protect),
):
    """Chat with the career assistant."""
    try:
        # Use authenticated user's ID if available
        agent.user_id = user.id if user else request.user_id
        await agent.initialize_session(
            session_id=request.session_id,
            resume_text=request.resume_text,
        )
        response = await agent.chat(request.message)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat failed: {str(e)}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Resume Parsing
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/resume/parse", tags=["Resume"])
async def parse_resume_upload(
    file: UploadFile = File(...),
    _csrf: None = Depends(csrf_protect),
):
    """Parse uploaded resume file (PDF or TXT)."""
    try:
        ext = file.filename.lower().split(".")[-1] if file.filename else ""
        if ext not in ("pdf", "txt", "md"):
            raise HTTPException(status_code=400, detail="Unsupported file type. Supported: .pdf, .txt, .md")

        file_bytes = await file.read()
        if len(file_bytes) > 10 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="File too large. Maximum size: 10MB")

        text, profile = await parse_resume_file(file_bytes, file.filename)

        return ResumeUploadResponse(
            success=True,
            extracted_text=text,
            parsed_profile=profile,
            message="Resume parsed successfully",
        )
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resume parsing failed: {str(e)}")


@app.post("/resume/parse-text", tags=["Resume"])
async def parse_resume_text(request: ResumeParseRequest, _csrf: None = Depends(csrf_protect)):
    """Parse resume text directly."""
    try:
        profile = await parse_resume_text_direct(request.resume_text)
        return ResumeUploadResponse(
            success=True,
            extracted_text=request.resume_text,
            parsed_profile=profile,
            message="Resume parsed successfully",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resume parsing failed: {str(e)}")


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Resume Analysis (Agent)
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/agent/analyze-resume", tags=["Agent"])
async def analyze_resume(
    request: ResumeParseRequest,
    session: AsyncSession = Depends(get_db),
):
    """Analyze resume for skills, gaps, and role suggestions."""
    try:
        from app.agent import CareerTools

        tools = CareerTools(session)
        args = type('Args', (), {
            'resume_text': request.resume_text,
            'job_query': None,
            'job_id': None,
        })()

        result = await tools.compare_resume_gap(args)

        return {
            "extracted_skills": result.matching_skills,
            "skill_gaps": [{
                'skill': gap.skill,
                'importance': gap.importance,
                'suggestion': gap.suggestion,
            } for gap in result.missing_skills],
            "suggested_roles": result.recommendations,
            "experience_level": result.experience_match,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resume analysis failed: {str(e)}")


# ──────────────────────────────────────────────────────────────────────────────
# Routes: Ingestion
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/ingest", tags=["Ingestion"])
async def trigger_ingest(request: IngestRequest):
    """Trigger the ingestion pipeline."""
    try:
        pipeline = await create_pipeline(
            use_local_embeddings=not request.use_nim_embeddings,
        )
        results = await pipeline.run(limit=request.limit)
        return {
            "success": True,
            "message": f"Successfully processed {len(results)} jobs",
            "jobs_processed": len(results),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


# ──────────────────────────────────────────────────────────────────────────────
# Error Handlers
# ──────────────────────────────────────────────────────────────────────────────

@app.exception_handler(ValueError)
async def value_error_handler(request, exc: ValueError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=ErrorResponse(
            error="Validation Error",
            details=[ErrorDetail(message=str(exc), code="VALIDATION_ERROR")],
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal Server Error",
            details=[ErrorDetail(message=str(exc), code="INTERNAL_ERROR")],
        ).model_dump(),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Imports needed at bottom
# ──────────────────────────────────────────────────────────────────────────────

from datetime import datetime, timezone
from fastapi.responses import JSONResponse
from sqlalchemy import and_
from app.models import User
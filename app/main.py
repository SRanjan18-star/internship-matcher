"""
FastAPI application for Semantic Internship & Job Matcher with Agentic Career Assistant.

Routes:
- GET  /                          - Frontend UI
- GET  /health                    - Health check
- POST /ingest                    - Trigger ingestion pipeline
- POST /search                    - Hybrid semantic + metadata search
- POST /chat                      - Career assistant chat
- POST /agent/analyze-resume      - Resume analysis
- GET  /applications              - List user applications
- POST /applications              - Save application status
"""

import uuid
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import engine, get_db, lifespan as db_lifespan, check_database_connection
from app.models import Application, ApplicationStatus, Job
from app.schemas import (
    JobSearchResult,
    SearchRequest,
    SearchResponse,
    AgentChatRequest,
    AgentChatResponse,
    ApplicationPublic,
    ApplicationCreate,
    ApplicationUpdate,
    HealthResponse,
    ErrorResponse,
    ErrorDetail,
)
from app.agent import CareerAgent
from app.ingest import create_pipeline
from app.search import generate_query_embedding, search_jobs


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
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
app.mount("/static", StaticFiles(directory="static"), name="static")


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
# Routes
# ──────────────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(session: AsyncSession = Depends(get_db)):
    """Health check endpoint."""
    db_healthy = await check_database_connection()

    return HealthResponse(
        status="healthy" if db_healthy else "degraded",
        version="0.1.0",
        database=db_healthy,
        embedding_service=True,  # Would check embedding service in production
        llm_service=True,  # Would check LLM service in production
        timestamp=datetime.now(timezone.utc),
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def trigger_ingest(request: IngestRequest):
    """Trigger the ingestion pipeline."""
    try:
        pipeline = await create_pipeline(
            use_local_embeddings=not request.use_nim_embeddings,
        )
        results = await pipeline.run(limit=request.limit)

        return IngestResponse(
            success=True,
            message=f"Successfully processed {len(results)} jobs",
            jobs_processed=len(results),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion failed: {str(e)}",
        )


@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search(
    request: SearchRequest,
    session: AsyncSession = Depends(get_db),
):
    """Hybrid semantic + metadata search for jobs."""
    try:
        # Generate query embedding
        query_embedding = await generate_query_embedding(request.query)

        # Execute search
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
            took_ms=0.0,  # Would measure actual time in production
            filters_applied=request.filters,
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search failed: {str(e)}",
        )


@app.post("/chat", response_model=AgentChatResponse, tags=["Agent"])
async def chat(
    request: ChatRequest,
    agent: CareerAgent = Depends(get_career_agent),
):
    """Chat with the career assistant."""
    try:
        # Initialize agent session
        await agent.initialize_session(
            session_id=request.session_id,
            resume_text=request.resume_text,
        )

        # Process message
        response = await agent.chat(request.message)

        return response

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat failed: {str(e)}",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Resume Analysis Endpoint
# ──────────────────────────────────────────────────────────────────────────────

class ResumeAnalysisRequest(BaseModel):
    """Request to analyze resume."""
    resume_text: str = Field(..., min_length=50, max_length=50000)
    target_roles: Optional[List[str]] = None


class ResumeAnalysisResponse(BaseModel):
    """Resume analysis response."""
    extracted_skills: List[str]
    skill_gaps: List[dict]
    suggested_roles: List[str]
    experience_level: str
    embedding: Optional[List[float]] = None


@app.post("/agent/analyze-resume", response_model=ResumeAnalysisResponse, tags=["Agent"])
async def analyze_resume(
    request: ResumeAnalysisRequest,
    session: AsyncSession = Depends(get_db),
):
    """Analyze resume for skills, gaps, and role suggestions."""
    try:
        from app.ingest import create_pipeline
        from app.agent import CareerTools

        pipeline = await create_pipeline(use_local_embeddings=True)
        tools = CareerTools(session)

        # Create a mock search_jobs function for the tools
        # Use the pipeline's LLM extractor
        args = type('Args', (), {
            'resume_text': request.resume_text,
            'job_query': None,
            'job_id': None,
        })()

        result = await tools.compare_resume_gap(args)

        return ResumeAnalysisResponse(
            extracted_skills=result.matching_skills,
            skill_gaps=[{
                'skill': gap.skill,
                'importance': gap.importance,
                'suggestion': gap.suggestion,
            } for gap in result.missing_skills],
            suggested_roles=result.recommendations,
            experience_level=result.experience_match,
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Resume analysis failed: {str(e)}",
        )


@app.get("/applications", response_model=ApplicationsListResponse, tags=["Applications"])
async def list_applications(
    user_id: uuid.UUID,
    status_filter: Optional[ApplicationStatus] = None,
    session: AsyncSession = Depends(get_db),
):
    """List user's job applications."""
    stmt = select(Application).where(Application.user_id == user_id)

    if status_filter:
        stmt = stmt.where(Application.status == status_filter)

    stmt = stmt.order_by(desc(Application.updated_at))

    result = await session.execute(stmt)
    applications = result.scalars().all()

    return ApplicationsListResponse(
        applications=[ApplicationPublic.model_validate(app) for app in applications],
        total=len(applications),
    )


@app.post("/applications", response_model=ApplicationPublic, tags=["Applications"])
async def create_or_update_application(
    application: ApplicationCreate,
    user_id: uuid.UUID,
    session: AsyncSession = Depends(get_db),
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
        and_(Application.job_id == application.job_id, Application.user_id == user_id)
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
            user_id=user_id,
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


@app.patch("/applications/{application_id}", response_model=ApplicationPublic, tags=["Applications"])
async def update_application(
    application_id: uuid.UUID,
    update: ApplicationUpdate,
    user_id: uuid.UUID,
    session: AsyncSession = Depends(get_db),
):
    """Update application details."""
    stmt = select(Application).where(
        and_(Application.id == application_id, Application.user_id == user_id)
    )
    result = await session.execute(stmt)
    app = result.scalar_one_or_none()

    if not app:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Application not found: {application_id}",
        )

    # Update fields
    if update.status is not None:
        app.status = update.status
        if update.status == ApplicationStatus.APPLIED and not app.applied_at:
            app.applied_at = datetime.now(timezone.utc)

    if update.notes is not None:
        app.notes = update.notes

    if update.cover_letter is not None:
        app.cover_letter = update.cover_letter

    if update.resume_version is not None:
        app.resume_version = update.resume_version

    if update.applied_at is not None:
        app.applied_at = update.applied_at

    await session.commit()
    await session.refresh(app)

    return ApplicationPublic.model_validate(app)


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
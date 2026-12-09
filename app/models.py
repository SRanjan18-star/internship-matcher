"""SQLAlchemy ORM models with pgvector support."""

import enum
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ---------------------------------------------------------------------------
# Base Class
# ---------------------------------------------------------------------------
class Base(DeclarativeBase):
    """Base class for all models."""

    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class JobType(str, enum.Enum):
    """Job type classification."""

    INTERNSHIP = "internship"
    FULL_TIME = "full-time"
    CONTRACT = "contract"
    PART_TIME = "part-time"
    VOLUNTEER = "volunteer"


class ExperienceLevel(str, enum.Enum):
    """Experience level classification."""

    ENTRY = "entry"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"
    PRINCIPAL = "principal"


class ApplicationStatus(str, enum.Enum):
    """Application status tracking."""

    SAVED = "saved"
    APPLIED = "applied"
    INTERVIEWING = "interviewing"
    OFFER = "offer"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


class JobSource(str, enum.Enum):
    """Job source identifiers."""

    GITHUB = "github"
    REMOTEOK = "remoteok"
    ARBEITNOW = "arbeitnow"
    JOBICY = "jobicy"
    ADZUNA = "adzuna"
    JSEARCH = "jsearch"
    LINKEDIN = "linkedin"
    COMPANY_CAREER = "company_career"
    MANUAL = "manual"


# ---------------------------------------------------------------------------
# Jobs Table
# ---------------------------------------------------------------------------
class Job(Base):
    """Job/Internship posting with vector embedding."""

    __tablename__ = "jobs"
    __table_args__ = (
        UniqueConstraint("source", "source_id", name="uq_job_source_source_id"),
        UniqueConstraint("source_url", name="uq_job_source_url"),
        Index("ix_jobs_embedding", "embedding", postgresql_using="hnsw", postgresql_ops={"embedding": "vector_cosine_ops"}),
        Index("ix_jobs_skills", "skills", postgresql_using="gin"),
        Index("ix_jobs_posted_at", "posted_at"),
        Index("ix_jobs_location", "location"),
        Index("ix_jobs_job_type", "job_type"),
        Index("ix_jobs_experience_level", "experience_level"),
        Index("ix_jobs_company", "company"),
        Index("ix_jobs_is_remote", "is_remote"),
        {"comment": "Job postings with semantic embeddings"},
    )

    # Primary Key
    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        comment="Unique job identifier",
    )

    # Source Tracking
    source: Mapped[JobSource] = mapped_column(
        Enum(JobSource, native_enum=False, length=50),
        nullable=False,
        comment="Origin source of the job posting",
    )
    source_id: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
        comment="Original ID from source system",
    )

    # Core Job Details
    title: Mapped[str] = mapped_column(
        String(300),
        nullable=False,
        comment="Job title",
    )
    company: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
        comment="Company name",
    )
    role: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
        comment="Role/category (e.g., Software Engineer, ML Intern)",
    )

    # Skills & Requirements
    skills: Mapped[List[str]] = mapped_column(
        JSON,
        default=list,
        nullable=False,
        comment="Extracted skill tags",
    )

    # Compensation
    stipend_min: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        comment="Minimum monthly stipend/salary in USD cents",
    )
    stipend_max: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
        comment="Maximum monthly stipend/salary in USD cents",
    )

    # Location & Type
    location: Mapped[Optional[str]] = mapped_column(
        String(200),
        nullable=True,
        comment="Job location (city, state, country)",
    )
    is_remote: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
        comment="Whether position is remote-friendly",
    )
    job_type: Mapped[JobType] = mapped_column(
        Enum(JobType, native_enum=False, length=50),
        default=JobType.FULL_TIME,
        nullable=False,
        comment="Employment type",
    )
    experience_level: Mapped[ExperienceLevel] = mapped_column(
        Enum(ExperienceLevel, native_enum=False, length=50),
        default=ExperienceLevel.ENTRY,
        nullable=False,
        comment="Required experience level",
    )

    # Source & Content
    source_url: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        unique=True,
        comment="Original job posting URL",
    )
    raw_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Full raw job description text",
    )

    # Vector Embedding (Nemotron-3-Ultra: 4096 dimensions)
    embedding: Mapped[Optional[List[float]]] = mapped_column(
        Vector(4096),
        nullable=True,
        comment="Semantic embedding vector",
    )

    # Metadata
    metadata_: Mapped[Dict[str, Any]] = mapped_column(
        "metadata",
        JSON,
        default=dict,
        nullable=False,
        comment="Additional source metadata",
    )

    # Timestamps
    posted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="When job was posted",
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="When job expires",
    )
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        comment="When we fetched this job",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        comment="Record creation timestamp",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
        comment="Record last update timestamp",
    )

    # Relationships
    applications: Mapped[List["Application"]] = relationship(
        "Application",
        back_populates="job",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    def __repr__(self) -> str:
        return f"<Job(id={self.id}, title='{self.title}', company='{self.company}')>"


# ---------------------------------------------------------------------------
# Applications Table
# ---------------------------------------------------------------------------
class Application(Base):
    """User job application tracking."""

    __tablename__ = "applications"
    __table_args__ = (
        Index("ix_applications_job_id", "job_id"),
        Index("ix_applications_status", "status"),
        Index("ix_applications_user_job", "user_id", "job_id", unique=True),
        {"comment": "User application tracking"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # Foreign Keys
    job_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        nullable=False,
        index=True,
        comment="User identifier (references auth system)",
    )

    # Application Details
    status: Mapped[ApplicationStatus] = mapped_column(
        Enum(ApplicationStatus, native_enum=False, length=50),
        default=ApplicationStatus.SAVED,
        nullable=False,
    )
    notes: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="User notes about this application",
    )
    cover_letter: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Generated or custom cover letter",
    )
    resume_version: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
        comment="Resume version used for this application",
    )

    # Timestamps
    applied_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        comment="When application was submitted",
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    job: Mapped["Job"] = relationship("Job", back_populates="applications", lazy="selectin")

    def __repr__(self) -> str:
        return f"<Application(id={self.id}, job_id={self.job_id}, status={self.status})>"


# ---------------------------------------------------------------------------
# Users Table (Minimal - for agent memory)
# ---------------------------------------------------------------------------
class User(Base):
    """User profile for agent personalization."""

    __tablename__ = "users"
    __table_args__ = (
        Index("ix_users_email", "email", unique=True),
        {"comment": "User profiles for career assistant"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    email: Mapped[Optional[str]] = mapped_column(
        String(255),
        unique=True,
        nullable=True,
        comment="User email (optional)",
    )
    resume_text: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
        comment="Parsed resume text",
    )
    resume_embedding: Mapped[Optional[List[float]]] = mapped_column(
        Vector(4096),
        nullable=True,
        comment="Resume embedding for semantic matching",
    )
    preferences: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
        comment="User preferences (roles, locations, salary, etc.)",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id}, email={self.email})>"


# ---------------------------------------------------------------------------
# OTP Verification Table
# ---------------------------------------------------------------------------
class OTPVerification(Base):
    """OTP verification records for email authentication."""

    __tablename__ = "otp_verifications"
    __table_args__ = (
        Index("ix_otp_email", "email"),
        Index("ix_otp_expires_at", "expires_at"),
        Index("ix_otp_created_at", "created_at"),
        {"comment": "OTP verification records for email authentication"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
        comment="User email address",
    )
    otp_hash: Mapped[str] = mapped_column(
        String(64),  # SHA-256 hex
        nullable=False,
        comment="Hashed OTP for verification",
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        comment="OTP expiry timestamp",
    )
    attempts: Mapped[int] = mapped_column(
        Integer,
        default=0,
        nullable=False,
        comment="Number of verification attempts",
    )
    action: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        comment="Action type: 'request' or 'verify'",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        comment="Record creation timestamp",
    )

    def __repr__(self) -> str:
        return f"<OTPVerification(email={self.email}, action={self.action})>"


# ---------------------------------------------------------------------------
# Conversations Table (Agent Memory)
# ---------------------------------------------------------------------------
class Conversation(Base):
    """Conversation history for stateful agent."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_user_id", "user_id"),
        Index("ix_conversations_session_id", "session_id"),
        Index("ix_conversations_updated_at", "updated_at"),
        {"comment": "Agent conversation state"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    session_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
        comment="Session identifier",
    )
    messages: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON,
        default=list,
        nullable=False,
        comment="Full message history",
    )
    context: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
        comment="Retrieved jobs, user profile snapshot, etc.",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<Conversation(id={self.id}, session_id={self.session_id})>"


# ---------------------------------------------------------------------------
# Evaluation Runs Table
# ---------------------------------------------------------------------------
class EvalRun(Base):
    """Offline evaluation tracking."""

    __tablename__ = "eval_runs"
    __table_args__ = (
        Index("ix_eval_runs_created_at", "created_at"),
        {"comment": "Offline evaluation metrics"},
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    query: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="Search query",
    )
    retrieved_ids: Mapped[List[uuid.UUID]] = mapped_column(
        JSON,
        default=list,
        nullable=False,
        comment="Retrieved job IDs in order",
    )
    expected_ids: Mapped[Optional[List[uuid.UUID]]] = mapped_column(
        JSON,
        default=list,
        nullable=True,
        comment="Expected relevant job IDs",
    )
    metrics: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
        comment="Computed metrics (recall@k, ndcg, etc.)",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<EvalRun(id={self.id}, query='{self.query[:50]}...')>"
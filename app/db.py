"""Database engine, session, and pgvector integration."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator, Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool
from sqlalchemy.engine import URL

from app.config import settings
from app.models import Base


# ---------------------------------------------------------------------------
# Engine Creation
# ---------------------------------------------------------------------------
def create_engine() -> AsyncEngine:
    """Create async SQLAlchemy engine with pgvector support."""
    is_supabase = "pooler.supabase.com" in str(settings.database_url)
    
    # Ensure async driver is used
    db_url = str(settings.database_url)
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+asyncpg://", 1)
    elif db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+asyncpg://", 1)
    
    engine_kwargs = {
        "url": db_url,
        "echo": settings.is_development,
        "pool_pre_ping": True,
        "pool_recycle": 300,
    }
    
    if is_supabase:
        # NullPool doesn't support pool_size/max_overflow
        engine_kwargs["poolclass"] = NullPool
    else:
        engine_kwargs["pool_size"] = 10
        engine_kwargs["max_overflow"] = 20
    
    # Create engine with proper type hints
    engine = create_async_engine(db_url, **{k: v for k, v in engine_kwargs.items() if k != "url"})

    # Register pgvector type with the sync engine for DDL operations
    @event.listens_for(engine.sync_engine, "connect")
    def register_vector(dbapi_connection, connection_record):
        """Register pgvector types on each new connection."""
        try:
            from pgvector.psycopg2 import register_vector
            register_vector(dbapi_connection)
        except Exception:
            # Silently fail if pgvector not available on this connection
            pass

    return engine


# Global engine instance
engine: AsyncEngine = create_engine()

# Session factory
async_session_maker = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


# ---------------------------------------------------------------------------
# Session Dependency
# ---------------------------------------------------------------------------
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency for database sessions."""
    async with async_session_maker() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# ---------------------------------------------------------------------------
# Lifespan Management
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app):
    """Application lifespan handler for startup/shutdown."""
    # Startup
    if settings.is_development:
        # Create tables in development (use Alembic in production)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    yield

    # Shutdown
    await engine.dispose()


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
async def check_database_connection() -> bool:
    """Verify database connectivity."""
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Vector Type Export (for models)
# ---------------------------------------------------------------------------
__all__ = [
    "engine",
    "async_session_maker",
    "get_db",
    "lifespan",
    "check_database_connection",
    "Vector",
]
"""Configuration management using Pydantic Settings."""

# mypy: disable-error-code="arg-type"
from functools import lru_cache
from typing import Literal, Optional, Union

from pydantic import Field, PostgresDsn, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # =========================================================================
    # Database (Required)
    # =========================================================================
    database_url: PostgresDsn = Field(
        ...,
        description="PostgreSQL connection string with pgvector support (Supabase)",
        validation_alias="DATABASE_URL",
    )

    # =========================================================================
    # LLM Provider Configuration
    # =========================================================================
    # Primary: NVIDIA NIM
    nvidia_api_key: Optional[SecretStr] = Field(
        default=None,
        description="NVIDIA API key for NIM inference",
        validation_alias="NVIDIA_API_KEY",
    )
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="NVIDIA NIM base URL",
        validation_alias="NVIDIA_BASE_URL",
    )

    # Fallback: OpenAI-compatible
    openai_api_key: Optional[SecretStr] = Field(
        default=None,
        description="OpenAI-compatible API key (fallback)",
        validation_alias="OPENAI_API_KEY",
    )
    openai_base_url: Optional[str] = Field(
        default=None,
        description="OpenAI-compatible base URL (fallback)",
        validation_alias="OPENAI_BASE_URL",
    )

    # Model Selection
    llm_model: str = Field(
        default="nvidia/nemotron-3-ultra-550b-a55b",
        description="LLM model identifier for chat/completion",
        validation_alias="LLM_MODEL",
    )
    embedding_model: str = Field(
        default="nvidia/nemotron-3-ultra-550b-a55b",
        description="Embedding model identifier",
        validation_alias="EMBEDDING_MODEL",
    )
    embedding_dim: int = Field(
        default=4096,
        description="Embedding vector dimension (must match model)",
        validation_alias="EMBEDDING_DIM",
    )

    # =========================================================================
    # Application Settings
    # =========================================================================
    app_env: Literal["development", "staging", "production"] = Field(
        default="development",
        validation_alias="APP_ENV",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        validation_alias="LOG_LEVEL",
    )
    secret_key: SecretStr = Field(
        ...,
        description="Secret key for session signing, JWT, etc.",
        validation_alias="SECRET_KEY",
    )

    # =========================================================================
    # Ingestion Pipeline
    # =========================================================================
    ingest_batch_size: int = Field(
        default=32,
        ge=1,
        le=128,
        validation_alias="INGEST_BATCH_SIZE",
    )
    ingest_chunk_size: int = Field(
        default=512,
        ge=128,
        le=2048,
        validation_alias="INGEST_CHUNK_SIZE",
    )
    ingest_chunk_overlap: int = Field(
        default=50,
        ge=0,
        le=256,
        validation_alias="INGEST_CHUNK_OVERLAP",
    )

    # =========================================================================
    # Search Configuration
    # =========================================================================
    search_vector_top_k: int = Field(
        default=50,
        ge=1,
        le=200,
        validation_alias="SEARCH_VECTOR_TOP_K",
    )
    search_keyword_top_k: int = Field(
        default=50,
        ge=1,
        le=200,
        validation_alias="SEARCH_KEYWORD_TOP_K",
    )
    search_rrf_k: int = Field(
        default=60,
        ge=1,
        le=200,
        validation_alias="SEARCH_RRF_K",
    )
    search_rerank_enabled: bool = Field(
        default=True,
        validation_alias="SEARCH_RERANK_ENABLED",
    )
    search_rerank_top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        validation_alias="SEARCH_RERANK_TOP_K",
    )

    # =========================================================================
    # Agent Configuration
    # =========================================================================
    agent_max_steps: int = Field(
        default=5,
        ge=1,
        le=20,
        validation_alias="AGENT_MAX_STEPS",
    )
    agent_temperature: float = Field(
        default=0.3,
        ge=0.0,
        le=2.0,
        validation_alias="AGENT_TEMPERATURE",
    )
    agent_max_tokens: int = Field(
        default=2048,
        ge=256,
        le=8192,
        validation_alias="AGENT_MAX_TOKENS",
    )

    # =========================================================================
    # Rate Limiting
    # =========================================================================
    rate_limit_requests: int = Field(
        default=60,
        ge=1,
        validation_alias="RATE_LIMIT_REQUESTS",
    )
    rate_limit_window: int = Field(
        default=60,
        ge=1,
        validation_alias="RATE_LIMIT_WINDOW",
    )

    # =========================================================================
    # CORS Configuration
    # =========================================================================
    allowed_origins: str = Field(
        default="*",
        description="Comma-separated list of allowed CORS origins",
        validation_alias="ALLOWED_ORIGINS",
    )

    # =========================================================================
    # Computed Properties
    # =========================================================================
    @property
    def effective_api_key(self) -> SecretStr:
        """Get the effective API key (NVIDIA preferred, OpenAI fallback)."""
        if self.nvidia_api_key:
            return self.nvidia_api_key
        if self.openai_api_key:
            return self.openai_api_key
        raise ValueError(
            "No API key configured. Set NVIDIA_API_KEY or OPENAI_API_KEY."
        )

    @property
    def effective_base_url(self) -> str:
        """Get the effective base URL."""
        if self.nvidia_api_key and self.nvidia_base_url:
            return self.nvidia_base_url
        if self.openai_api_key and self.openai_base_url:
            return self.openai_base_url
        return self.nvidia_base_url  # default

    @property
    def is_production(self) -> bool:
        """Check if running in production."""
        return self.app_env == "production"

    @property
    def is_development(self) -> bool:
        """Check if running in development."""
        return self.app_env == "development"

    # =========================================================================
    # Validators
    # =========================================================================
    @field_validator("database_url", mode="before")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        """Ensure DATABASE_URL is set and valid."""
        if not v or v.strip() == "":
            raise ValueError(
                "DATABASE_URL is required. Set it in .env or environment."
            )
        return v

    @field_validator("secret_key", mode="before")
    @classmethod
    def validate_secret_key(cls, v: str) -> str:
        """Ensure SECRET_KEY is set and has sufficient entropy."""
        if not v or v.strip() == "":
            raise ValueError(
                "SECRET_KEY is required. Generate with: openssl rand -hex 32"
            )
        stripped = v.strip()
        if len(stripped) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters")
        return stripped

    @field_validator("embedding_dim", mode="before")
    @classmethod
    def validate_embedding_dim(cls, v: Union[str, int]) -> int:
        """Validate embedding dimension is positive, coercing from string if needed."""
        if isinstance(v, str):
            v = v.strip()
            if not v:
                raise ValueError("EMBEDDING_DIM cannot be empty")
            try:
                v = int(v)
            except ValueError:
                raise ValueError(f"EMBEDDING_DIM must be an integer, got: {v}")
        if v <= 0:
            raise ValueError("EMBEDDING_DIM must be positive")
        return v

    @field_validator(
        "ingest_batch_size",
        "ingest_chunk_size",
        "ingest_chunk_overlap",
        "search_vector_top_k",
        "search_keyword_top_k",
        "search_rrf_k",
        "search_rerank_top_k",
        "agent_max_steps",
        "agent_max_tokens",
        "rate_limit_requests",
        "rate_limit_window",
        mode="before",
    )
    @classmethod
    def validate_int_fields(cls, v: Union[str, int]) -> int:
        """Coerce string values to int for integer fields."""
        if isinstance(v, str):
            v = v.strip()
            if not v:
                raise ValueError("Value cannot be empty")
            try:
                return int(v)
            except ValueError:
                raise ValueError(f"Expected integer, got: {v}")
        return v

    @field_validator("agent_temperature", mode="before")
    @classmethod
    def validate_float_fields(cls, v: Union[str, float]) -> float:
        """Coerce string values to float for float fields."""
        if isinstance(v, str):
            v = v.strip()
            if not v:
                raise ValueError("Value cannot be empty")
            try:
                return float(v)
            except ValueError:
                raise ValueError(f"Expected float, got: {v}")
        return v

    @field_validator("search_rerank_enabled", mode="before")
    @classmethod
    def validate_bool_fields(cls, v: Union[str, bool]) -> bool:
        """Coerce string values to bool for boolean fields."""
        if isinstance(v, str):
            v = v.strip().lower()
            if v in ("true", "1", "yes", "on"):
                return True
            if v in ("false", "0", "no", "off"):
                return False
            raise ValueError(f"Expected boolean, got: {v}")
        return v

    def validate_required_keys(self) -> None:
        """Validate all required keys are present at runtime."""
        errors = []

        if not self.nvidia_api_key and not self.openai_api_key:
            errors.append(
                "At least one of NVIDIA_API_KEY or OPENAI_API_KEY must be set"
            )

        if self.nvidia_api_key and not self.nvidia_base_url:
            errors.append("NVIDIA_BASE_URL is required when NVIDIA_API_KEY is set")

        if self.openai_api_key and not self.openai_base_url:
            errors.append("OPENAI_BASE_URL is required when OPENAI_API_KEY is set")

        if errors:
            raise ValueError("Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    settings = Settings(  # type: ignore[call-arg,arg-type]
        database_url="postgresql://dummy:dummy@localhost:5432/dummy",  # Will be loaded from env
        secret_key="dummy-secret-key-for-type-checking-only",  # Will be loaded from env
    )
    settings.validate_required_keys()
    return settings


# Global settings instance
settings = get_settings()  # type: ignore[assignment]
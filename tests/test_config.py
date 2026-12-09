#!/usr/bin/env python3
"""
Unit tests for app/config.py - testing environment variable parsing and validation.
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import Settings, get_settings


# ──────────────────────────────────────────────────────────────────────────────
# Test Fixtures
# ──────────────────────────────────────────────────────────────────────────────

VALID_ENV = {
    "DATABASE_URL": "postgresql://user:pass@localhost:5432/db",
    "NVIDIA_API_KEY": "nvapi-test-key",
    "NVIDIA_BASE_URL": "https://integrate.api.nvidia.com/v1",
    "SECRET_KEY": "a" * 32,
}


def create_settings(**overrides):
    """Create Settings instance with test environment."""
    env = {**VALID_ENV}
    for k, v in overrides.items():
        if v is None:
            env[k] = ""  # Empty string to unset
        elif isinstance(v, (int, float, bool)):
            env[k] = str(v)
        else:
            env[k] = v
    with patch.dict(os.environ, env, clear=True):
        return Settings()


# ──────────────────────────────────────────────────────────────────────────────
# Integer Field Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("env_val,expected", [
    ("4096", 4096),
    ("  384  ", 384),
    ("1024", 1024),
    (4096, 4096),  # Already int
])
def test_embedding_dim_from_string(env_val, expected):
    """Test EMBEDDING_DIM parsing from string with whitespace."""
    settings = create_settings(EMBEDDING_DIM=env_val)
    assert settings.embedding_dim == expected


@pytest.mark.parametrize("field,env_val,expected", [
    ("INGEST_BATCH_SIZE", "16", 16),
    ("INGEST_CHUNK_SIZE", "  256  ", 256),
    ("INGEST_CHUNK_OVERLAP", "25", 25),
    ("SEARCH_VECTOR_TOP_K", "100", 100),
    ("SEARCH_KEYWORD_TOP_K", "  75  ", 75),
    ("SEARCH_RRF_K", "50", 50),
    ("SEARCH_RERANK_TOP_K", "5", 5),
    ("AGENT_MAX_STEPS", "10", 10),
    ("AGENT_MAX_TOKENS", "4096", 4096),
    ("RATE_LIMIT_REQUESTS", "100", 100),
    ("RATE_LIMIT_WINDOW", "120", 120),
])
def test_int_fields_from_string(field, env_val, expected):
    """Test all integer fields parse from string with whitespace."""
    settings = create_settings(**{field: env_val})
    assert getattr(settings, field.lower()) == expected


def test_embedding_dim_invalid_string():
    """Test EMBEDDING_DIM rejects non-integer strings."""
    with pytest.raises(ValueError, match="must be an integer"):
        create_settings(EMBEDDING_DIM="not-a-number")


def test_embedding_dim_zero():
    """Test EMBEDDING_DIM rejects zero."""
    with pytest.raises(ValueError, match="must be positive"):
        create_settings(EMBEDDING_DIM="0")


def test_embedding_dim_negative():
    """Test EMBEDDING_DIM rejects negative."""
    with pytest.raises(ValueError, match="must be positive"):
        create_settings(EMBEDDING_DIM="-100")


def test_int_field_invalid_string():
    """Test integer fields reject non-integer strings."""
    with pytest.raises(ValueError, match="Expected integer"):
        create_settings(INGEST_BATCH_SIZE="not-a-number")


def test_int_field_empty_string():
    """Test integer fields reject empty strings."""
    with pytest.raises(ValueError, match="cannot be empty"):
        create_settings(INGEST_BATCH_SIZE="  ")


# ──────────────────────────────────────────────────────────────────────────────
# Float Field Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("env_val,expected", [
    ("0.5", 0.5),
    ("  1.0  ", 1.0),
    ("2.0", 2.0),
    (0.3, 0.3),  # Already float
])
def test_agent_temperature_from_string(env_val, expected):
    """Test AGENT_TEMPERATURE parsing from string with whitespace."""
    settings = create_settings(AGENT_TEMPERATURE=env_val)
    assert settings.agent_temperature == expected


def test_agent_temperature_invalid_string():
    """Test AGENT_TEMPERATURE rejects non-float strings."""
    with pytest.raises(ValueError, match="Expected float"):
        create_settings(AGENT_TEMPERATURE="not-a-float")


# ──────────────────────────────────────────────────────────────────────────────
# Boolean Field Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("env_val,expected", [
    ("true", True),
    ("True", True),
    ("TRUE", True),
    ("1", True),
    ("yes", True),
    ("on", True),
    ("false", False),
    ("False", False),
    ("FALSE", False),
    ("0", False),
    ("no", False),
    ("off", False),
    (True, True),  # Already bool
    (False, False),
])
def test_search_rerank_enabled_from_string(env_val, expected):
    """Test SEARCH_RERANK_ENABLED parsing from various string formats."""
    settings = create_settings(SEARCH_RERANK_ENABLED=env_val)
    assert settings.search_rerank_enabled == expected


def test_bool_field_invalid_string():
    """Test boolean fields reject invalid strings."""
    with pytest.raises(ValueError, match="Expected boolean"):
        create_settings(SEARCH_RERANK_ENABLED="maybe")


# ──────────────────────────────────────────────────────────────────────────────
# Required Field Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_database_url_required():
    """Test DATABASE_URL is required."""
    with pytest.raises(ValueError, match="DATABASE_URL is required"):
        create_settings(DATABASE_URL="")


def test_database_url_whitespace():
    """Test DATABASE_URL rejects whitespace-only."""
    with pytest.raises(ValueError, match="DATABASE_URL is required"):
        create_settings(DATABASE_URL="   ")


def test_secret_key_required():
    """Test SECRET_KEY is required."""
    with pytest.raises(ValueError, match="SECRET_KEY is required"):
        create_settings(SECRET_KEY="")


def test_secret_key_too_short():
    """Test SECRET_KEY rejects short keys."""
    with pytest.raises(ValueError, match="at least 32 characters"):
        create_settings(SECRET_KEY="short")


def test_secret_key_from_string():
    """Test SECRET_KEY accepts valid string."""
    settings = create_settings(SECRET_KEY="a" * 32)
    assert settings.secret_key.get_secret_value() == "a" * 32


def test_secret_key_whitespace():
    """Test SECRET_KEY strips whitespace."""
    settings = create_settings(SECRET_KEY="  " + "b" * 32 + "  ")
    assert settings.secret_key.get_secret_value() == "b" * 32


# ──────────────────────────────────────────────────────────────────────────────
# API Key Validation Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_validate_required_keys_success_nvidia():
    """Test validation passes with NVIDIA_API_KEY."""
    settings = create_settings(NVIDIA_API_KEY="nvapi-test", NVIDIA_BASE_URL="https://test.com")
    # Should not raise
    settings.validate_required_keys()


def test_validate_required_keys_success_openai():
    """Test validation passes with OPENAI_API_KEY."""
    settings = create_settings(
        NVIDIA_API_KEY=None,
        OPENAI_API_KEY="sk-test",
        OPENAI_BASE_URL="https://test.com",
    )
    # Should not raise
    settings.validate_required_keys()


def test_validate_required_keys_no_api_key():
    """Test validation fails with no API keys."""
    settings = create_settings(NVIDIA_API_KEY=None, OPENAI_API_KEY=None)
    with pytest.raises(ValueError, match="At least one of NVIDIA_API_KEY or OPENAI_API_KEY"):
        settings.validate_required_keys()


def test_validate_required_keys_missing_nvidia_base_url():
    """Test validation fails when NVIDIA_API_KEY set but no base URL."""
    settings = create_settings(NVIDIA_API_KEY="nvapi-test", NVIDIA_BASE_URL="")
    with pytest.raises(ValueError, match="NVIDIA_BASE_URL is required"):
        settings.validate_required_keys()


def test_validate_required_keys_missing_openai_base_url():
    """Test validation fails when OPENAI_API_KEY set but no base URL."""
    settings = create_settings(
        NVIDIA_API_KEY=None,
        OPENAI_API_KEY="sk-test",
        OPENAI_BASE_URL="",
    )
    with pytest.raises(ValueError, match="OPENAI_BASE_URL is required"):
        settings.validate_required_keys()


# ──────────────────────────────────────────────────────────────────────────────
# Computed Properties Tests
# ──────────────────────────────────────────────────────────────────────────────

def test_effective_api_key_nvidia():
    """Test effective_api_key returns NVIDIA when set."""
    settings = create_settings(NVIDIA_API_KEY="nvapi-test", OPENAI_API_KEY="sk-test")
    assert settings.effective_api_key.get_secret_value() == "nvapi-test"


def test_effective_api_key_openai_fallback():
    """Test effective_api_key falls back to OpenAI."""
    settings = create_settings(NVIDIA_API_KEY=None, OPENAI_API_KEY="sk-test")
    assert settings.effective_api_key.get_secret_value() == "sk-test"


def test_effective_base_url_nvidia():
    """Test effective_base_url returns NVIDIA when NVIDIA key set."""
    settings = create_settings(
        NVIDIA_API_KEY="nvapi-test",
        NVIDIA_BASE_URL="https://nvidia.com/v1",
        OPENAI_API_KEY="sk-test",
        OPENAI_BASE_URL="https://openai.com/v1",
    )
    assert settings.effective_base_url == "https://nvidia.com/v1"


def test_effective_base_url_openai_fallback():
    """Test effective_base_url falls back to OpenAI."""
    settings = create_settings(
        NVIDIA_API_KEY=None,
        OPENAI_API_KEY="sk-test",
        OPENAI_BASE_URL="https://openai.com/v1",
    )
    assert settings.effective_base_url == "https://openai.com/v1"


def test_is_production():
    """Test is_production property."""
    assert create_settings(APP_ENV="production").is_production is True
    assert create_settings(APP_ENV="staging").is_production is False
    assert create_settings(APP_ENV="development").is_production is False


def test_is_development():
    """Test is_development property."""
    assert create_settings(APP_ENV="development").is_development is True
    assert create_settings(APP_ENV="staging").is_development is False
    assert create_settings(APP_ENV="production").is_development is False


# ──────────────────────────────────────────────────────────────────────────────
# get_settings() Cache Test
# ──────────────────────────────────────────────────────────────────────────────

def test_get_settings_cached():
    """Test get_settings returns cached instance."""
    with patch.dict(os.environ, VALID_ENV, clear=True):
        settings1 = get_settings()
        settings2 = get_settings()
        assert settings1 is settings2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
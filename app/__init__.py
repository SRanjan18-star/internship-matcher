"""Internship Matcher - Semantic Job Matching with Agentic Career Assistant."""

__version__ = "0.1.0"
__author__ = "Smruti Ranjan Sahu"

from app.config import settings
from app.auth import (
    get_current_user_dep,
    get_optional_user,
    request_otp,
    verify_otp,
    create_session_cookie,
    set_session_cookie,
    clear_session_cookie,
)

__all__ = [
    "settings",
    "search_jobs",
    "generate_query_embedding",
    "HybridSearchService",
    "CareerAgent",
    "CareerTools",
    "get_current_user_dep",
    "get_optional_user",
    "request_otp",
    "verify_otp",
    "create_session_cookie",
    "set_session_cookie",
    "clear_session_cookie",
]
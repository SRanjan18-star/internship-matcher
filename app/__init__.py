"""Internship Matcher - Semantic Job Matching with Agentic Career Assistant."""

__version__ = "0.1.0"
__author__ = "Smruti Ranjan Sahu"

from app.config import settings

__all__ = [
    "settings",
    "search_jobs",
    "generate_query_embedding",
    "HybridSearchService",
    "CareerAgent",
    "CareerTools",
]
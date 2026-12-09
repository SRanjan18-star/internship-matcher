"""
Structured extraction and vector embedding generation for job postings.

Features:
- Pydantic schema for parsed job data
- LLM-based structured extraction (NVIDIA NIM / OpenAI-compatible)
- Local embedding fallback (sentence-transformers)
- Caching by source_url to avoid re-processing
- Retry with exponential backoff for transient errors
"""

import asyncio
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import AsyncOpenAI
from pydantic import BaseModel, Field, field_validator
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import settings


# ──────────────────────────────────────────────────────────────────────────────
# Pydantic Schema for Parsed Job Posting
# ──────────────────────────────────────────────────────────────────────────────

class ParsedJobPosting(BaseModel):
    """Structured representation of a parsed job posting."""

    model_config = {"protected_namespaces": ()}

    # Core identification
    source_url: str = Field(..., description="Original job posting URL")
    source: str = Field(..., description="Source identifier (e.g., github_simplify_summer2025)")

    # Extracted/normalized fields
    role: str = Field(
        ...,
        description="Concise normalized role category",
        examples=["ML/AI Engineer Intern", "Software Engineer Intern", "Data Science Intern", "Backend Engineer"],
    )
    skills: List[str] = Field(
        default_factory=list,
        description="Normalized technical skills/tools (deduplicated, lowercase)",
        examples=[["python", "pytorch", "kubernetes", "aws"], ["react", "typescript", "node.js"]],
    )
    stipend_min: Optional[int] = Field(
        default=None,
        description="Minimum monthly stipend/salary in USD cents",
        ge=0,
    )
    stipend_max: Optional[int] = Field(
        default=None,
        description="Maximum monthly stipend/salary in USD cents",
        ge=0,
    )
    location: str = Field(default="Remote", description="Clean location string")
    is_remote: bool = Field(default=False, description="Whether position is remote-friendly")
    experience_level: str = Field(
        default="unspecified",
        description="Experience level category",
        examples=["intern", "new_grad", "junior", "unspecified"],
    )

    # Metadata
    raw_text: str = Field(..., description="Original raw text used for extraction")
    parsed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    model_used: str = Field(default="", description="Model identifier used for extraction")

    @field_validator("skills", mode="before")
    @classmethod
    def normalize_skills(cls, v: List[str]) -> List[str]:
        """Normalize skills: lowercase, strip, deduplicate, filter stop words."""
        if not v:
            return []
        # Common stop words to filter out
        stop_words = {
            "and", "or", "the", "a", "an", "with", "for", "to", "in", "on", "at",
            "of", "by", "from", "as", "is", "be", "are", "was", "were", "been",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "must", "can", "need", "etc", "etc.",
            "including", "such", "like", "plus", "also", "using", "use", "used",
        }
        normalized = []
        seen = set()
        for skill in v:
            if not isinstance(skill, str):
                continue
            cleaned = skill.strip().lower()
            # Remove non-alphanumeric except + # . -
            cleaned = re.sub(r"[^a-z0-9\+\#\.\-]", "", cleaned)
            if cleaned and len(cleaned) > 1 and cleaned not in seen and cleaned not in stop_words:
                seen.add(cleaned)
                normalized.append(cleaned)
        return normalized

    @field_validator("experience_level")
    @classmethod
    def validate_experience_level(cls, v: str) -> str:
        """Ensure experience_level is one of expected values."""
        allowed = {"intern", "new_grad", "junior", "unspecified"}
        v_lower = v.lower().replace("-", "_").replace(" ", "_")
        if v_lower in allowed:
            return v_lower
        return "unspecified"

    @field_validator("stipend_min", "stipend_max", mode="before")
    @classmethod
    def parse_stipend(cls, v: Any) -> Optional[int]:
        """Parse stipend from various formats to monthly USD cents."""
        if v is None:
            return None
        if isinstance(v, int):
            # If value is already large (>10000), assume it's already in cents
            # Otherwise assume it's dollars and convert to cents
            if v > 10000:
                return v
            return v * 100
        if isinstance(v, float):
            # Assume dollars, convert to cents
            return int(v * 100)
        if isinstance(v, str):
            # Try to extract number from strings like "$8,000/month", "100k/year"
            v_clean = v.replace(",", "").replace("$", "").strip().lower()
            # Handle yearly salaries (convert to monthly)
            if "year" in v_clean or "annual" in v_clean:
                match = re.search(r"([\d\.]+)\s*[k]?", v_clean)
                if match:
                    val = float(match.group(1))
                    if "k" in v_clean:
                        val *= 1000
                    return int(val * 100 / 12)  # yearly to monthly cents
            # Handle monthly
            if "month" in v_clean or "mo" in v_clean:
                match = re.search(r"([\d\.]+)\s*[k]?", v_clean)
                if match:
                    val = float(match.group(1))
                    if "k" in v_clean:
                        val *= 1000
                    return int(val * 100)
            # Plain number - assume monthly USD dollars, convert to cents
            try:
                val = float(v_clean)
                if val > 10000:
                    return int(val)  # Already in cents
                return int(val * 100)
            except ValueError:
                pass
        return None


# ──────────────────────────────────────────────────────────────────────────────
# LLM Client for Structured Extraction
# ──────────────────────────────────────────────────────────────────────────────

class LLMExtractor:
    """OpenAI-compatible client for structured extraction with retry logic."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        max_retries: int = 3,
    ):
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        self.model = model
        self.max_retries = max_retries

    # JSON Schema for structured output
    EXTRACTION_SCHEMA = {
        "type": "object",
        "properties": {
            "role": {
                "type": "string",
                "description": "Concise normalized role category (e.g., 'ML/AI Engineer Intern', 'Software Engineer Intern', 'Data Science Intern', 'Backend Engineer')",
            },
            "skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Technical skills/tools mentioned (e.g., python, pytorch, kubernetes, aws, react, sql)",
            },
            "stipend_min": {
                "type": ["integer", "null"],
                "description": "Minimum monthly stipend/salary in USD cents (null if not mentioned)",
            },
            "stipend_max": {
                "type": ["integer", "null"],
                "description": "Maximum monthly stipend/salary in USD cents (null if not mentioned)",
            },
            "location": {
                "type": "string",
                "description": "Job location (city, state, country or 'Remote')",
            },
            "is_remote": {
                "type": "boolean",
                "description": "Whether the position is remote-friendly",
            },
            "experience_level": {
                "type": "string",
                "enum": ["intern", "new_grad", "junior", "unspecified"],
                "description": "Experience level required",
            },
        },
        "required": ["role", "skills", "location", "is_remote", "experience_level"],
        "additionalProperties": False,
    }

    SYSTEM_PROMPT = """You are an expert at extracting structured information from job postings.
Extract the following fields from the job description:
- role: Concise normalized role category (e.g., "ML/AI Engineer Intern", "Software Engineer Intern", "Data Science Intern", "Backend Engineer")
- skills: List of technical skills/tools mentioned (programming languages, frameworks, cloud platforms, ML tools, etc.)
- stipend_min: Minimum monthly compensation in USD cents (null if not mentioned)
- stipend_max: Maximum monthly compensation in USD cents (null if not mentioned)
- location: Job location (city, state, country or "Remote")
- is_remote: Whether the position allows remote work
- experience_level: One of "intern", "new_grad", "junior", "unspecified"

Be precise. Only include skills explicitly mentioned. For compensation, convert annual to monthly (divide by 12)."""

    @retry(
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((Exception,)),
        reraise=True,
    )
    async def extract(self, raw_text: str, source_url: str) -> ParsedJobPosting:
        """Extract structured fields from raw job text using LLM with structured output."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": f"Job posting:\n{raw_text[:8000]}"},  # Limit context
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=1024,
            )

            content = response.choices[0].message.content
            if not content:
                raise ValueError("Empty response from LLM")

            data = json.loads(content)

            # Validate and create ParsedJobPosting
            parsed = ParsedJobPosting(
                source_url=source_url,
                source="",  # Will be set by caller
                raw_text=raw_text,
                model_used=self.model,
                **data,
            )
            return parsed

        except json.JSONDecodeError as e:
            # Fallback: try to extract JSON from response
            raise ValueError(f"Failed to parse LLM JSON response: {e}")
        except Exception as e:
            # Re-raise for retry logic
            raise

    async def extract_with_fallback(self, raw_text: str, source_url: str, source: str) -> ParsedJobPosting:
        """Extract with regex fallback if LLM fails."""
        try:
            return await self.extract(raw_text, source_url)
        except Exception as e:
            print(f"  [warn] LLM extraction failed for {source_url}: {e}, using regex fallback")
            return self._regex_fallback(raw_text, source_url, source)

    def _regex_fallback(self, raw_text: str, source_url: str, source: str) -> ParsedJobPosting:
        """Regex-based extraction fallback when LLM is unavailable."""
        text_lower = raw_text.lower()

        # Role detection
        role_patterns = [
            (r"machine learning|ml engineer|ai engineer", "ML/AI Engineer Intern"),
            (r"data science|data scientist", "Data Science Intern"),
            (r"backend|server-side|api engineer", "Backend Engineer Intern"),
            (r"frontend|front-end|ui engineer", "Frontend Engineer Intern"),
            (r"fullstack|full-stack|full stack", "Full Stack Engineer Intern"),
            (r"devops|site reliability|sre|platform engineer", "DevOps/Platform Engineer Intern"),
            (r"mobile|ios|android", "Mobile Engineer Intern"),
            (r"software engineer|software developer", "Software Engineer Intern"),
            (r"research|scientist", "Research Intern"),
            (r"security|infosec", "Security Engineer Intern"),
        ]
        role = "Software Engineer Intern"
        for pattern, r in role_patterns:
            if re.search(pattern, text_lower):
                role = r
                break

        # Skills extraction (common tech keywords)
        skill_keywords = [
            "python", "java", "javascript", "typescript", "go", "golang", "rust", "c++", "c#",
            "react", "vue", "angular", "next.js", "node.js", "express", "django", "flask", "fastapi",
            "pytorch", "tensorflow", "jax", "keras", "scikit-learn", "pandas", "numpy",
            "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
            "aws", "gcp", "azure", "kubernetes", "k8s", "docker", "terraform",
            "git", "linux", "bash", "spark", "kafka", "airflow", "dbt",
            "cuda", "openmp", "mpi", "huggingface", "transformers", "langchain",
        ]
        skills = [s for s in skill_keywords if re.search(rf"\b{re.escape(s)}\b", text_lower)]

        # Experience level
        exp_level = "unspecified"
        if any(kw in text_lower for kw in ["intern", "internship", "co-op", "coop"]):
            exp_level = "intern"
        elif any(kw in text_lower for kw in ["new grad", "new-grad", "university grad", "recent grad"]):
            exp_level = "new_grad"
        elif "junior" in text_lower:
            exp_level = "junior"

        # Remote detection
        is_remote = any(kw in text_lower for kw in ["remote", "work from home", "wfh", "distributed", "anywhere"])

        # Location extraction (basic)
        location = "Remote"
        loc_patterns = [
            r"\b(san francisco|sf bay area|bay area)\b",
            r"\b(new york|nyc|manhattan)\b",
            r"\b(seattle|redmond|bellevue)\b",
            r"\b(austin|texas)\b",
            r"\b(boston|cambridge)\b",
            r"\b(chicago|illinois)\b",
            r"\b(los angeles|california)\b",
            r"\b(toronto|vancouver|montreal)\b",
            r"\b(london|united kingdom)\b",
            r"\b(singapore)\b",
            r"\b(berlin|germany)\b",
            r"\b(amsterdam|netherlands)\b",
        ]
        for pattern in loc_patterns:
            match = re.search(pattern, text_lower)
            if match:
                location = match.group(1).title()
                break

        # Stipend extraction (basic)
        stipend_min = stipend_max = None
        # Look for patterns like "$8,000/month", "$100k/year", "8000/month"
        stipend_matches = re.findall(r"\$?([\d,]+(?:\.\d+)?)\s*[k]?\s*(?:/|per)\s*(?:month|mo|year|yr|annual)", text_lower)
        if stipend_matches:
            vals = []
            for m in stipend_matches:
                val = float(m.replace(",", ""))
                if "k" in m.lower():
                    val *= 1000
                # Check if yearly
                context = text_lower[max(0, text_lower.find(m)-20):text_lower.find(m)+20]
                if "year" in context or "annual" in context:
                    val = val / 12
                vals.append(int(val * 100))  # to cents
            if vals:
                stipend_min = min(vals)
                stipend_max = max(vals)

        return ParsedJobPosting(
            source_url=source_url,
            source=source,
            role=role,
            skills=skills,
            stipend_min=stipend_min,
            stipend_max=stipend_max,
            location=location,
            is_remote=is_remote,
            experience_level=exp_level,
            raw_text=raw_text,
            model_used="regex_fallback",
        )


# ──────────────────────────────────────────────────────────────────────────────
# Embedding Generator
# ──────────────────────────────────────────────────────────────────────────────

class EmbeddingGenerator:
    """Generate embeddings using local sentence-transformers or NVIDIA NIM."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        embedding_dim: int = 384,
        use_local: bool = True,
        nim_client: Optional[AsyncOpenAI] = None,
        nim_model: str = "",
    ):
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.use_local = use_local
        self.nim_client = nim_client
        self.nim_model = nim_model
        self._local_model = None

    def _load_local_model(self):
        """Lazy load sentence-transformers model."""
        if self._local_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._local_model = SentenceTransformer(self.model_name)
                print(f"  [info] Loaded local embedding model: {self.model_name} ({self._local_model.get_sentence_embedding_dimension()}d)")
            except ImportError:
                raise RuntimeError(
                    "sentence-transformers not installed. Install with: pip install sentence-transformers"
                )

    async def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        if self.use_local:
            return await self._embed_local(text)
        elif self.nim_client:
            return await self._embed_nim(text)
        else:
            raise ValueError("No embedding backend configured")

    async def _embed_local(self, text: str) -> List[float]:
        """Generate embedding using local sentence-transformers."""
        self._load_local_model()
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None, self._local_model.encode, text
        )
        # Handle both numpy arrays and lists
        if hasattr(embedding, "tolist"):
            return embedding.tolist()
        return list(embedding)

    async def _embed_nim(self, text: str) -> List[float]:
        """Generate embedding using NVIDIA NIM."""
        response = await self.nim_client.embeddings.create(
            model=self.nim_model,
            input=text,
        )
        return response.data[0].embedding

    async def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate embeddings for multiple texts in batches."""
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            if self.use_local:
                self._load_local_model()
                loop = asyncio.get_event_loop()
                embeddings = await loop.run_in_executor(
                    None, self._local_model.encode, batch
                )
                # Handle both numpy arrays and lists
                for e in embeddings:
                    if hasattr(e, "tolist"):
                        all_embeddings.append(e.tolist())
                    else:
                        all_embeddings.append(list(e))
            elif self.nim_client:
                # NIM batch embedding
                response = await self.nim_client.embeddings.create(
                    model=self.nim_model,
                    input=batch,
                )
                all_embeddings.extend([d.embedding for d in response.data])
            else:
                raise ValueError("No embedding backend configured")
        return all_embeddings


# ──────────────────────────────────────────────────────────────────────────────
# Cache Management
# ──────────────────────────────────────────────────────────────────────────────

class IngestCache:
    """File-based cache for parsed jobs keyed by source_url."""

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[str, ParsedJobPosting] = {}
        self._load()

    def _load(self):
        """Load cache from JSONL file."""
        if self.cache_path.exists():
            with open(self.cache_path, "r") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        parsed = ParsedJobPosting(**data)
                        self._cache[parsed.source_url] = parsed
                    except Exception as e:
                        print(f"  [warn] Failed to load cache line: {e}")

    def get(self, source_url: str) -> Optional[ParsedJobPosting]:
        """Get cached parsed job by source_url."""
        return self._cache.get(source_url)

    def set(self, parsed: ParsedJobPosting):
        """Cache a parsed job."""
        self._cache[parsed.source_url] = parsed
        self._persist(parsed)

    def _persist(self, parsed: ParsedJobPosting):
        """Append single record to cache file."""
        with open(self.cache_path, "a") as f:
            f.write(parsed.model_dump_json() + "\n")

    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, source_url: str) -> bool:
        return source_url in self._cache


# ──────────────────────────────────────────────────────────────────────────────
# Main Ingestion Pipeline
# ──────────────────────────────────────────────────────────────────────────────

class IngestionPipeline:
    """Orchestrate parsing, embedding, and caching of job postings."""

    def __init__(
        self,
        raw_data_path: Path,
        cache_path: Path,
        llm_extractor: LLMExtractor,
        embedding_generator: EmbeddingGenerator,
        concurrency: int = 5,
    ):
        self.raw_data_path = raw_data_path
        self.cache = IngestCache(cache_path)
        self.llm = llm_extractor
        self.embedder = embedding_generator
        self.semaphore = asyncio.Semaphore(concurrency)

    async def process_job(self, raw_job: Dict) -> Tuple[ParsedJobPosting, List[float]]:
        """Process a single raw job: parse (with cache) and embed."""
        source_url = raw_job.get("source_url", "")
        if not source_url:
            raise ValueError("Missing source_url in raw job")

        # Check cache first
        cached = self.cache.get(source_url)
        if cached:
            # Still need to generate embedding if not present
            embedding = await self.embedder.embed_text(self._build_embedding_text(cached))
            return cached, embedding

        # Parse with LLM (or fallback)
        async with self.semaphore:
            parsed = await self.llm.extract_with_fallback(
                raw_job.get("raw_text", ""),
                source_url,
                raw_job.get("source", "unknown"),
            )
            parsed.source = raw_job.get("source", "unknown")

            # Generate embedding
            embedding = await self.embedder.embed_text(self._build_embedding_text(parsed))

            # Cache result
            self.cache.set(parsed)

            return parsed, embedding

    def _build_embedding_text(self, parsed: ParsedJobPosting) -> str:
        """Build text representation for embedding."""
        parts = [
            f"Role: {parsed.role}",
            f"Company: {parsed.source}",  # source contains company info in some cases
            f"Location: {parsed.location}",
            f"Remote: {'Yes' if parsed.is_remote else 'No'}",
            f"Experience: {parsed.experience_level}",
            f"Skills: {', '.join(parsed.skills)}",
        ]
        if parsed.stipend_min or parsed.stipend_max:
            stipend_info = []
            if parsed.stipend_min:
                stipend_info.append(f"${parsed.stipend_min/100:,.0f}/mo")
            if parsed.stipend_max:
                stipend_info.append(f"${parsed.stipend_max/100:,.0f}/mo")
            parts.append(f"Stipend: {' - '.join(stipend_info)}")
        return "\n".join(parts)

    async def run(self, limit: Optional[int] = None) -> List[Tuple[ParsedJobPosting, List[float]]]:
        """Run ingestion pipeline on raw jobs."""
        # Load raw jobs
        raw_jobs = []
        with open(self.raw_data_path, "r") as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                raw_jobs.append(json.loads(line))

        print(f"📥 Loaded {len(raw_jobs)} raw jobs from {self.raw_data_path}")
        print(f"💾 Cache has {len(self.cache)} previously parsed jobs")

        # Filter out already cached (but we still need embeddings for them)
        to_parse = []
        cached_jobs = []
        for job in raw_jobs:
            if job.get("source_url") in self.cache:
                cached_jobs.append(job)
            else:
                to_parse.append(job)

        print(f"  → {len(to_parse)} jobs need parsing")
        print(f"  → {len(cached_jobs)} jobs cached (need embeddings only)")

        # Process all jobs (parse + embed)
        results = []
        semaphore = asyncio.Semaphore(10)  # Higher concurrency for embeddings

        async def process_with_semaphore(job):
            async with semaphore:
                return await self.process_job(job)

        # Process in batches for progress reporting
        batch_size = 50
        all_jobs = to_parse + cached_jobs
        for i in range(0, len(all_jobs), batch_size):
            batch = all_jobs[i:i + batch_size]
            batch_results = await asyncio.gather(
                *[process_with_semaphore(job) for job in batch],
                return_exceptions=True,
            )
            for j, result in enumerate(batch_results):
                if isinstance(result, Exception):
                    print(f"  [error] Failed to process {batch[j].get('source_url', 'unknown')}: {result}")
                else:
                    results.append(result)

            print(f"  Processed {min(i + batch_size, len(all_jobs))}/{len(all_jobs)} jobs")

        print(f"\n✅ Completed: {len(results)} jobs processed successfully")
        return results


# ──────────────────────────────────────────────────────────────────────────────
# Convenience Functions
# ──────────────────────────────────────────────────────────────────────────────

async def create_pipeline(
    raw_data_path: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    use_local_embeddings: bool = True,
    concurrency: int = 5,
) -> IngestionPipeline:
    """Create configured ingestion pipeline."""
    base_dir = Path(__file__).parent.parent
    raw_data_path = raw_data_path or base_dir / "data" / "raw_jobs.jsonl"
    cache_path = cache_path or base_dir / "data" / "parsed_jobs.jsonl"

    # LLM Extractor (NVIDIA NIM)
    llm = LLMExtractor(
        api_key=settings.effective_api_key.get_secret_value(),
        base_url=settings.effective_base_url,
        model=settings.llm_model,
    )

    # Embedding Generator
    if use_local_embeddings:
        embedder = EmbeddingGenerator(
            model_name="all-MiniLM-L6-v2",
            embedding_dim=384,
            use_local=True,
        )
    else:
        embedder = EmbeddingGenerator(
            use_local=False,
            nim_client=AsyncOpenAI(
                api_key=settings.effective_api_key.get_secret_value(),
                base_url=settings.effective_base_url,
            ),
            nim_model=settings.embedding_model,
        )

    return IngestionPipeline(
        raw_data_path=raw_data_path,
        cache_path=cache_path,
        llm_extractor=llm,
        embedding_generator=embedder,
        concurrency=concurrency,
    )
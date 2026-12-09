#!/usr/bin/env python3
"""
Fetch tech/AI internship and early-career job postings from public sources:
- GitHub repositories (SimplifyJobs, awesome-internships, etc.)
- Greenhouse public API (boards-api.greenhouse.io)
- Lever public API (api.lever.co)

Outputs normalized records to data/raw_jobs.jsonl
"""

import asyncio
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urljoin

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

# Add app to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import settings

# ──────────────────────────────────────────────────────────────────────────────
# Configuration: Source URLs and Company Lists
# ──────────────────────────────────────────────────────────────────────────────

# GitHub raw file URLs for internship/new-grad job lists
GITHUB_SOURCES = [
    # SimplifyJobs - Summer 2025 Internships
    {
        "url": "https://raw.githubusercontent.com/SimplifyJobs/Summer2025-Internships/dev/.github/scripts/listings.json",
        "source": "github_simplify_summer2025",
        "parser": "simplify_json",
    },
    # SimplifyJobs - New Grad 2025
    {
        "url": "https://raw.githubusercontent.com/SimplifyJobs/New-Grad-Positions/dev/.github/scripts/listings.json",
        "source": "github_simplify_newgrad2025",
        "parser": "simplify_json",
    },
    # SimplifyJobs - Summer 2024 Internships (archived but still useful)
    {
        "url": "https://raw.githubusercontent.com/SimplifyJobs/Summer2024-Internships/dev/.github/scripts/listings.json",
        "source": "github_simplify_summer2024",
        "parser": "simplify_json",
    },
    # PittCSC Summer 2024 Internships
    {
        "url": "https://raw.githubusercontent.com/pittcsc/Summer2024-Internships/main/Internships.json",
        "source": "github_pittcsc_summer2024",
        "parser": "pittcsc_json",
    },
    # Awesome Internships (community curated)
    {
        "url": "https://raw.githubusercontent.com/rdn10/awesome-internships/main/data/internships.json",
        "source": "github_awesome_internships",
        "parser": "awesome_internships_json",
    },
    # Vansh's Summer 2024 Internships
    {
        "url": "https://raw.githubusercontent.com/vanshb03/Summer2024-Internships/main/.github/scripts/listings.json",
        "source": "github_vansh_summer2024",
        "parser": "simplify_json",
    },
    # New Grad Jobs 2024
    {
        "url": "https://raw.githubusercontent.com/SimplifyJobs/New-Grad-Positions/dev/.github/scripts/listings.json",
        "source": "github_simplify_newgrad2024",
        "parser": "simplify_json",
    },
]

# Greenhouse company boards (public API: https://boards-api.greenhouse.io/v1/boards/{company}/jobs?content=true)
GREENHOUSE_COMPANIES = [
    # AI / ML / Research
    "openai", "anthropic", "deepmind", "cohere", "huggingface", "stabilityai",
    "runwayml", "midjourney", "perplexityai", "characterai", "adeptai", "inflectionai",
    # Cloud / Infrastructure
    "databricks", "snowflake", "mongodb", "redis", "elastic", "confluent",
    "hashicorp", "vercel", "netlify", "cloudflare", "fastly", "planetscale",
    # Data / Analytics
    "dbt-labs", "fivetran", "airbyte", "hex", "modeanalytics", "metabase",
    # DevTools / Platform
    "github", "gitlab", "atlassian", "linear", "vercel", "railway", "render",
    "supabase", "planetscale", "neon", "turso", "temporalio", "dagster",
    # FinTech / Payments
    "stripe", "plaid", "brex", "ramp", "mercury", "wise", "coinbase", "robinhood",
    # Security
    "snyk", "wiz", "crowdstrike", "sentinelone", "cloudflare", "okta", "auth0",
    # General Tech (large employers with internship programs)
    "airbnb", "uber", "lyft", "doordash", "instacart", "reddit", "discord",
    "notion", "figma", "canva", "miro", "webflow", "zapier", "ripe",
]

# Lever company boards (public API: https://api.lever.co/v0/postings/{company})
LEVER_COMPANIES = [
    # AI / ML
    "anthropic", "cohere", "huggingface", "runwayml", "perplexity", "character",
    # Cloud / DevTools
    "vercel", "netlify", "railway", "render", "supabase", "planetscale", "neon",
    "temporal", "dagster", "linear", "github", "gitlab",
    # FinTech
    "stripe", "plaid", "brex", "ramp", "mercury", "coinbase",
    # Security
    "snyk", "wiz", "sentinelone", "auth0",
    # General Tech
    "airbnb", "uber", "lyft", "doordash", "instacart", "reddit", "discord",
    "notion", "figma", "canva", "miro", "webflow", "zapier",
    "scaleai", "databricks", "snowflake", "mongodb", "redis",
]

# Keywords to identify internship/early-career positions
INTERNSHIP_KEYWORDS = [
    "intern", "internship", "co-op", "coop", "new grad", "new-grad", "newgrad",
    "entry level", "entry-level", "junior", "university grad", "university-grad",
    "graduate", "fellowship", "apprentice", "apprenticeship", "student",
    "summer 2025", "summer 2024", "fall 2024", "fall 2025", "spring 2025",
    "winter 2024", "winter 2025", "2025 intern", "2024 intern",
]

TECH_KEYWORDS = [
    "software", "engineer", "developer", "data", "machine learning", "ml", "ai",
    "artificial intelligence", "backend", "frontend", "fullstack", "full-stack",
    "devops", "sre", "site reliability", "platform", "infrastructure", "cloud",
    "mobile", "ios", "android", "react", "python", "go", "golang", "rust",
    "typescript", "javascript", "java", "cpp", "c++", "kubernetes", "k8s",
    "distributed systems", "compilers", "security", "crypto", "blockchain",
    "analytics", "etl", "pipeline", "warehouse", "bi", "business intelligence",
]

# ──────────────────────────────────────────────────────────────────────────────
# HTTP Client with Retry Logic
# ──────────────────────────────────────────────────────────────────────────────

class FetchClient:
    """Async HTTP client with retry, timeout, and rate limiting."""

    def __init__(self, max_concurrent: int = 10, timeout: float = 30.0):
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
            follow_redirects=True,
            headers={"User-Agent": "internship-matcher/0.1 (educational)"},
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.aclose()

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
    )
    async def get_json(self, url: str) -> Optional[Union[Dict, List]]:
        """GET request returning JSON, with retry on failure."""
        async with self.semaphore:
            try:
                resp = await self.client.get(url)
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    return None
                raise
            except (httpx.RequestError, json.JSONDecodeError):
                raise

    @retry(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
    )
    async def get_text(self, url: str) -> Optional[str]:
        """GET request returning text, with retry on failure."""
        async with self.semaphore:
            try:
                resp = await self.client.get(url)
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                return resp.text
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    return None
                raise
            except httpx.RequestError:
                raise


# ──────────────────────────────────────────────────────────────────────────────
# Parsers for Each Source Format
# ──────────────────────────────────────────────────────────────────────────────

def parse_simplify_json(data: List, source: str) -> List[Dict]:
    """Parse SimplifyJobs listings.json format."""
    jobs = []
    for item in data:
        try:
            # SimplifyJobs format has: title, company_name, locations, url, date_posted, etc.
            title = item.get("title") or item.get("role") or ""
            company = item.get("company_name") or item.get("company") or ""
            locations = item.get("locations") or item.get("location") or []
            if isinstance(locations, str):
                locations = [locations]
            url = item.get("url") or item.get("application_url") or ""
            description = item.get("description") or item.get("raw_text") or ""

            # Build raw_text from available fields
            raw_parts = [title, company]
            if description:
                raw_parts.append(description)
            if locations:
                raw_parts.append(", ".join(locations))
            raw_text = "\n".join(filter(None, raw_parts))

            jobs.append({
                "title": title.strip(),
                "company": company.strip(),
                "location": ", ".join(locations) if locations else "Remote",
                "source_url": url.strip(),
                "raw_text": raw_text.strip(),
                "source": source,
                "posted_at": item.get("date_posted") or item.get("created_at"),
            })
        except Exception as e:
            print(f"  [warn] Failed to parse Simplify item: {e}", file=sys.stderr)
    return jobs


def parse_pittcsc_json(data: List, source: str) -> List[Dict]:
    """Parse PittCSC Internships.json format."""
    jobs = []
    for item in data:
        try:
            # PittCSC format: name, company, location, url, sponsorship, active, etc.
            title = item.get("name") or item.get("title") or ""
            company = item.get("company") or ""
            location = item.get("location") or "Remote"
            url = item.get("url") or item.get("link") or ""
            description = item.get("description") or ""

            raw_parts = [title, company, location]
            if description:
                raw_parts.append(description)
            raw_text = "\n".join(filter(None, raw_parts))

            jobs.append({
                "title": title.strip(),
                "company": company.strip(),
                "location": location.strip(),
                "source_url": url.strip(),
                "raw_text": raw_text.strip(),
                "source": source,
                "posted_at": item.get("date_posted") or item.get("posted_date"),
            })
        except Exception as e:
            print(f"  [warn] Failed to parse PittCSC item: {e}", file=sys.stderr)
    return jobs


def parse_awesome_internships_json(data: List, source: str) -> List[Dict]:
    """Parse awesome-internships data/internships.json format."""
    jobs = []
    for item in data:
        try:
            # Format varies, try common fields
            title = item.get("title") or item.get("role") or item.get("name") or ""
            company = item.get("company") or item.get("company_name") or ""
            location = item.get("location") or item.get("locations") or "Remote"
            if isinstance(location, list):
                location = ", ".join(location)
            url = item.get("url") or item.get("link") or item.get("apply_url") or ""
            description = item.get("description") or item.get("notes") or ""

            raw_parts = [title, company, location]
            if description:
                raw_parts.append(description)
            raw_text = "\n".join(filter(None, raw_parts))

            jobs.append({
                "title": title.strip(),
                "company": company.strip(),
                "location": location.strip(),
                "source_url": url.strip(),
                "raw_text": raw_text.strip(),
                "source": source,
                "posted_at": item.get("date_posted") or item.get("posted_date"),
            })
        except Exception as e:
            print(f"  [warn] Failed to parse awesome-internships item: {e}", file=sys.stderr)
    return jobs


def parse_greenhouse_json(data: Dict, source: str) -> List[Dict]:
    """Parse Greenhouse API response format."""
    jobs = []
    for item in data.get("jobs", []):
        try:
            title = item.get("title") or ""
            company = data.get("name") or source.replace("greenhouse_", "")
            locations = []
            for loc in item.get("location", {}).get("name", "").split(","):
                locations.append(loc.strip())
            location = ", ".join(locations) if locations else "Remote"
            url = item.get("absolute_url") or ""
            description = item.get("content") or item.get("description") or ""

            raw_parts = [title, company, location]
            if description:
                raw_parts.append(description)
            raw_text = "\n".join(filter(None, raw_parts))

            jobs.append({
                "title": title.strip(),
                "company": company.strip(),
                "location": location.strip(),
                "source_url": url.strip(),
                "raw_text": raw_text.strip(),
                "source": source,
                "posted_at": item.get("updated_at") or item.get("created_at"),
            })
        except Exception as e:
            print(f"  [warn] Failed to parse Greenhouse item: {e}", file=sys.stderr)
    return jobs


def parse_lever_json(data: List, source: str) -> List[Dict]:
    """Parse Lever API response format."""
    jobs = []
    for item in data:
        try:
            title = item.get("text") or item.get("title") or ""
            company = source.replace("lever_", "")
            location = item.get("categories", {}).get("location", "Remote")
            url = item.get("hostedUrl") or item.get("applyUrl") or ""
            description = item.get("descriptionPlain") or item.get("description") or ""

            raw_parts = [title, company, location]
            if description:
                raw_parts.append(description)
            raw_text = "\n".join(filter(None, raw_parts))

            jobs.append({
                "title": title.strip(),
                "company": company.strip(),
                "location": location.strip(),
                "source_url": url.strip(),
                "raw_text": raw_text.strip(),
                "source": source,
                "posted_at": item.get("createdAt") or item.get("updatedAt"),
            })
        except Exception as e:
            print(f"  [warn] Failed to parse Lever item: {e}", file=sys.stderr)
    return jobs


# Parser registry
PARSERS = {
    "simplify_json": parse_simplify_json,
    "pittcsc_json": parse_pittcsc_json,
    "awesome_internships_json": parse_awesome_internships_json,
    "greenhouse_json": parse_greenhouse_json,
    "lever_json": parse_lever_json,
}


# ──────────────────────────────────────────────────────────────────────────────
# Filtering & Normalization
# ──────────────────────────────────────────────────────────────────────────────

def is_internship_or_entry(text: str) -> bool:
    """Check if job text indicates internship or early-career position."""
    text_lower = text.lower()
    return any(kw in text_lower for kw in INTERNSHIP_KEYWORDS)


def is_tech_role(text: str) -> bool:
    """Check if job text indicates a technical role."""
    text_lower = text.lower()
    # Must have at least one tech keyword
    has_tech = any(kw in text_lower for kw in TECH_KEYWORDS)
    # But exclude non-tech roles that happen to contain tech words
    non_tech_patterns = [
        "marketing", "sales", "hr ", "human resources", "recruiting",
        "finance", "accounting", "legal", "compliance", "operations",
        "customer success", "customer support", "account manager",
        "product manager", "project manager", "program manager",
        "business development", "business analyst", "data entry",
        "administrative", "executive assistant", "office manager",
    ]
    is_non_tech = any(pattern in text_lower for pattern in non_tech_patterns)
    return has_tech and not is_non_tech


def normalize_location(loc: str) -> str:
    """Normalize location string."""
    if not loc:
        return "Remote"
    loc = loc.strip()
    # Common normalizations
    loc = re.sub(r"\s+", " ", loc)
    loc = loc.replace("United States of America", "USA")
    loc = loc.replace("United States", "USA")
    return loc


def normalize_job(job: Dict) -> Optional[Dict]:
    """Normalize and validate a job record."""
    title = job.get("title", "").strip()
    company = job.get("company", "").strip()
    location = normalize_location(job.get("location", ""))
    source_url = job.get("source_url", "").strip()
    raw_text = job.get("raw_text", "").strip()
    source = job.get("source", "").strip()

    # Skip if missing required fields
    if not title or not company or not source_url:
        return None

    # Skip if not tech-related
    search_text = f"{title} {company} {raw_text}".lower()
    if not is_tech_role(search_text):
        return None

    # Filter for internship/entry-level
    if not is_internship_or_entry(search_text):
        # Allow some flexibility for new grad roles at big tech
        if not any(kw in search_text for kw in ["new grad", "new-grad", "university grad", "entry"]):
            return None

    return {
        "title": title,
        "company": company,
        "location": location,
        "source_url": source_url,
        "raw_text": raw_text,
        "source": source,
        "posted_at": job.get("posted_at"),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def deduplicate_jobs(jobs: List[Dict]) -> List[Dict]:
    """Deduplicate jobs by source_url, then by normalized title+company+location."""
    seen_urls = set()
    seen_composite = set()
    unique = []

    for job in jobs:
        url = job["source_url"]
        if url in seen_urls:
            continue

        # Composite key: normalized title + company + location
        title_norm = re.sub(r"[^a-z0-9]", "", job["title"].lower())
        company_norm = re.sub(r"[^a-z0-9]", "", job["company"].lower())
        location_norm = re.sub(r"[^a-z0-9]", "", job["location"].lower())
        composite = f"{title_norm}|{company_norm}|{location_norm}"

        if composite in seen_composite:
            continue

        seen_urls.add(url)
        seen_composite.add(composite)
        unique.append(job)

    return unique


# ──────────────────────────────────────────────────────────────────────────────
# Fetch Functions
# ──────────────────────────────────────────────────────────────────────────────

async def fetch_github_sources(client: FetchClient) -> list[dict]:
    """Fetch from all GitHub sources."""
    all_jobs = []

    for src in GITHUB_SOURCES:
        print(f"  Fetching {src['source']}...")
        try:
            data = await client.get_json(src["url"])
            if data is None:
                print(f"    → 404 or empty, skipping")
                continue

            parser = PARSERS.get(src["parser"])
            if not parser:
                print(f"    → No parser for {src['parser']}, skipping")
                continue

            jobs = parser(data, src["source"])
            print(f"    → Parsed {len(jobs)} raw jobs")
            all_jobs.extend(jobs)

        except Exception as e:
            print(f"    → Error: {e}")

    return all_jobs


async def fetch_greenhouse_sources(client: FetchClient) -> list[dict]:
    """Fetch from Greenhouse company boards."""
    all_jobs = []

    for company in GREENHOUSE_COMPANIES:
        url = f"https://boards-api.greenhouse.io/v1/boards/{company}/jobs?content=true"
        source = f"greenhouse_{company}"
        print(f"  Fetching {source}...")

        try:
            data = await client.get_json(url)
            if data is None:
                print(f"    → 404, skipping")
                continue

            jobs = parse_greenhouse_json(data, source)
            print(f"    → Parsed {len(jobs)} raw jobs")
            all_jobs.extend(jobs)

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                print(f"    → 404, skipping")
            else:
                print(f"    → HTTP Error: {e}")
        except Exception as e:
            print(f"    → Error: {e}")

    return all_jobs


async def fetch_lever_sources(client: FetchClient) -> list[dict]:
    """Fetch from Lever company boards."""
    all_jobs = []

    for company in LEVER_COMPANIES:
        url = f"https://api.lever.co/v0/postings/{company}"
        source = f"lever_{company}"
        print(f"  Fetching {source}...")

        try:
            data = await client.get_json(url)
            if data is None:
                print(f"    → 404, skipping")
                continue

            jobs = parse_lever_json(data, source)
            print(f"    → Parsed {len(jobs)} raw jobs")
            all_jobs.extend(jobs)

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                print(f"    → 404, skipping")
            else:
                print(f"    → HTTP Error: {e}")
        except Exception as e:
            print(f"    → Error: {e}")

    return all_jobs


# ──────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────────────────────────────────────

async def main():
    """Main fetch pipeline."""
    print("=" * 60)
    print("Internship Matcher - Job Fetcher")
    print("=" * 60)

    output_dir = Path(__file__).parent.parent / "data"
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / "raw_jobs.jsonl"

    async with FetchClient(max_concurrent=10, timeout=30.0) as client:
        # Fetch from all sources
        print("\n📥 Fetching from GitHub sources...")
        github_jobs = await fetch_github_sources(client)

        print("\n📥 Fetching from Greenhouse sources...")
        greenhouse_jobs = await fetch_greenhouse_sources(client)

        print("\n📥 Fetching from Lever sources...")
        lever_jobs = await fetch_lever_sources(client)

        # Combine all raw jobs
        all_raw = github_jobs + greenhouse_jobs + lever_jobs
        print(f"\n📊 Total raw jobs fetched: {len(all_raw)}")

        # Normalize and filter
        print("\n🔧 Normalizing and filtering...")
        normalized = []
        for job in all_raw:
            norm = normalize_job(job)
            if norm:
                normalized.append(norm)

        print(f"  After tech/internship filter: {len(normalized)}")

        # Deduplicate
        print("\n🔍 Deduplicating...")
        unique_jobs = deduplicate_jobs(normalized)
        print(f"  After deduplication: {len(unique_jobs)}")

        # Write to JSONL
        print(f"\n💾 Writing to {output_file}...")
        with open(output_file, "w") as f:
            for job in unique_jobs:
                f.write(json.dumps(job, ensure_ascii=False) + "\n")

        # Summary by source
        print("\n📈 Summary by source:")
        source_counts = {}
        for job in unique_jobs:
            source_counts[job["source"]] = source_counts.get(job["source"], 0) + 1

        for source, count in sorted(source_counts.items(), key=lambda x: -x[1]):
            print(f"  {source}: {count}")

        print(f"\n✅ Total unique jobs saved: {len(unique_jobs)}")
        print(f"📁 Output: {output_file}")

        if len(unique_jobs) < 500:
            print(f"\n⚠️  Warning: Only {len(unique_jobs)} jobs collected (target: 500+)")
            print("   Consider adding more sources or adjusting filters.")
            return 1

        return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
"""
Resume Parser Module

Supports parsing PDF, DOCX, and TXT resumes with structured candidate profile extraction.
Uses pypdf for PDF parsing with pdfplumber as fallback, python-docx for DOCX.
"""

import io
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from app.schemas import ParsedCandidateProfile


# ──────────────────────────────────────────────────────────────────────────────
# Text Extraction
# ──────────────────────────────────────────────────────────────────────────────

async def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from PDF bytes.
    Tries pypdf first, falls back to pdfplumber if available.
    """
    text = ""

    # Try pypdf first (lightweight)
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except ImportError:
        pass
    except Exception as e:
        # Log but continue to fallback
        pass

    # Fallback to pdfplumber if pypdf didn't extract much
    if len(text.strip()) < 100:
        try:
            import pdfplumber
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except ImportError:
            pass
        except Exception:
            pass

    if not text.strip():
        raise ValueError("Could not extract text from PDF. The file may be scanned, empty, or corrupted.")

    return text


async def extract_text_from_txt(file_bytes: bytes) -> str:
    """Extract text from plain text file."""
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        # Try other encodings
        for encoding in ["latin-1", "cp1252", "iso-8859-1"]:
            try:
                return file_bytes.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("Could not decode text file. Unsupported encoding.")


async def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from DOCX file."""
    try:
        import docx
        doc = docx.Document(io.BytesIO(file_bytes))
        text = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text.append(paragraph.text)
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text.append(cell.text)
        return "\n".join(text)
    except ImportError:
        raise ValueError("python-docx is required for DOCX parsing. Install with: pip install python-docx")
    except Exception as e:
        raise ValueError(f"Could not extract text from DOCX: {e}")


async def extract_resume_text(file_bytes: bytes, filename: str) -> str:
    """
    Extract text from resume file based on extension.
    """
    ext = filename.lower().split(".")[-1]

    if ext == "pdf":
        return await extract_text_from_pdf(file_bytes)
    elif ext in ("txt", "md", "text"):
        return await extract_text_from_txt(file_bytes)
    elif ext == "docx":
        return await extract_text_from_docx(file_bytes)
    else:
        raise ValueError(f"Unsupported file format: .{ext}. Supported formats: .pdf, .docx, .txt")


# ──────────────────────────────────────────────────────────────────────────────
# Structured Profile Extraction
# ──────────────────────────────────────────────────────────────────────────────

SKILL_KEYWORDS = {
    # Languages
    "python", "java", "javascript", "typescript", "go", "golang", "rust",
    "c++", "c#", "ruby", "php", "swift", "kotlin", "scala", "r", "matlab",
    # Web/Frontend
    "react", "vue", "angular", "svelte", "next.js", "nextjs", "node.js", "nodejs",
    "express", "django", "flask", "fastapi", "spring", "rails", "laravel",
    "html", "css", "scss", "tailwind", "webpack", "vite", "graphql", "rest",
    # ML/AI
    "pytorch", "tensorflow", "jax", "keras", "scikit-learn", "sklearn",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
    "huggingface", "transformers", "langchain", "llama", "openai",
    "cuda", "openmp", "mpi", "distributed training", "reinforcement learning",
    # Data
    "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
    "cassandra", "dynamodb", "snowflake", "bigquery", "redshift",
    "spark", "kafka", "airflow", "dbt", "fivetran", "airbyte",
    # Cloud/DevOps
    "aws", "gcp", "azure", "kubernetes", "k8s", "docker", "terraform",
    "ansible", "helm", "prometheus", "grafana", "datadog", "ci/cd",
    "jenkins", "github actions", "gitlab ci", "argocd",
    # Tools
    "git", "linux", "bash", "vim", "vscode",
    # Mobile
    "ios", "android", "swiftui", "jetpack compose", "flutter", "react native",
    # Other
    "llvm", "mlir", "compiler", "ros2", "moveit", "gazebo", "slam",
    "rust", "actix", "websocket", "grpc", "microservices",
}

ROLE_KEYWORDS = {
    "ml engineer", "machine learning engineer", "ai engineer", "research scientist",
    "data scientist", "data engineer", "backend engineer", "backend developer",
    "frontend engineer", "frontend developer", "full stack engineer", "full stack developer",
    "devops engineer", "sre", "site reliability engineer", "platform engineer",
    "software engineer", "software developer", "mobile engineer", "ios engineer", "android engineer",
    "quant researcher", "quantitative researcher", "quant developer",
    "robotics engineer", "robotics software engineer", "autonomous systems engineer",
    "compiler engineer", "ml compiler engineer", "compiler engineer",
    "security engineer", "application security engineer", "security researcher",
    "product engineer", "founding engineer", "staff engineer", "principal engineer",
    "intern", "internship", "co-op", "new grad", "new graduate", "entry level",
}

LOCATION_KEYWORDS = {
    "remote", "san francisco", "sf", "bay area", "new york", "nyc", "seattle",
    "austin", "boston", "chicago", "los angeles", "la", "san jose", "mountain view",
    "palo alto", "seattle", "redmond", "bellevue", "toronto", "vancouver", "montreal",
    "london", "berlin", "amsterdam", "paris", "singapore", "tokyo", "sydney",
}


def extract_skills(text: str) -> List[str]:
    """Extract technical skills from resume text."""
    text_lower = text.lower()
    found_skills = set()

    for skill in SKILL_KEYWORDS:
        if " " in skill or "." in skill or "+" in skill or "#" in skill:
            if skill in text_lower:
                found_skills.add(skill)
        else:
            # Word boundary match for single words
            if re.search(rf"\b{re.escape(skill)}\b", text_lower):
                found_skills.add(skill)

    return sorted(found_skills)


def extract_target_roles(text: str) -> List[str]:
    """Extract target roles from resume text."""
    text_lower = text.lower()
    found_roles = set()

    for role in ROLE_KEYWORDS:
        if role in text_lower:
            found_roles.add(role.title())

    return sorted(found_roles)


def extract_locations(text: str) -> List[str]:
    """Extract location preferences from resume text."""
    text_lower = text.lower()
    found_locations = set()

    for loc in LOCATION_KEYWORDS:
        if loc in text_lower:
            found_locations.add(loc.title())

    return sorted(found_locations)


def extract_remote_preference(text: str) -> Optional[bool]:
    """Extract remote work preference."""
    text_lower = text.lower()

    remote_indicators = ["remote", "work from home", "wfh", "distributed", "anywhere", "hybrid"]
    onsite_indicators = ["onsite", "on-site", "in office", "in-office", "office required"]

    remote_score = sum(1 for ind in remote_indicators if ind in text_lower)
    onsite_score = sum(1 for ind in onsite_indicators if ind in text_lower)

    if remote_score > onsite_score:
        return True
    elif onsite_score > remote_score:
        return False
    return None


def extract_stipend(text: str) -> Optional[int]:
    """Extract minimum stipend/salary expectation in USD cents per month."""
    text_lower = text.lower()

    # Look for patterns like "$8,000/month", "$100k/year", "8000/month", "100k annually"
    patterns = [
        r"\$?([\d,]+(?:\.\d+)?)\s*[k]?\s*(?:/|per)\s*(?:month|mo)",
        r"\$?([\d,]+(?:\.\d+)?)\s*[k]?\s*(?:/|per)\s*(?:year|yr|annual|annually)",
    ]

    monthly_values = []
    for pattern in patterns:
        matches = re.findall(pattern, text_lower)
        for match in matches:
            val = float(match.replace(",", ""))
            if "k" in match.lower():
                val *= 1000
            # Check if yearly
            context_start = max(0, text_lower.find(match) - 30)
            context = text_lower[context_start:text_lower.find(match) + 30]
            if "year" in context or "annual" in context:
                val = val / 12
            monthly_values.append(int(val * 100))  # Convert to cents

    if monthly_values:
        return min(monthly_values)  # Return minimum expected
    return None


def extract_experience_years(text: str) -> Optional[float]:
    """Extract years of experience from resume."""
    text_lower = text.lower()

    # Pattern: "X years of experience", "X+ years", "X yrs exp"
    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)",
        r"(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\s*(?:in|of|working)",
    ]

    years = []
    for pattern in patterns:
        matches = re.findall(pattern, text_lower)
        years.extend([float(m) for m in matches])

    if years:
        return max(years)
    return None


def extract_education(text: str) -> List[str]:
    """Extract education background."""
    text_lower = text.lower()
    education = []

    degree_keywords = [
        "phd", "ph.d", "doctorate", "master", "msc", "m.s.", "ms ", "m.tech", "mtech",
        "bachelor", "bsc", "b.s.", "bs ", "b.tech", "btech", "be ", "b.e.",
        "associate", "diploma", "certificate", "bootcamp",
    ]

    for degree in degree_keywords:
        if degree in text_lower:
            education.append(degree.upper())
            break  # Just note highest found

    # Look for university names
    uni_keywords = ["university", "college", "institute", "mit", "stanford", "berkeley",
                    "cmu", "caltech", "harvard", "princeton", "yale", "cornell",
                    "georgia tech", "gatech", "ut austin", "uiuc", "purdue",
                    "waterloo", "toronto", "ubc", "mcgill", "eth", "epfl"]

    for uni in uni_keywords:
        if uni in text_lower:
            education.append(uni.title())

    return list(set(education))


def extract_projects(text: str) -> List[str]:
    """Extract project names/descriptions."""
    projects = []
    text_lower = text.lower()

    # Look for "Project:" or "Projects:" sections
    project_section = re.search(r"projects?[:\n](.*?)(?:\n\n|\n[A-Z]|\Z)", text_lower, re.IGNORECASE | re.DOTALL)
    if project_section:
        projects_text = project_section.group(1)
        # Split by bullet points or newlines
        for line in projects_text.split("\n"):
            line = line.strip("-•* \t")
            if len(line) > 10:
                projects.append(line[:200])

    return projects[:5]


def extract_certifications(text: str) -> List[str]:
    """Extract certifications."""
    certs = []
    text_lower = text.lower()

    cert_keywords = [
        "aws certified", "google cloud certified", "azure certified",
        "kubernetes certified", "ckad", "cka", "ckas",
        "tensorflow certified", "pytorch certified",
        "scrum master", "pmp", "cissp", "ceh", "oscp",
    ]

    for cert in cert_keywords:
        if cert in text_lower:
            certs.append(cert.title())

    return certs


async def parse_resume_to_profile(text: str) -> ParsedCandidateProfile:
    """
    Parse resume text into structured candidate profile.
    """
    profile = ParsedCandidateProfile(
        target_roles=extract_target_roles(text),
        skills=extract_skills(text),
        experience_highlights=[],  # Could extract bullet points
        preferred_locations=extract_locations(text),
        remote_preference=extract_remote_preference(text),
        min_stipend_cents=extract_stipend(text),
        experience_years=extract_experience_years(text),
        education=extract_education(text),
        projects=extract_projects(text),
        certifications=extract_certifications(text),
    )

    return profile


# ──────────────────────────────────────────────────────────────────────────────
# High-level API
# ──────────────────────────────────────────────────────────────────────────────

async def parse_resume_file(file_bytes: bytes, filename: str) -> Tuple[str, ParsedCandidateProfile]:
    """
    Parse resume file and return extracted text + structured profile.
    """
    text = await extract_resume_text(file_bytes, filename)
    profile = await parse_resume_to_profile(text)
    return text, profile


async def parse_resume_text_direct(resume_text: str) -> ParsedCandidateProfile:
    """
    Parse resume text directly into structured profile.
    """
    return await parse_resume_to_profile(resume_text)
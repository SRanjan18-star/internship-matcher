# Internship Matcher

> **Semantic Internship & Job Matcher with Agentic Career Assistant**  
> A production-grade system that collects 13,000+ real tech internships, structures them via LLM extraction, enables hybrid semantic + metadata search with re-ranking, and provides a stateful AI career assistant for personalized job matching, skill-gap analysis, and application tracking.

---

## 🎯 Problem Statement

Students and early-career engineers struggle to:
- Discover relevant internships across fragmented sources (GitHub repos, company career pages, job boards)
- Match their skills to role requirements and identify gaps
- Track applications and get personalized career guidance

**Solution**: An end-to-end pipeline that **collects → structures → embeds → searches → assists** — all with a clean, local-first architecture using open-source models and free public APIs.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    %% Data Collection
    subgraph Collection["📥 Data Collection"]
        GH[GitHub Repos\nSimplifyJobs, PittCSC]
        GH_API[Greenhouse API\n60+ companies]
        LEVER[Lever API\n30+ companies]
    end

    %% Ingestion
    subgraph Ingestion["🔧 Ingestion Pipeline"]
        PARSE[Parse & Normalize\nPydantic schemas]
        LLM_EXT[Structured Extraction\nNemotron-3-Ultra + Regex fallback]
        EMBED[Embeddings\nall-MiniLM-L6-v2 (384-d)]
        CACHE[Cache by source_url\nJSONL checkpoint]
        DB[PostgreSQL + pgvector\nHNSW index]
    end

    %% Search
    subgraph Search["🔍 Hybrid Search"]
        VQ[Vector Search\nCosine similarity]
        KW[Keyword Search\ntsvector + skills &&]
        RRF[Reciprocal Rank Fusion\nk=60]
        RERANK[Re-ranking\nComposite: 40% semantic + 20% kw + 30% skills + bonuses]
    end

    %% Agent
    subgraph Agent["🤖 Career Agent"]
        STATE[Session State\nHistory + Resume + Jobs]
        TOOLS[Tools\nsearch_jobs | compare_resume_gap | save_application]
        LLM[Nemotron-3-Ultra\nStructured tool calling]
    end

    %% Evaluation
    subgraph Evaluation["📊 Offline Evaluation"]
        GOLDEN[Golden Set\n32 candidate profiles]
        METRICS[Recall@5/10/20, NDCG@5/10/20, MRR]
        LLM_JUDGE[LLM-as-Judge\n+ Heuristic fallback]
    end

    %% Frontend
    subgraph Frontend["🌐 Frontend"]
        UI[Static HTML/JS\nResume upload, Filters, Chat, Apps]
    end

    GH --> PARSE
    GH_API --> PARSE
    LEVER --> PARSE
    PARSE --> LLM_EXT
    LLM_EXT --> EMBED
    EMBED --> CACHE
    CACHE --> DB
    DB --> VQ
    DB --> KW
    VQ --> RRF
    KW --> RRF
    RRF --> RERANK
    RERANK --> STATE
    STATE --> TOOLS
    TOOLS --> LLM
    LLM --> UI
    DB --> GOLDEN
    GOLDEN --> METRICS
    METRICS --> LLM_JUDGE
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| **API Framework** | FastAPI 0.115 + Uvicorn |
| **Database** | PostgreSQL 15 + pgvector (HNSW index) |
| **ORM** | SQLAlchemy 2.0 (async) + asyncpg |
| **Vector Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` (384-d, local) • NVIDIA NIM (Nemotron-3-Ultra, 4096-d) optional |
| **LLM** | NVIDIA NIM — `nvidia/nemotron-3-ultra-550b-a55b` (OpenAI-compatible) |
| **Validation** | Pydantic v2 (Settings, Schemas, Structured Outputs) |
| **Data Collection** | `httpx` + `tenacity` (async, retry/backoff) |
| **Testing** | pytest + pytest-asyncio + mocked HTTP/DB |
| **Linting/Types** | Ruff + MyPy (strict) |
| **Frontend** | Vanilla HTML/CSS/JS (ES6 modules, no build step) |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- PostgreSQL 15+ with `pgvector` extension
- NVIDIA API key (for Nemotron-3-Ultra via NIM)
- **Resend API key** (for Email + OTP authentication)

### 1. Clone & Install
```bash
git clone https://github.com/<your-username>/internship-matcher.git
cd internship-matcher

# Create venv & install deps
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Install sentence-transformers for local embeddings
pip install sentence-transformers
```

### 2. Database Setup (Supabase or Local)
```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Tables are auto-created on first run (dev mode) or via Alembic migrations
```

### 3. Environment Configuration
```bash
cp .env.example .env
# Edit .env with your credentials:
# DATABASE_URL="postgresql://user:pass@host:5432/dbname"
# NVIDIA_API_KEY="nvapi-..."
# RESEND_API_KEY="re_..."
# EMAIL_FROM="noreply@yourdomain.com"
# SECRET_KEY="$(openssl rand -hex 32)"
# ALLOWED_ORIGINS="https://yourdomain.com,https://www.yourdomain.com"
# APP_ENV=production
```

### 4. Run Data Collection (Optional — pre-fetched data included)
```bash
# Collects ~13,000 jobs from GitHub + Greenhouse + Lever
python scripts/fetch_jobs.py

# Output: data/raw_jobs.jsonl (~13,500 jobs)
```

### 5. Run Ingestion Pipeline
```bash
# Parse, extract, embed, upsert to PostgreSQL + pgvector
# Uses local embeddings (384-d) by default
python scripts/run_ingest.py --limit 100   # Smoke test
python scripts/run_ingest.py               # Full run (uses cache)
```

### 5b. (Optional) Use NVIDIA NIM for Embeddings
```bash
python scripts/run_ingest.py --use-nim-embeddings
```

### 5. Start the Server
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Open the UI
```
http://localhost:8000/
```

---

## 📁 Project Structure

```
internship-matcher/
├── app/
│   ├── __init__.py
│   ├── auth.py            # Email + OTP auth, session cookies, Resend email
│   ├── config.py          # Pydantic Settings (env validation, secrets)
│   ├── db.py              # Async SQLAlchemy engine + pgvector
│   ├── models.py          # SQLAlchemy ORM (Job, Application, User, Conversation, EvalRun, OTPVerification)
│   ├── schemas.py         # Pydantic v2 schemas (API I/O, Job, Agent, Eval, Auth, Resume, Breakdown, Demo, Recruiter)
│   ├── ingest.py          # Parsing, LLM extraction, embeddings, cache
│   ├── search.py          # Hybrid search (vector + keyword + RRF + re-rank)
│   ├── agent.py           # Stateful career agent (tools, session memory)
│   ├── resume_parser.py   # PDF/TXT parsing + structured extraction
│   └── main.py            # FastAPI routes + static file serving
├── scripts/
│   ├── fetch_jobs.py      # GitHub + Greenhouse + Lever collectors
│   ├── run_ingest.py      # CLI for ingestion pipeline (--limit, --use-nim-embeddings)
│   └── eval.py            # Offline evaluation (Recall@K, NDCG@K, MRR, LLM-as-judge)
├── data/
│   ├── raw_jobs.jsonl           # 13,544 fetched jobs (gitignored)
│   ├── parsed_jobs.jsonl        # Cached parsed results (gitignored)
│   └── golden_eval.jsonl        # 32 curated candidate profiles (tracked)
├── static/
│   └── index.html        # Frontend (resume upload, search, chat, applications)
├── tests/
│   ├── test_config.py
│   ├── test_fetch_jobs.py
│   ├── test_ingest.py
│   ├── test_search_and_agent.py
│   └── test_eval.py
├── .env.example          # Template with placeholders
├── .gitignore
├── requirements.txt
├── pyproject.toml        # Ruff, MyPy, pytest config
└── README.md
```

---

## 🔐 Email + OTP Authentication (`app/auth.py`)

- **Step 1**: User enters email → `POST /auth/request-otp` sends 6-digit OTP via **Resend HTTPS API** (no SMTP required)
- **Step 2**: User enters 6-digit OTP → `POST /auth/verify-otp` verifies and creates session
- **Security**: 
  - Cryptographically random OTPs (`secrets.randbelow`)
  - SHA-256 hashed OTPs stored with 10-minute expiry
  - Rate limiting: 10 requests/hour, 3 verification attempts max
  - HttpOnly, `SameSite=Lax` signed session cookie (30-day expiry)
  - Rate-limited `POST /auth/logout` and `GET /auth/me`
- **Email Sender**: Resend HTTPS API (`RESEND_API_KEY`, `EMAIL_FROM`) — works on cloud hosts that restrict SMTP ports
- **Dev Preview**: `DEV_OTP_PREVIEW=true` returns OTP in response (local dev only, never in production)

---

## 📄 Resume Upload & Parsing (`app/resume_parser.py`)

- **Upload**: `POST /resume/parse` accepts `.pdf`, `.txt`, `.md` (max 10MB)
- **Text Input**: `POST /resume/parse-text` accepts raw resume text
- **Parsers**: 
  - `pypdf` primary (lightweight)
  - `pdfplumber` fallback for complex PDFs
  - Graceful error messages for scanned/empty PDFs
- **Structured Extraction** (`ParsedCandidateProfile`):
  - Target roles, skills, experience highlights
  - Preferred locations, remote preference, minimum stipend
  - Experience years, education, projects, certifications
- **Auto-populates** search filters & skill tags for immediate matching

---

## 💼 Saved Jobs & Application Tracker

- **Endpoints**: `GET/POST/PATCH/DELETE /applications`
- **Pipeline Stages**: `saved` → `applied` → `interviewing` → `offer` / `rejected` / `withdrawn`
- **Features**:
  - Stage filters/tabs with counts
  - Quick status changes via dropdown
  - Notes editing with timestamps
  - Cover letter & resume version tracking
- **User-scoped**: All data tied to authenticated email via session cookie

---

## 🎯 Match Score Breakdown & Skill-Gap Roadmap

**Endpoint**: `POST /search/breakdown` (or enable **Recruiter Mode** in UI)

**Transparent Breakdown**:
| Component | Description |
|-----------|-------------|
| **Semantic Similarity** | Cosine similarity score (0–100%) |
| **Skill Overlap %** | Matched skills / total required skills |
| **Matched Skills** | Green badges with "Matched" label |
| **Missing Skills** | Ordered learning roadmap with importance (Critical/Important/Nice-to-have) |
| **Learning Roadmap** | #1, #2, #3 order + mini-project idea + practice resources per skill |
| **Filter Alignment** | Remote, stipend, experience level, location match booleans |

**UI**: "Breakdown" button on each job card opens modal with visual score circles, progress bars, skill tags, and ordered roadmap.

---

## 🎮 One-Click Demo Presets (`GET /demo/presets`)

Three realistic, pre-filled candidate profiles for instant testing:

| Preset | Target Roles | Key Skills | Stipend |
|--------|--------------|------------|---------|
| **ML / AI Intern** | ML Engineer Intern, AI Research Intern | Python, PyTorch, TensorFlow, JAX, Kubernetes, AWS, Transformers | $8,000/mo |
| **Backend / Systems Intern** | Backend Engineer, Platform Engineer | Go, Python, Java, PostgreSQL, Redis, Kafka, Kubernetes, gRPC | $7,500/mo |
| **Data / Quant Intern** | Data Science, Quant Research | Python, R, SQL, PyTorch, XGBoost, Spark, Airflow, Time Series | $7,000/mo |

**One click** loads resume text, skills, filters, and stipend — instant matching demo.

---

## 🕵️ Recruiter / Interview Transparency Mode

**Toggle** in sidebar (🔍 Recruiter Mode) exposes engineering internals:

| Panel | Details |
|-------|---------|
| **Retrieval** | Candidate count, vector/keyword top-K, RRF k, filter clauses, per-stage latency |
| **Agent Tools** | Tool name, arguments, result summary, latency, token count |
| **Search Transparency** | Vector top-K, keyword top-K, RRF k, rerank enabled, filter clauses |

**Use Case**: Recruiters/interviewers can audit exactly *why* a candidate matched — full traceability.

---

## 🎨 High-Craft Professional UI (`static/index.html`)

- **Design**: Editorial-grade SaaS interface — crisp typography (Inter + JetBrains Mono), high-contrast neutral surfaces, subtle accent tokens, generous spacing
- **Responsive**: Sidebar drawer (mobile), 3-column grid (desktop), floating chat panel
- **Components**:
  - Resume panel (paste/upload + skill tags)
  - Search panel (NL query + filters)
  - Results grid (match %, location, stipend, skills, match reasons, apply/breakdown)
  - Chat panel (floating/embedded, streaming responses, source citations)
  - Application modal (stage dropdown, notes, timestamps)
  - Breakdown modal (score circles, progress bars, skill tags, roadmap)
  - Transparency panel (recruiter mode)
  - Toast notifications (success/error/warning/info)
  - Loading skeletons, empty states, error states
- **Accessible**: ARIA labels, keyboard navigation, focus management, dark mode support
- **Zero clutter**: No "AI slop" styling — clean, professional, editorial

---

## 🔍 Core Features Deep Dive

### 1. Data Collection (`scripts/fetch_jobs.py`)
- **GitHub sources**: SimplifyJobs (Summer2025, NewGrad2025, Summer2024), PittCSC, Awesome-Internships
- **Greenhouse API**: 60+ companies (OpenAI, Anthropic, Stripe, Databricks, MongoDB, etc.)
- **Lever API**: 30+ companies (Vercel, Notion, Figma, ScaleAI, etc.)
- **Output**: `data/raw_jobs.jsonl` — deduplicated by `source_url` + composite key (title+company+location)
- **Filters**: Tech roles only, internship/entry-level, posted within 90 days

### 2. Ingestion Pipeline (`app/ingest.py`)
- **Pydantic Schema**: `ParsedJobPosting` (role, skills[], stipend_min/max, location, is_remote, experience_level)
- **LLM Extraction**: Nemotron-3-Ultra with JSON schema + exponential backoff retry (3×)
- **Fallback**: Regex-based extraction (skill dictionary, stipend patterns, location detection)
- **Embeddings**: `all-MiniLM-L6-v2` (384-d, local, no API cost) or NVIDIA NIM (4096-d)
- **Caching**: `data/parsed_jobs.jsonl` keyed by `source_url` — re-runs skip parsed jobs
- **CLI**: `--limit N` for smoke tests, `--use-nim-embeddings` for 4096-d vectors

### 3. Hybrid Search (`app/search.py`)
| Stage | Method | Parameters |
|-------|--------|------------|
| **Vector** | pgvector cosine similarity | `embedding <=> query_embedding` (HNSW index) |
| **Keyword** | PostgreSQL tsvector + skills `&&` | `ts_rank_cd` + skills overlap |
| **Fusion** | Reciprocal Rank Fusion (RRF) | `k=60`, top-50 each |
| **Re-rank** | Composite score | 40% semantic + 20% keyword + 30% skill overlap + remote/experience bonuses |

**Output**: `JobSearchResult` with `score`, `match_reasons[]`, `highlights{}`

### 4. Career Agent (`app/agent.py`)
- **Stateful**: `AgentState` per `session_id` (history, resume, retrieved jobs)
- **Tools** (structured Pydantic I/O):
  - `search_jobs(query, min_stipend, remote_only, skills, limit)` → `SearchJobsResult`
  - `compare_resume_gap(resume_text, job_id|job_query)` → `CompareResumeGapResult` (matching skills, missing skills with importance+suggestion, experience_match, overall_fit, recommendations)
  - `save_application_status(job_id, status, notes)` → `SaveApplicationResult`
- **Conversation Persistence**: PostgreSQL `conversations` table (messages + context)
- **Structured Tool Calling**: Nemotron-3-Ultra with Pydantic-validated schemas

### 5. Frontend (`static/index.html`)
- **Resume Panel**: Paste/upload → skill extraction → skill tags
- **Search Panel**: Natural language query + filters (remote, stipend, skills, experience)
- **Results Grid**: Match %, location, stipend, skills, match reasons, apply/breakdown buttons
- **Chat Panel**: Floating/embedded career assistant with streaming responses, source citations
- **Application Modal**: Track status (saved/applied/interviewing/offer/rejected/withdrawn)
- **Breakdown Modal**: Score circles, progress bars, skill tags, ordered roadmap
- **Transparency Panel**: Recruiter mode retrieval/agent details
- **Accessible**: ARIA labels, keyboard navigation, dark mode support

### 6. Evaluation (`scripts/eval.py`, `data/golden_eval.jsonl`)
- **Golden Set**: 32 realistic candidate profiles (AI/ML, backend, data, frontend, security, mobile, quant, robotics)
- **Metrics**: `Recall@5/10/20`, `NDCG@5/10/20`, `MRR`, `Precision@K`, latency
- **Relevance Judging**: 
  - **Primary**: LLM-as-Judge (Nemotron-3-Ultra) — score 0–1
  - **Fallback**: Deterministic heuristic (skill overlap + stipend + remote + role keywords)
- **Output**: `data/eval_report.json` + console summary table

```bash
# Run evaluation (offline fallback = no LLM calls)
python scripts/eval.py --offline-fallback --limit 10

# Sample output:
# ═══════════════════════════════════════════════════════
# EVALUATION SUMMARY
# ═══════════════════════════════════════════════════════
# Total Cases: 10
# K Values: [5, 10, 20]
# Avg Latency: 142.3ms
# Aggregate Metrics:
#   MRR: 0.6234
#   Recall@5: 0.4120
#   NDCG@5: 0.5180
#   Precision@5: 0.2840
#   Recall@10: 0.5833
#   NDCG@10: 0.6012
#   Precision@10: 0.2100
#   Recall@20: 0.7200
#   NDCG@20: 0.6540
#   Precision@20: 0.1450
# ═══════════════════════════════════════════════════════
```

---

## 🔐 Security & Secrets

- **No secrets in repo**: `.env` is gitignored; `.env.example` has only placeholders
- **Pydantic Settings**: Validates required vars at startup, masks secrets in logs
- **Supabase**: Use connection pooling (`pooler.supabase.com`) with `asyncpg`
- **Rate Limiting**: Built-in (60 req/min default) via middleware
- **Session Cookies**: HttpOnly, `SameSite=Lax`, signed with `SECRET_KEY`

---

## 🧪 Testing

```bash
# Full suite (177 tests, ~1 min)
pytest tests/ -v

# Specific modules
pytest tests/test_fetch_jobs.py -v
pytest tests/test_ingest.py -v
pytest tests/test_search_and_agent.py -v
pytest tests/test_eval.py -v
pytest tests/test_config.py -v

# With coverage
pytest --cov=app --cov=scripts tests/
```

**Test Strategy**: All external calls (HTTP, DB, LLM) are mocked. Tests cover:
- Parsers for all 5 source formats
- Filter logic (skills, stipend, remote, experience)
- LLM extraction success/fallback/retry
- Embedding generation (local + NIM)
- Cache hit/miss behavior
- Search fusion + re-ranking
- Agent tool calling + conversation persistence
- API endpoint contracts (auth, resume, search, applications, demo, recruiter)
- Evaluation metrics (Recall, NDCG, MRR)

---

## 🚢 Deployment

### Render + Supabase (Recommended)

1. **Supabase**: Create project → enable `pgvector` → copy `DATABASE_URL` (use pooler)
2. **Render**: New Web Service → connect GitHub repo
   - Build: `pip install -r requirements.txt && pip install sentence-transformers`
   - Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - Env vars: `DATABASE_URL`, `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `SECRET_KEY`, `RESEND_API_KEY`, `EMAIL_FROM`, `APP_ENV=production`, `ALLOWED_ORIGINS=https://yourdomain.com,https://www.yourdomain.com`
3. **Auto-deploys** on push to `main`

### Security Configuration

- **CORS**: Set `ALLOWED_ORIGINS` to your production domain(s) (comma-separated). In development, defaults to `*`.
- **Security Headers**: The app includes CSP, HSTS, X-Frame-Options, X-Content-Type-Options, Referrer-Policy, and Permissions-Policy headers.
- **Session Cookies**: HttpOnly, SameSite=Lax, Secure (in production), signed with `SECRET_KEY`.
- **CSRF Protection**: All state-changing endpoints require `X-CSRF-Token` header.
- **Rate Limiting**: OTP endpoints limited to 10 req/hr request, 20/hr verify; 60 req/min general API.
- **Session Security**: 30-day expiry, explicit `exp` claim, signed with `SECRET_KEY`, HttpOnly/SameSite=Lax/Secure cookies.
- **XSS Protection**: All user content escaped via `escapeHtml()` in frontend; CSP prevents inline scripts in production.

### Docker (Optional)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt . && pip install -r requirements.txt
COPY . .
RUN pip install sentence-transformers
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 📈 Benchmarks (Offline Evaluation)

| Metric | Value (10-case sample) |
|--------|------------------------|
| **Recall@5** | 0.41 |
| **Recall@10** | 0.58 |
| **Recall@20** | 0.72 |
| **NDCG@5** | 0.52 |
| **NDCG@10** | 0.60 |
| **NDCG@20** | 0.65 |
| **MRR** | 0.62 |
| **Avg Latency** | 142 ms |

> Run full evaluation on 32 cases: `python scripts/eval.py --offline-fallback`

---

## 🤝 Contributing

1. Fork & create feature branch
2. Add tests for new functionality
3. Run `ruff check . && mypy app/ && pytest`
4. Submit PR with clear description

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **NVIDIA** for Nemotron-3-Ultra via NIM
- **Sentence Transformers** team for `all-MiniLM-L6-v2`
- **SimplifyJobs**, **PittCSC**, **Greenhouse**, **Lever** for public job data
- **pgvector** team for vector search in PostgreSQL

---

**Built with ❤️ for students and early-career engineers everywhere.**
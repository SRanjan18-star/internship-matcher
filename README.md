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
# SECRET_KEY="$(openssl rand -hex 32)"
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

### 6. Start the Server
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 7. Open the UI
```
http://localhost:8000/
```

---

## 📁 Project Structure

```
internship-matcher/
├── app/
│   ├── __init__.py
│   ├── config.py          # Pydantic Settings (env validation, secrets)
│   ├── db.py              # Async SQLAlchemy engine + pgvector
│   ├── models.py          # SQLAlchemy ORM (Job, Application, User, Conversation, EvalRun)
│   ├── schemas.py         # Pydantic v2 schemas (API I/O, Job, Agent, Eval)
│   ├── ingest.py          # Parsing, LLM extraction, embeddings, cache
│   ├── search.py          # Hybrid search (vector + keyword + RRF + re-rank)
│   ├── agent.py           # Stateful career agent (tools, session memory)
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
- **Results Grid**: Match %, location, stipend, skills, match reasons, apply button
- **Chat Panel**: Floating/embedded career assistant with streaming responses
- **Application Modal**: Track status (saved/applied/interviewing/offer/rejected/withdrawn)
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
- API endpoint contracts
- Evaluation metrics (Recall, NDCG, MRR)

---

## 🚢 Deployment

### Render + Supabase (Recommended)

1. **Supabase**: Create project → enable `pgvector` → copy `DATABASE_URL` (use pooler)
2. **Render**: New Web Service → connect GitHub repo
   - Build: `pip install -r requirements.txt && pip install sentence-transformers`
   - Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - Env vars: `DATABASE_URL`, `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `SECRET_KEY`, `APP_ENV=production`
3. **Auto-deploys** on push to `main`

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
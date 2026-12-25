# ResearchPilot

AI-assisted research paper evaluation, semantic literature discovery, evidence-based novelty assessment, and publication assistant built on FastAPI and vanilla JavaScript.

## Features

- **Authentication & Security**: JWT access tokens with refresh-token rotation, PBKDF2 password hashing, database-backed rate limiting, password reset tokens, CSP & security headers.
- **Manuscript Ingestion & Extraction**: PDF (PyMuPDF single/double-column reading order + `pypdf` fallback) and DOCX extraction, line-break/broken-word hyphenation repair, repeated header/footer stripping, section/page mapping, and extraction diagnostics (`Ready`, `Ready with warnings`, `Partial extraction`, `Extraction failed`).
- **Duplicate Detection & Version History**: SHA-256 content fingerprinting per user with concurrency locking, duplicate manuscript detection (`409 DUPLICATE_MANUSCRIPT`), revision uploads, and optional confirmed duplicate cleanup.
- **Background Analysis & Status Polling**: Async job execution with real stage tracking (`Extracting manuscript` → `Identifying research domain` → `Retrieving related literature` → `Verifying evidence` → `Evaluating novelty` → `Calculating readiness score` → `Generating report`), lease-based crash recovery, and `Retry Analysis`.
- **Evidence-Backed Readiness Evaluation (`ai-2.1`)**: Six weighted dimensions (*Problem & Clarity* 20%, *Novelty & Contribution* 20%, *Methodology* 20%, *Experiments & Results* 20%, *Structure & Writing* 10%, *Literature Review* 10%) with domain-aware criteria selection across 14 academic research types.
- **Literature Discovery, Research Gaps & Venue Matching**: Multi-source retrieval (OpenAlex, Crossref, optional Semantic Scholar), relevance filtering, research gap detection, venue suitability ranking, credibility checks, and submission tracker.

## AI & ML Algorithms

- **Local Natural Language Inference (NLI)**: `Xenova/nli-deberta-v3-small` via `onnxruntime` CPU + SentencePiece (or PyTorch `cross-encoder/nli-deberta-v3-small` when available) for context-aware claim verification, negation/future-work/prior-work filtering, and negative-outcome recognition.
- **Scientific Document Embeddings**: `allenai/specter2_base` + `allenai/specter2` proximity adapter via `zuliaio/specter2-proximity-onnx` (`onnxruntime` CPU, 768-dim) with persistent SQLite + ChromaDB caching.
- **Hybrid Scientific Retrieval**: Okapi BM25 lexical baseline, TF-IDF, SPECTER2 cosine similarity, weighted `SPECTER2 + BM25` ranking, and Reciprocal Rank Fusion (RRF) fallback.
- **Evidence-Based Novelty Detection**: Contribution-level extraction across sections, NLI + semantic prior-work comparison across 9 relationship classes, and an explainable novelty rubric separating reporting quality, evidence support, and external literature novelty.
- **Optional LLM Interpretation**: Server-side Gemini / OpenAI / Anthropic integration for qualitative interpretation and structured synthesis, bounded and verified against manuscript quotes with automatic local fallback.

## Technology Stack

- **Backend**: Python 3.10+ (tested on 3.12), FastAPI, Uvicorn, SQLAlchemy 2.0, Alembic, Pydantic v2
- **ML / NLP / Parsing**: `onnxruntime`, `huggingface-hub`, `tokenizers`, `sentencepiece`, `chromadb`, `scikit-learn`, `numpy`, `pymupdf`, `pypdf`, `python-docx`
- **Database**: SQLite (default, `backend/data/app.db`) or PostgreSQL via `DATABASE_URL`
- **Frontend**: Vanilla ES6 JavaScript, CSS design tokens, single-server static serving via FastAPI

## Folder Structure

```text
ResearchPilot/
├── .github/workflows/ci.yml
├── backend/
│   ├── alembic/                  # Database migrations (up to 20261225_06)
│   ├── app/                      # FastAPI application, AI/NLP engines, schemas, models
│   ├── data/                     # Local SQLite DB, ChromaDB, uploads (gitignored)
│   ├── scripts/                  # ONNX export & evaluation benchmark scripts
│   ├── tests/                    # Automated pytest suite
│   ├── alembic.ini
│   ├── pytest.ini
│   └── requirements.txt
├── docs/
│   ├── UPGRADE_REPORT.md
│   └── evaluation_graphs/        # Non-sensitive benchmark SVG charts
├── frontend/
│   ├── css/                      # tokens.css, components.css, style.css
│   ├── js/                       # SPA router, API client, polling, views
│   └── index.html
├── .env.example
├── .gitignore
├── LICENSE
├── pyrightconfig.json
├── README.md
├── run.bat
└── run.sh
```

## Installation & Environment Configuration

1. Copy `.env.example` to `.env` and set your local values (never commit `.env`):
   - `SECRET_KEY` (required in `ENVIRONMENT=production`, at least 32 characters)
   - `DATABASE_URL` (defaults to `sqlite:///./backend/data/app.db` via `backend/app/config.py`)
   - `OPENALEX_MAILTO` (recommended for OpenAlex polite pool)
   - Optional: `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, `SMTP_*`

2. Install dependencies and run migrations:
   ```bash
   python -m pip install -r backend/requirements.txt
   cd backend && python -m alembic upgrade head
   ```

## Startup (Windows & macOS/Linux)

- **Windows** (uses `python -m uvicorn` to avoid Windows Application Control `.exe` blocks):
  ```bat
  run.bat
  ```
  Or manually from the project root:
  ```bat
  .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
  ```
- **macOS / Linux**:
  ```bash
  ./run.sh
  ```
Open **http://127.0.0.1:8000**.

## Testing & Benchmarking

Run the complete automated test suite from `backend/`:
```bash
cd backend
python -m pytest -q
```
Run the retrieval & epistemic verification benchmark:
```bash
python backend/scripts/benchmark_evaluation.py
```

## Model Download Notes

On first run with `NLI_ENABLED=true` and `SCIENTIFIC_EMBEDDINGS_ENABLED=true`, `huggingface_hub` downloads the CPU ONNX models (`Xenova/nli-deberta-v3-small` and `zuliaio/specter2-proximity-onnx`) into the local HuggingFace cache. Subsequent runs execute offline from cache.

## Known Limitations

1. External literature comparisons rely on retrieved titles, abstracts, and bibliographic metadata (`full_text_available = False`).
2. Venue submission-status checks inspect the venue's OpenAlex homepage and may return `Unverified` for JavaScript-rendered or date-less pages.
3. Heuristic novelty and readiness weights are documented defaults pending empirical calibration against independent faculty evaluations (`backend/data/faculty_evaluation_template.csv`).
4. Password reset email delivery requires configuring `SMTP_*` settings in production; in development, reset links are logged server-side.

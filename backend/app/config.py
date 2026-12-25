import json
import os
import secrets
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
BASE_DIR = BACKEND_DIR


def _load_dotenv(path: Path):
    """Lightweight .env loader (never overrides already-set environment variables)."""
    if not path.is_file():
        return
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


_load_dotenv(ROOT_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

ENVIRONMENT = os.getenv("ENVIRONMENT", "development").strip().lower()
_configured_secret = os.getenv("SECRET_KEY", "").strip()
_unsafe_secrets = {"", "change-me", "change-me-to-a-long-random-string",
                   "dev-secret-change-me-in-production-32b", "secret", "secret-key"}
if ENVIRONMENT == "production":
    if not _configured_secret or len(_configured_secret) < 32 or _configured_secret.lower() in _unsafe_secrets:
        raise RuntimeError("Production startup requires a strong SECRET_KEY environment variable.")
    SECRET_KEY = _configured_secret
else:
    SECRET_KEY = _configured_secret if len(_configured_secret) >= 32 else secrets.token_urlsafe(48)
JWT_ISSUER = os.getenv("JWT_ISSUER", "researchpilot")
JWT_AUDIENCE = os.getenv("JWT_AUDIENCE", "researchpilot-web")
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "30"))
REFRESH_TOKEN_DAYS = int(os.getenv("REFRESH_TOKEN_DAYS", "7"))
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'app.db'}")
OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "").strip()
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY", "").strip()
SEMANTIC_SCHOLAR_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))
ALLOWED_EXT = {".pdf", ".docx"}
TOKEN_HOURS = 24 * 7

# Trusted reverse proxies: comma-separated IP addresses or CIDR ranges.
TRUSTED_PROXIES = [x.strip() for x in os.getenv("TRUSTED_PROXIES", "").split(",") if x.strip()]

# Password reset delivery
SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", "").strip()
SMTP_USE_TLS = os.getenv("SMTP_USE_TLS", "true").strip().lower() in ("1", "true", "yes", "on")
PASSWORD_RESET_MINUTES = int(os.getenv("PASSWORD_RESET_MINUTES", "30"))
PASSWORD_RESET_URL = os.getenv("PASSWORD_RESET_URL", "").strip()

# Database-backed authentication throttling
AUTH_LIMIT_WINDOW_SECONDS = int(os.getenv("AUTH_LIMIT_WINDOW_SECONDS", "900"))
AUTH_IP_LIMIT = int(os.getenv("AUTH_IP_LIMIT", "20"))
AUTH_ACCOUNT_LIMIT = int(os.getenv("AUTH_ACCOUNT_LIMIT", "10"))
PASSWORD_RESET_LIMIT = int(os.getenv("PASSWORD_RESET_LIMIT", "5"))

# LLM provider configuration (keys are strictly server-side; never exposed to clients)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()  # auto|gemini|openai|anthropic|rules
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_MAX_CHARS = int(os.getenv("LLM_MAX_CHARS", "38000"))
LLM_MAX_INPUT_TOKENS = int(os.getenv("LLM_MAX_INPUT_TOKENS", "12000"))
LLM_MAX_OUTPUT_TOKENS = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4096"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
EMBEDDING_BATCH_SIZE = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "32")))

# Local Natural Language Inference (NLI) configuration
NLI_ENABLED = os.getenv("NLI_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small").strip()
NLI_ONNX_MODEL = os.getenv("NLI_ONNX_MODEL", "Xenova/nli-deberta-v3-small").strip()
NLI_DEVICE = os.getenv("NLI_DEVICE", "cpu").strip()
NLI_BATCH_SIZE = max(1, int(os.getenv("NLI_BATCH_SIZE", "8")))
NLI_MAX_LENGTH = max(64, min(512, int(os.getenv("NLI_MAX_LENGTH", "512"))))
NLI_CONFIDENCE_THRESHOLD = max(0.35, min(0.98, float(os.getenv("NLI_CONFIDENCE_THRESHOLD", "0.75"))))

# Scientific Document Embeddings (SPECTER2 + proximity adapter) configuration
SCIENTIFIC_EMBEDDINGS_ENABLED = os.getenv("SCIENTIFIC_EMBEDDINGS_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
SCIENTIFIC_MODEL = os.getenv("SCIENTIFIC_MODEL", "allenai/specter2_base").strip()
SCIENTIFIC_ADAPTER = os.getenv("SCIENTIFIC_ADAPTER", "allenai/specter2").strip()
SCIENTIFIC_ONNX_MODEL = os.getenv("SCIENTIFIC_ONNX_MODEL", "zuliaio/specter2-proximity-onnx").strip()
SCIENTIFIC_DEVICE = os.getenv("SCIENTIFIC_DEVICE", "cpu").strip()
SCIENTIFIC_BATCH_SIZE = max(1, int(os.getenv("SCIENTIFIC_BATCH_SIZE", "2")))
SCIENTIFIC_CPU_THREADS = max(1, min(4, int(os.getenv("SCIENTIFIC_CPU_THREADS", "2"))))
SCIENTIFIC_MAX_LENGTH = max(64, min(512, int(os.getenv("SCIENTIFIC_MAX_LENGTH", "512"))))
SCIENTIFIC_CACHE_ENABLED = os.getenv("SCIENTIFIC_CACHE_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
SCIENTIFIC_QUANTIZATION = os.getenv("SCIENTIFIC_QUANTIZATION", "int8").strip().lower()
SCIENTIFIC_MIN_FREE_RAM_MB = max(256, int(os.getenv("SCIENTIFIC_MIN_FREE_RAM_MB", "768")))

# Configurable readiness weights (internal indicators, NOT validated predictors of acceptance)
DEFAULT_READINESS_WEIGHTS = {
    "problem": 20,      # Clarity
    "novelty": 20,      # Novelty & contribution
    "methodology": 20,  # Methodology
    "experiments": 20,  # Experiments & results
    "structure": 10,    # Structure & formatting
    "literature": 10,   # Literature review
}


def _parse_weights():
    raw = os.getenv("READINESS_WEIGHTS", "").strip()
    if not raw:
        return dict(DEFAULT_READINESS_WEIGHTS)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and all(k in parsed for k in DEFAULT_READINESS_WEIGHTS):
            return {k: max(0, float(parsed[k])) for k in DEFAULT_READINESS_WEIGHTS}
    except Exception:
        pass
    return dict(DEFAULT_READINESS_WEIGHTS)


READINESS_WEIGHTS = _parse_weights()
SUITABILITY_WEIGHTS = {
    "scope": 35, "readiness": 20, "contribution_fit": 15,
    "formatting": 15, "availability": 15,
}
AVAILABILITY_FRESHNESS_HOURS = 24
ANALYSIS_VERSION = "ai-2.1"

# Literature retrieval & relevance filtering thresholds (configurable via env)
MIN_PAPER_RELEVANCE_SCORE = float(os.getenv("MIN_PAPER_RELEVANCE_SCORE", "0.15"))
MIN_RELEVANT_PAPERS_FOR_GAPS = int(os.getenv("MIN_RELEVANT_PAPERS_FOR_GAPS", "2"))
MAX_RELATED_PAPERS = int(os.getenv("MAX_RELATED_PAPERS", "30"))
SCHOLARLY_CACHE_TTL = int(os.getenv("SCHOLARLY_CACHE_TTL", "3600"))

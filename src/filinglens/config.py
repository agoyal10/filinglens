"""Project-wide settings. Everything secret comes from the environment (.env locally)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
INDEX = DATA / "index"
EVAL_DIR = ROOT / "eval"
RUNS = EVAL_DIR / "runs"

# Companies and fiscal years in scope. CIKs are SEC company identifiers.
COMPANIES = {
    "AAPL": {"cik": 320193, "name": "Apple"},
    "MSFT": {"cik": 789019, "name": "Microsoft"},
    "GOOGL": {"cik": 1652044, "name": "Alphabet"},
    "AMZN": {"cik": 1018724, "name": "Amazon"},
    "NVDA": {"cik": 1045810, "name": "NVIDIA"},
    "META": {"cik": 1326801, "name": "Meta"},
}
FISCAL_YEARS = [int(y) for y in os.getenv("FILINGLENS_FISCAL_YEARS", "2023,2024,2025").split(",")]

# Models. The judge is deliberately a larger model than the one under test.
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "gpt-5.4-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-5.5")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
# Off by default: on the dev set this web-trained cross-encoder lowered evidence recall@5 (98% -> 83%)
# because it ranks prose above financial tables. Kept as an ablation (B_rerank).
USE_RERANK = os.getenv("FILINGLENS_RERANK", "0") == "1"

SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")
API_KEYS = {k.strip() for k in os.getenv("FILINGLENS_API_KEYS", "dev-key").split(",") if k.strip()}

# Infrastructure. Unset = single-process mode (embedded Qdrant, in-process job queue), which is
# what the eval harness and Cloud Run use. docker-compose sets both to run a separate worker.
QDRANT_URL = os.getenv("QDRANT_URL") or None
REDIS_URL = os.getenv("REDIS_URL") or None
EMBED_CACHE_PATH = Path(os.getenv("EMBED_CACHE_PATH", str(INDEX / "embed_cache.duckdb")))

# Abuse limits for the public API (each question costs real model tokens)
RATE_LIMIT_PER_HOUR = int(os.getenv("RATE_LIMIT_PER_HOUR", "60"))
DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD", "2.0"))  # hard stop on model spend per UTC day

# Agent limits (design doc: max 3 retries, 8 tool calls per question)
MAX_RETRIES = 3
MAX_TOOL_CALLS = 8
MCP_PORT = int(os.getenv("MCP_PORT", "8765"))  # localhost only

for d in (RAW, PROCESSED, INDEX, RUNS):
    d.mkdir(parents=True, exist_ok=True)

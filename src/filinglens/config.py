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
FISCAL_YEARS = [2023, 2024, 2025]

# Models. The judge is deliberately a larger model than the one under test.
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "gpt-5.4-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-5.5")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")
API_KEYS = {k.strip() for k in os.getenv("FILINGLENS_API_KEYS", "dev-key").split(",") if k.strip()}

# Agent limits (design doc: max 3 retries, 8 tool calls per question)
MAX_RETRIES = 3
MAX_TOOL_CALLS = 8

for d in (RAW, PROCESSED, INDEX, RUNS):
    d.mkdir(parents=True, exist_ok=True)

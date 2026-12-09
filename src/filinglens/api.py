"""FilingLens HTTP API.

    uv run uvicorn filinglens.api:app --port 8000

Every endpoint except /health needs an `X-API-Key` header (keys from FILINGLENS_API_KEYS).
Each key is rate-limited, because every question spends real model tokens.
Each answer is logged as one JSON line (approach, latency, cost, tool calls, flags) to stdout,
which Cloud Run ships to Cloud Logging.
"""
import json
import logging
import statistics
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from filinglens.config import (
    ANSWER_MODEL,
    API_KEYS,
    COMPANIES,
    DAILY_BUDGET_USD,
    FISCAL_YEARS,
    RATE_LIMIT_PER_HOUR,
    RAW,
    REDIS_URL,
)
from filinglens.index.store import DB_PATH, db

log = logging.getLogger("filinglens")
logging.basicConfig(level=logging.INFO, format="%(message)s")

Approach = Literal["agent_sdk", "agent_graph", "table_rag", "vanilla_rag"]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    approach: Approach = "agent_sdk"
    session_id: str | None = Field(default=None, max_length=100, description="Agents SDK only: keeps conversation memory")


class IngestRequest(BaseModel):
    ticker: str
    fiscal_year: int = Field(ge=2015, le=2030)


# ------------------------------------------------------------------ auth + rate limit
_calls: dict[str, deque] = defaultdict(deque)
_rl_lock = threading.Lock()


def require_key(x_api_key: str = Header(default="")) -> str:
    if x_api_key not in API_KEYS:
        raise HTTPException(401, "missing or invalid X-API-Key")
    now = time.time()
    with _rl_lock:
        q = _calls[x_api_key]
        while q and q[0] < now - 3600:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_HOUR:
            raise HTTPException(429, f"rate limit: {RATE_LIMIT_PER_HOUR} requests per hour per key")
        q.append(now)
    return x_api_key


# ------------------------------------------------------------------ daily spend cap
_spend = {"day": "", "usd": 0.0}


def _check_budget() -> None:
    today = time.strftime("%Y-%m-%d", time.gmtime())
    with _rl_lock:
        if _spend["day"] != today:
            _spend.update(day=today, usd=0.0)
        if _spend["usd"] >= DAILY_BUDGET_USD:
            raise HTTPException(503, "daily model budget reached; try again tomorrow (UTC)")


def _record_spend(usd: float) -> None:
    with _rl_lock:
        _spend["usd"] += usd


# ------------------------------------------------------------------ index reload (worker mode)
_index_mtime = {"value": 0.0}


def _maybe_reload() -> None:
    """With a separate worker process, pick up newly indexed filings by watching the DB file."""
    if not REDIS_URL or not DB_PATH.exists():
        return
    m = DB_PATH.stat().st_mtime
    if m != _index_mtime["value"]:
        if _index_mtime["value"]:
            from filinglens import tools
            from filinglens.retrieval.search import reset_caches
            reset_caches()
            tools.reset()
        _index_mtime["value"] = m


# ------------------------------------------------------------------ metrics
_recent: deque = deque(maxlen=500)


@asynccontextmanager
async def lifespan(_: FastAPI):
    from filinglens.mcp_server import serve_in_background
    serve_in_background()  # the agents' tools, on localhost only
    _maybe_reload()
    yield


app = FastAPI(title="FilingLens", version="1.0", lifespan=lifespan,
              description="Cited answers from SEC 10-K filings of six large US tech companies.")


@app.get("/health")
def health():
    return {"status": "ok", "model": ANSWER_MODEL}


@app.get("/filings")
def filings(_: str = Depends(require_key)):
    con = db(read_only=True)
    rows = con.execute("SELECT doc_id, ticker, fiscal_year, report_date FROM filings ORDER BY ticker, fiscal_year").fetchall()
    con.close()
    urls = {}
    manifest = RAW / "manifest.json"
    if manifest.exists():
        for m in json.loads(manifest.read_text()):
            urls[f"{m['ticker']}_FY{m['fiscal_year']}"] = (
                f"https://www.sec.gov/Archives/edgar/data/{m['cik']}/{m['accession'].replace('-', '')}/{m['primary_doc']}")
    return {"companies": COMPANIES, "fiscal_years": FISCAL_YEARS,
            "filings": [dict(zip(("doc_id", "ticker", "fiscal_year", "report_date"), r)) | {"url": urls.get(r[0])}
                        for r in rows]}


@app.post("/ask")
async def ask(req: AskRequest, key: str = Depends(require_key)):
    _check_budget()
    _maybe_reload()
    if req.approach == "agent_sdk":
        from filinglens.agents.sdk_agent import answer_agent_sdk_async
        result = await answer_agent_sdk_async(req.question, req.session_id)
    elif req.approach == "agent_graph":
        from filinglens.agents.graph_agent import answer_langgraph_async
        result = await answer_langgraph_async(req.question)
    else:
        from filinglens.pipelines.rag import answer_table_aware, answer_vanilla
        fn = answer_table_aware if req.approach == "table_rag" else answer_vanilla
        result = await run_in_threadpool(fn, req.question)
    record = {"event": "answer", "approach": result.approach, "found": result.answer.found,
              "latency_s": round(result.latency_s, 2), "cost_usd": result.usage.get("cost_usd", 0),
              "tool_calls": result.tool_calls, "flags": result.flags, "key": key[:4] + "…"}
    _record_spend(record["cost_usd"])
    log.info(json.dumps(record))
    _recent.append(record)
    return result.model_dump()


@app.post("/ingest", status_code=202)
def ingest(req: IngestRequest, _: str = Depends(require_key)):
    from filinglens.jobs import enqueue_ingest
    if req.ticker.upper() not in COMPANIES:
        raise HTTPException(422, f"ticker must be one of {', '.join(COMPANIES)}")
    job_id = enqueue_ingest(req.ticker, req.fiscal_year)
    return {"job_id": job_id, "status": "queued", "poll": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}")
def job(job_id: str, _: str = Depends(require_key)):
    from filinglens.jobs import job_status
    status = job_status(job_id)
    if status is None:
        raise HTTPException(404, "no such job")
    return status


@app.get("/metrics")
def metrics(_: str = Depends(require_key)):
    rows = list(_recent)
    if not rows:
        return {"answers": 0, "spend_today_usd": round(_spend["usd"], 4)}
    lat = sorted(r["latency_s"] for r in rows)
    return {"answers": len(rows), "abstain_rate": round(sum(not r["found"] for r in rows) / len(rows), 3),
            "latency_p50_s": statistics.median(lat), "latency_p95_s": lat[int(0.95 * (len(lat) - 1))],
            "mean_cost_usd": round(sum(r["cost_usd"] for r in rows) / len(rows), 5),
            "mean_tool_calls": round(sum(r["tool_calls"] for r in rows) / len(rows), 2),
            "spend_today_usd": round(_spend["usd"], 4), "daily_budget_usd": DAILY_BUDGET_USD}

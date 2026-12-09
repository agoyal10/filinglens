"""Background ingestion: fetch one 10-K from EDGAR, parse, chunk, embed and index it.

Ingestion takes 30-90 seconds (download + ~400 embedding calls' worth of text), so the API never
does it inline. Two queue backends, same job function:

- REDIS_URL set (docker-compose): jobs go to an RQ queue and a separate worker process runs them
      uv run rq worker ingest --url redis://localhost:6379
- REDIS_URL unset (single container, e.g. Cloud Run): a one-thread in-process executor runs them,
  one at a time. Job state lives in memory, which is fine for a single instance.
"""
import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

from filinglens.config import COMPANIES, RAW, REDIS_URL


def ingest(ticker: str, fiscal_year: int) -> dict:
    """The job itself. Idempotent: re-running replaces that filing's data in every store."""
    from filinglens.index.store import index_filing, rebuild_bm25
    from filinglens.ingest.download import _client, download_filing, list_10ks

    ticker = ticker.upper()
    if ticker not in COMPANIES:
        raise ValueError(f"unknown ticker {ticker}; supported: {', '.join(COMPANIES)}")
    cik = COMPANIES[ticker]["cik"]
    t0 = time.perf_counter()
    with _client() as client:
        matches = [f for f in list_10ks(client, cik) if f["fiscal_year"] == fiscal_year]
        if not matches:
            raise ValueError(f"no 10-K found on EDGAR for {ticker} fiscal year {fiscal_year}")
        f = matches[0]
        path = RAW / f"{ticker}_FY{fiscal_year}.htm"
        download_filing(client, cik, f["accession"], f["primary_doc"], path)
    entry = {"ticker": ticker, "cik": cik, "file": path.name, **f}
    manifest_path = RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    manifest = [m for m in manifest if m["file"] != path.name] + [entry]
    manifest_path.write_text(json.dumps(manifest, indent=2))
    stats = index_filing(entry)
    stats["bm25_chunks"] = rebuild_bm25()
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    return stats


# ------------------------------------------------------------------ queue backends
_local_jobs: dict[str, dict] = {}
_local_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")


def _run_local(job_id: str, ticker: str, fiscal_year: int) -> None:
    with _local_lock:
        _local_jobs[job_id]["status"] = "started"
    try:
        result = ingest(ticker, fiscal_year)
        from filinglens import tools
        from filinglens.retrieval.search import reset_caches
        reset_caches()
        tools.reset()
        update = {"status": "finished", "result": result}
    except Exception as e:  # noqa: BLE001 - reported through the job status endpoint
        update = {"status": "failed", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
    with _local_lock:
        _local_jobs[job_id].update(update, ended_at=time.time())


def _queue():
    from redis import Redis
    from rq import Queue
    return Queue("ingest", connection=Redis.from_url(REDIS_URL), default_timeout=900)


def enqueue_ingest(ticker: str, fiscal_year: int) -> str:
    if REDIS_URL:
        return _queue().enqueue(ingest, ticker, fiscal_year, result_ttl=86400, failure_ttl=86400).id
    job_id = uuid.uuid4().hex
    with _local_lock:
        _local_jobs[job_id] = {"id": job_id, "status": "queued", "ticker": ticker.upper(),
                               "fiscal_year": fiscal_year, "enqueued_at": time.time()}
    _executor.submit(_run_local, job_id, ticker, fiscal_year)
    return job_id


def job_status(job_id: str) -> dict | None:
    if REDIS_URL:
        from rq.exceptions import NoSuchJobError
        from rq.job import Job
        try:
            job = Job.fetch(job_id, connection=_queue().connection)
        except NoSuchJobError:
            return None
        status = job.get_status()
        out = {"id": job_id, "status": str(getattr(status, "value", status)), "args": list(job.args)}
        if out["status"] == "finished":
            out["result"] = job.return_value()
        if out["status"] == "failed":
            out["error"] = (job.exc_info or "")[-1500:]
        return out
    with _local_lock:
        job = _local_jobs.get(job_id)
        return dict(job) if job else None

"""Retrieval building blocks: query parsing, dense search, BM25, rank fusion and reranking."""
import pickle
import re
import threading
from functools import lru_cache

from qdrant_client import models

from filinglens.config import COMPANIES, FISCAL_YEARS, INDEX, RERANK_MODEL
from filinglens.index.store import BM25_PATH, COLLECTIONS, db, qdrant, tokenize
from filinglens.llm import embed

ALIASES = {
    "AAPL": ["apple", "aapl"], "MSFT": ["microsoft", "msft"], "GOOGL": ["alphabet", "google", "googl"],
    "AMZN": ["amazon", "amzn", "aws"], "NVDA": ["nvidia", "nvda"], "META": ["meta", "facebook", "instagram", "whatsapp"],
}
YEAR_RE = re.compile(r"\b(?:fy|fiscal(?:\s+year)?\s*)?'?((?:19|20)\d{2})\b", re.I)


def parse_query(q: str) -> dict:
    """Pull company and fiscal-year filters out of a question.

    A 10-K for fiscal year Y also reports Y-1 (and often Y-2), so a question about FY2022 is
    routed to the FY2023 filing, the oldest one in the corpus."""
    low = q.lower()
    tickers = [t for t, names in ALIASES.items() if any(re.search(rf"\b{n}\b", low) for n in names)]
    years = sorted({int(y) for y in YEAR_RE.findall(q)})
    filing_years = sorted({y for y in years if y in FISCAL_YEARS} | ({2023} if 2022 in years else set()))
    return {"tickers": tickers, "years": years, "filing_years": filing_years,
            "out_of_corpus_years": [y for y in years if y not in FISCAL_YEARS and y != 2022]}


def _filter(tickers: list[str], years: list[int]) -> models.Filter | None:
    must = []
    if tickers:
        must.append(models.FieldCondition(key="ticker", match=models.MatchAny(any=tickers)))
    if years:
        must.append(models.FieldCondition(key="fiscal_year", match=models.MatchAny(any=years)))
    return models.Filter(must=must) if must else None


def dense(query: str, strategy: str, k: int, tickers=(), years=()) -> list[dict]:
    vec = embed([query])[0]
    with _search_lock:  # embedded Qdrant and the ONNX reranker are not thread-safe
        res = qdrant().query_points(COLLECTIONS[strategy], query=vec, limit=k,
                                    query_filter=_filter(list(tickers), list(years)), with_payload=True)
    return [{**p.payload, "score": p.score} for p in res.points]


_search_lock = threading.RLock()


@lru_cache(maxsize=1)
def _bm25():
    with open(BM25_PATH, "rb") as fh:
        obj = pickle.load(fh)
    con = db(read_only=True)
    meta = {r[0]: {"chunk_id": r[0], "doc_id": r[1], "ticker": r[2], "fiscal_year": r[3], "item": r[4],
                   "page": r[5], "kind": r[6], "table_id": r[7], "text": r[8]}
            for r in con.execute("SELECT chunk_id, doc_id, ticker, fiscal_year, item, page, kind, table_id, text "
                                 "FROM chunks WHERE strategy='table_aware'").fetchall()}
    con.close()
    return obj["ids"], obj["bm25"], meta


def reset_caches() -> None:
    """Called after a new filing is indexed so BM25 is reloaded."""
    _bm25.cache_clear()


def keyword(query: str, k: int, tickers=(), years=()) -> list[dict]:
    ids, bm25, meta = _bm25()
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(ids)), key=lambda i: -scores[i])
    out = []
    for i in order:
        m = meta[ids[i]]
        if tickers and m["ticker"] not in tickers:
            continue
        if years and m["fiscal_year"] not in years:
            continue
        out.append({**m, "score": float(scores[i])})
        if len(out) >= k:
            break
    return out


def rrf(*lists: list[dict], k: int = 60) -> list[dict]:
    """Reciprocal rank fusion: score = sum(1 / (k + rank)). Robust to different score scales."""
    fused: dict[str, dict] = {}
    for lst in lists:
        for rank, d in enumerate(lst):
            e = fused.setdefault(d["chunk_id"], {**d, "rrf": 0.0})
            e["rrf"] += 1.0 / (k + rank + 1)
    return sorted(fused.values(), key=lambda d: -d["rrf"])


@lru_cache(maxsize=1)
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(RERANK_MODEL, cache_dir=str(INDEX / "models"))


def rerank(query: str, docs: list[dict], top: int) -> list[dict]:
    if not docs:
        return []
    with _search_lock:
        scores = list(_reranker().rerank(query, [d["text"][:2000] for d in docs]))
    for d, s in zip(docs, scores):
        d["rerank"] = float(s)
    return sorted(docs, key=lambda d: -d["rerank"])[:top]


def hybrid(query: str, k: int = 6, tickers=(), years=(), use_bm25=True, use_rerank=True, use_filters=True,
           candidates: int = 20) -> list[dict]:
    """Table-aware retrieval: metadata filters + dense + BM25, fused with RRF, then reranked.
    Each switch exists so the ablation study can turn one component off at a time."""
    t, y = (tickers, years) if use_filters else ((), ())
    lists = [dense(query, "table_aware", candidates, t, y)]
    if use_bm25:
        lists.append(keyword(query, candidates, t, y))
    fused = rrf(*lists)[:candidates]
    return rerank(query, fused, k) if use_rerank else fused[:k]


def companies_named(q: str) -> list[str]:
    return [COMPANIES[t]["name"] for t in parse_query(q)["tickers"]]

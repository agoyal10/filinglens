"""OpenAI client helpers: embeddings with a persistent cache, and cost tracking.

Prices are USD per 1M tokens (input, output), standard tier, from
https://developers.openai.com/api/docs/pricing (checked Dec 2026); update them here if they change. Costs in eval reports are computed from real token counts.
"""
import hashlib
import os
import threading

import duckdb
from openai import OpenAI

from filinglens.config import EMBED_CACHE_PATH, EMBED_MODEL

PRICES = {
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.5": (5.00, 30.00),
    "gpt-5.4": (2.50, 15.00),
    "text-embedding-3-small": (0.02, 0.0),
}

_client: OpenAI | None = None
_lock = threading.RLock()


def client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), max_retries=5, timeout=120)
    return _client


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


class EmbeddingCache:
    """sha256(model + text) -> vector, stored in DuckDB so re-indexing costs nothing."""

    def __init__(self, path=EMBED_CACHE_PATH):
        self.con = duckdb.connect(str(path))
        self.con.execute("CREATE TABLE IF NOT EXISTS cache (k VARCHAR PRIMARY KEY, v FLOAT[])")

    def embed(self, texts: list[str], model: str = EMBED_MODEL, batch: int = 256) -> list[list[float]]:
        keys = [hashlib.sha256(f"{model}\x00{t}".encode()).hexdigest() for t in texts]
        found = {}
        for i in range(0, len(keys), 1000):
            part = keys[i:i + 1000]
            with _lock:
                rows = self.con.execute("SELECT k, v FROM cache WHERE k IN (SELECT unnest(?))", [part]).fetchall()
            found.update(dict(rows))
        missing = [i for i, k in enumerate(keys) if k not in found]
        for s in range(0, len(missing), batch):
            idx = missing[s:s + batch]
            resp = client().embeddings.create(model=model, input=[texts[i][:30000] for i in idx])
            with _lock:
                for i, d in zip(idx, resp.data):
                    found[keys[i]] = d.embedding
                    self.con.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", [keys[i], d.embedding])
        return [found[k] for k in keys]


_cache: EmbeddingCache | None = None


def embed(texts: list[str]) -> list[list[float]]:
    global _cache
    with _lock:
        if _cache is None:
            _cache = EmbeddingCache()
    return _cache.embed(texts)


class Usage:
    """Accumulates tokens and cost across every model call made for one question."""

    def __init__(self):
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost += cost_usd(model, input_tokens, output_tokens)

    def as_dict(self) -> dict:
        return {"llm_calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost, 6)}


def structured(model: str, instructions: str, prompt: str, schema, usage: Usage | None = None, effort: str = "low"):
    """One structured-output call; the response is validated against a Pydantic schema."""
    r = client().responses.parse(model=model, instructions=instructions, input=prompt,
                                 text_format=schema, reasoning={"effort": effort})
    if usage is not None:
        usage.add(model, r.usage.input_tokens, r.usage.output_tokens)
    return r.output_parsed

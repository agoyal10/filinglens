"""The three stores behind retrieval, and incremental (per-filing) indexing.

- Qdrant (embedded, on disk): dense vectors for both chunk sets, filterable by company/year.
- BM25 (rank_bm25): keyword index over table-aware chunks, for exact line-item names.
- DuckDB: typed table rows for read-only SQL, plus chunk texts.

Indexing works one filing at a time: index_filing() deletes that filing's old data from every
store and inserts the new data, so adding a filing never rebuilds the whole index.

Run:  uv run python -m filinglens.index.store        (index every filing in the manifest)
"""
import json
import pickle
import re
import threading
import time

import duckdb
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from filinglens.config import INDEX, QDRANT_URL, RAW
from filinglens.ingest.chunking import table_aware_chunks, vanilla_chunks
from filinglens.ingest.parse import iter_blocks, table_rows
from filinglens.llm import embed
from filinglens.schemas import Chunk, TableRow

COLLECTIONS = {"vanilla": "chunks_vanilla", "table_aware": "chunks_table_aware"}
DIM = 1536
DB_PATH = INDEX / "filinglens.duckdb"
BM25_PATH = INDEX / "bm25.pkl"
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.\-']*")
_lock = threading.Lock()
_qdrant: QdrantClient | None = None


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        # Embedded mode takes an exclusive file lock, so it only works with one process.
        # With QDRANT_URL set (docker-compose), the API and the ingestion worker share a server.
        _qdrant = QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(path=str(INDEX / "qdrant"))
        for name in COLLECTIONS.values():
            if not _qdrant.collection_exists(name):
                _qdrant.create_collection(name, vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE))
    return _qdrant


def db(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    for attempt in range(20):  # another process (the ingestion worker) may hold the write lock briefly
        try:
            con = duckdb.connect(str(DB_PATH), read_only=read_only)
            break
        except duckdb.IOException:
            if attempt == 19:
                raise
            time.sleep(0.5)
    if not read_only:
        con.execute("""CREATE TABLE IF NOT EXISTS table_rows (
            doc_id VARCHAR, ticker VARCHAR, fiscal_year INTEGER, table_id VARCHAR, page INTEGER, item VARCHAR,
            table_title VARCHAR, section VARCHAR, line_item VARCHAR, "column" VARCHAR, period_year INTEGER,
            value DOUBLE, unit VARCHAR, raw VARCHAR)""")
        con.execute("""CREATE TABLE IF NOT EXISTS chunks (
            chunk_id VARCHAR PRIMARY KEY, strategy VARCHAR, doc_id VARCHAR, ticker VARCHAR, fiscal_year INTEGER,
            item VARCHAR, page INTEGER, kind VARCHAR, table_id VARCHAR, text VARCHAR)""")
        con.execute("CREATE TABLE IF NOT EXISTS filings (doc_id VARCHAR PRIMARY KEY, ticker VARCHAR, fiscal_year INTEGER, file VARCHAR, report_date VARCHAR)")
    return con


def _point_id(chunk_id: str) -> int:
    import hashlib
    return int(hashlib.md5(chunk_id.encode()).hexdigest()[:15], 16)


def _upsert(collection: str, chunks: list[Chunk]) -> None:
    vectors = embed([c.text for c in chunks])
    points = [models.PointStruct(id=_point_id(c.chunk_id), vector=v, payload=c.model_dump())
              for c, v in zip(chunks, vectors)]
    for i in range(0, len(points), 256):
        qdrant().upsert(collection, points[i:i + 256])


def index_filing(entry: dict) -> dict:
    """Parse, chunk, embed and store one filing. Safe to rerun: replaces that filing's data."""
    doc_id = f"{entry['ticker']}_FY{entry['fiscal_year']}"
    blocks = iter_blocks(RAW / entry["file"], entry["ticker"], entry["fiscal_year"])
    rows: list[TableRow] = []
    context: list[str] = []
    for b in blocks:
        if b.kind == "text":
            context = (context + [b.text])[-3:]
        else:
            rows.extend(table_rows(b, context))
    a_chunks, b_chunks = vanilla_chunks(blocks), table_aware_chunks(blocks)

    with _lock:
        flt = models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])
        for name in COLLECTIONS.values():
            qdrant().delete(name, points_selector=models.FilterSelector(filter=flt))
        _upsert(COLLECTIONS["vanilla"], a_chunks)
        _upsert(COLLECTIONS["table_aware"], b_chunks)
        con = db()
        con.execute("DELETE FROM table_rows WHERE doc_id = ?", [doc_id])
        con.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])
        con.execute("DELETE FROM filings WHERE doc_id = ?", [doc_id])
        if rows:
            con.executemany("INSERT INTO table_rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            [list(r.model_dump().values()) for r in rows])
        con.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?)",
                        [[c.chunk_id, s, c.doc_id, c.ticker, c.fiscal_year, c.item, c.page, c.kind, c.table_id, c.text]
                         for s, cs in (("vanilla", a_chunks), ("table_aware", b_chunks)) for c in cs])
        con.execute("INSERT INTO filings VALUES (?,?,?,?,?)",
                    [doc_id, entry["ticker"], entry["fiscal_year"], entry["file"], entry.get("report_date")])
        con.close()
    return {"doc_id": doc_id, "rows": len(rows), "vanilla_chunks": len(a_chunks), "table_aware_chunks": len(b_chunks)}


def rebuild_bm25() -> int:
    """BM25 statistics depend on the whole corpus, so this is recomputed (in ~seconds) after indexing."""
    con = db(read_only=True)
    rows = con.execute("SELECT chunk_id, text FROM chunks WHERE strategy = 'table_aware' ORDER BY chunk_id").fetchall()
    con.close()
    ids = [r[0] for r in rows]
    bm25 = BM25Okapi([tokenize(r[1]) for r in rows])
    with open(BM25_PATH, "wb") as fh:
        pickle.dump({"ids": ids, "bm25": bm25}, fh)
    return len(ids)


def main() -> None:
    manifest = json.loads((RAW / "manifest.json").read_text())
    for entry in manifest:
        print(index_filing(entry), flush=True)
    print("bm25 chunks:", rebuild_bm25())
    con = db(read_only=True)
    print(con.execute("SELECT count(*) FROM table_rows").fetchone(), con.execute("SELECT strategy, count(*) FROM chunks GROUP BY 1").fetchall())
    con.close()
    qdrant().close()


if __name__ == "__main__":
    main()

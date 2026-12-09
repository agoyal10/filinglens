"""The agent's tools as plain Python. mcp_server.py exposes these over MCP; nothing else calls
the stores directly, so both agent implementations use exactly the same capabilities.
"""
import json
import re
import threading
from functools import lru_cache

import duckdb

from filinglens import guardrails
from filinglens.calc import evaluate
from filinglens.config import COMPANIES, FISCAL_YEARS
from filinglens.index.store import DB_PATH
from filinglens.retrieval.search import hybrid

SQL_TIMEOUT_S = 5
MAX_ROWS = 50
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|export|"
                       r"call|set|reset|checkpoint|import|vacuum|truncate|grant|read_csv|read_parquet|read_json|"
                       r"glob|getenv|current_setting)\b", re.I)

TABLE_SCHEMA = """table_rows: one numeric cell of a 10-K financial table.
  doc_id (e.g. 'AAPL_FY2024'), ticker ('AAPL','MSFT','GOOGL','AMZN','NVDA','META'),
  fiscal_year (INTEGER, year of the FILING), table_id, page, item ('7' = MD&A, '8' = statements),
  table_title, section, line_item (row label as printed, e.g. 'Total net sales', 'Net income'),
  "column" (column header as printed), period_year (INTEGER year of that column, may be NULL),
  value (DOUBLE, as printed: money is usually in millions), unit ('USD_millions','USD_thousands',
  'USD_per_share','percent','unknown'), raw (the printed text)."""

_sql_lock = threading.Lock()


@lru_cache(maxsize=1)
def _sql_con() -> duckdb.DuckDBPyConnection:
    """In-memory copy of the table rows only. External file access is switched off and the
    configuration locked, so the agent's SQL cannot reach files, other tables or settings."""
    con = duckdb.connect(":memory:")
    con.execute(f"ATTACH '{DB_PATH}' AS src (READ_ONLY)")
    con.execute("CREATE TABLE table_rows AS SELECT * FROM src.table_rows")
    con.execute("DETACH src")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def reset() -> None:
    _sql_con.cache_clear()


def search_filings(query: str, ticker: str | None = None, fiscal_year: int | None = None, k: int = 6) -> str:
    tickers = [ticker.upper()] if ticker and ticker.upper() in COMPANIES else []
    years = [fiscal_year] if fiscal_year in FISCAL_YEARS else []
    chunks = hybrid(query, min(max(k, 1), 10), tickers, years)
    out = []
    for c in chunks:
        text, injected = guardrails.strip_injections(c["text"])
        out.append({"doc_id": c["doc_id"], "page": c["page"], "table_id": c.get("table_id"), "item": c["item"],
                    "text": text[:2500], **({"warning": "instruction-like text removed"} if injected else {})})
    return json.dumps(out, ensure_ascii=False)


def query_financials(sql: str) -> str:
    s = sql.strip().rstrip(";")
    if ";" in s or not re.match(r"^\s*(select|with)\b", s, re.I) or FORBIDDEN.search(s):
        return json.dumps({"error": "Only a single read-only SELECT over table_rows is allowed."})
    con = _sql_con().cursor()
    timer = threading.Timer(SQL_TIMEOUT_S, con.interrupt)
    try:
        with _sql_lock:
            timer.start()
            cur = con.execute(f"SELECT * FROM ({s}) AS q LIMIT {MAX_ROWS + 1}")
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()
    except Exception as e:  # noqa: BLE001 - the error text goes back to the model so it can fix its SQL
        return json.dumps({"error": str(e)[:400]})
    finally:
        timer.cancel()
    return json.dumps({"columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS]],
                       "truncated": len(rows) > MAX_ROWS}, default=str)


def find_line_items(ticker: str, fiscal_year: int, keyword: str) -> str:
    """Shortcut for the most common SQL: rows whose label contains a keyword, in one filing."""
    kw = re.sub(r"[^\w\s&'-]", "", keyword)[:60]
    sql = (f"SELECT line_item, \"column\", period_year, value, unit, table_id, page, table_title FROM table_rows "
           f"WHERE ticker = '{ticker.upper()[:6]}' AND fiscal_year = {int(fiscal_year)} "
           f"AND lower(line_item) LIKE '%{kw.lower()}%' ORDER BY page, table_id LIMIT 40")
    return query_financials(sql)


def calculate(expression: str) -> str:
    try:
        return json.dumps({"expression": expression, "result": evaluate(expression)})
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": str(e)})

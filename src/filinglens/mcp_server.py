"""FilingLens MCP server: exposes the tools over the Model Context Protocol (Streamable HTTP).

The per-question tool budget is enforced here, in the tool layer, not in the prompt: each
agent run sends an X-Run-Id header, and after MAX_TOOL_CALLS calls every tool answers with a
"budget exhausted" message instead of doing work.

Run standalone:  uv run python -m filinglens.mcp_server     (serves http://127.0.0.1:8765/mcp)
Any MCP client (the Agents SDK, LangGraph, Claude Desktop, MCP Inspector) can connect to it.
"""
import socket
import threading
import time
from collections import defaultdict

import uvicorn
from mcp.server.mcpserver import Context, MCPServer

from filinglens import guardrails, tools
from filinglens.config import MAX_TOOL_CALLS, MCP_PORT

mcp = MCPServer(name="filinglens", instructions="Search and query SEC 10-K filings for 6 large US tech companies, FY2023-FY2025.")

_budget: dict[str, int] = defaultdict(int)
_budget_lock = threading.Lock()
BUDGET_MSG = ("TOOL BUDGET EXHAUSTED: no more tool calls are allowed for this question. "
              "Answer now with the evidence you already have and mark anything missing as not found.")


def _spend(ctx: Context | None) -> bool:
    """Count one tool call against this run's budget. Returns False when the budget is used up."""
    run_id = "default"
    try:
        req = ctx.request_context.request if ctx else None
        if req is not None:
            run_id = req.headers.get("x-run-id", "default")
    except Exception:  # noqa: BLE001
        pass
    if run_id == "default":
        return True  # interactive clients without a run id are not budgeted
    with _budget_lock:
        _budget[run_id] += 1
        return _budget[run_id] <= MAX_TOOL_CALLS


def _clean(out: str) -> str:
    """Every tool result passes the injection filter before the model sees it (defence in depth:
    table row labels and SQL results are document text too)."""
    return guardrails.strip_injections(out)[0]


def calls_used(run_id: str) -> int:
    return _budget.get(run_id, 0)


@mcp.tool()
def search_filings(query: str, ticker: str | None = None, fiscal_year: int | None = None, k: int = 6,
                   ctx: Context = None) -> str:
    """Hybrid search (keywords + meaning) over 10-K text and tables. Use for narrative questions,
    or to find which table and page holds a figure. ticker: AAPL, MSFT, GOOGL, AMZN, NVDA or META.
    fiscal_year: the filing's fiscal year (2023-2025); a filing also reports the prior year.
    Returns JSON passages with doc_id, page and table_id to cite."""
    if not _spend(ctx):
        return BUDGET_MSG
    return _clean(tools.search_filings(query, ticker, fiscal_year, k))


@mcp.tool()
def query_financials(sql: str, ctx: Context = None) -> str:
    """Run ONE read-only SQL SELECT (DuckDB dialect) over the table `table_rows`, max 50 rows.
    """ + tools.TABLE_SCHEMA + """
    Tip: filter by ticker and fiscal_year, use lower(line_item) LIKE '%net income%', and check
    period_year to pick the right column. Values are as printed (usually USD millions)."""
    if not _spend(ctx):
        return BUDGET_MSG
    return _clean(tools.query_financials(sql))


@mcp.tool()
def find_line_items(ticker: str, fiscal_year: int, keyword: str, ctx: Context = None) -> str:
    """Find table rows in one filing whose row label contains `keyword` (e.g. 'net income',
    'total net sales', 'research and development'). Returns value, unit, period_year, page, table_id."""
    if not _spend(ctx):
        return BUDGET_MSG
    return _clean(tools.find_line_items(ticker, fiscal_year, keyword))


@mcp.tool()
def calculate(expression: str, ctx: Context = None) -> str:
    """Evaluate arithmetic exactly, e.g. '(130497 - 60922) / 60922 * 100'. Always use this tool
    for percentages, ratios and differences instead of doing maths yourself."""
    if not _spend(ctx):
        return BUDGET_MSG
    return tools.calculate(expression)


def app():
    return mcp.streamable_http_app(stateless_http=True, json_response=True)


_started: dict[int, str] = {}


def serve_in_background(port: int = MCP_PORT) -> str:
    """Start the MCP server on a background thread (used by the API and the eval harness, so the
    agent and the RAG pipelines share one process and one embedded index)."""
    if port in _started:
        return _started[port]
    config = uvicorn.Config(app(), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.1)
    _started[port] = f"http://127.0.0.1:{port}/mcp"
    return _started[port]


if __name__ == "__main__":
    uvicorn.run(app(), host="127.0.0.1", port=8765)

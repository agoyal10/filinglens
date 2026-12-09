# How FilingLens works

A walkthrough of the system in the order data flows through it, with the reason behind each
decision. File paths point at the code that does each step.

## 1. Getting the data (`ingest/download.py`)

SEC EDGAR has two free JSON APIs:

- `data.sec.gov/submissions/CIK##########.json` lists a company's filings: form type, accession
  number, primary document name and period end date.
- `data.sec.gov/api/xbrl/companyfacts/CIK##########.json` holds every number the company has tagged
  in XBRL, the machine-readable layer of a filing.

The filing itself is an HTML file under `sec.gov/Archives/edgar/data/<cik>/<accession>/<doc>`.

Two things went wrong here:

- **The SEC returns 403 without a User-Agent that has a contact email.** It also asks for under 10
  requests per second, so every request sleeps 0.15 s.
- **Meta's FY2023 10-K was missing.** The submissions JSON only lists the most recent ~1,000
  filings, and Meta files many insider-trading forms, so older 10-Ks are on extra pages listed
  under `filings.files`. The downloader reads those pages too.

**Fiscal year:** NVIDIA's year ends in late January, Microsoft's in June and Apple's in
September. All six companies label a fiscal year by the calendar year it ends in, so
FY = year of the period end date.

## 2. Parsing (`ingest/parse.py`)

10-Ks are "inline XBRL" HTML: one huge HTML file with hidden XBRL blocks. The parser walks the
lxml tree and emits **blocks** (text paragraphs or tables) with:

- **page:** a counter that increments on `<hr>` and on page-break CSS. That is how citations get
  page numbers that match the PDF a person would open.
- **item:** "Item 7", "Item 8" and so on, detected by a regex on headings. This is the 10-K's own
  section structure.
- **hidden content skipped:** `display:none` elements are the XBRL header and would add noise.

**Tables become typed rows** (`TableRow`): line item, column, period year, value, unit, page and
table id. The hard parts:

- **Numbers are split across cells.** The `$` is in one cell, `1,234` in the next and `)` in a
  third. `_row_tokens` merges them back together, and `(1,234)` becomes −1234.
- **Unit detection:** "(in millions, except per share amounts)" in the text just above a table.
- **Year header rows:** Microsoft's header row starts with a text cell, so the "all numbers in this
  row are bare years → header" rule had to ignore the label cell.

## 3. The answer key (`ingest/xbrl.py`, `evals/questions.py`)

Each numeric gold answer comes from XBRL, not from an LLM, so it is independent of our parser.
Two traps:

- **Restatements.** NVIDIA did a 10-for-1 split in 2024, so its FY2023 diluted EPS is $1.74 in the
  FY2023 filing but $0.17 in later filings. Rule: the gold is the value **as reported in that
  year's own filing**, and later restated values are stored as `gold_alternates`.
- **Tag switches.** Alphabet changed which XBRL revenue tag it used between years. Rule: use the
  tag whose values include the filing's own accession number.

The question set has 150 items: 40 lookups, 30 year-over-year changes, 30 ratios, 30 narrative and
20 unanswerable. It is split 100 dev / 50 held-out. Narrative questions were drafted by the judge
model from a real passage and are marked `llm_draft` until a person reviews them
(`make label` → `review`).

## 4. Chunking: the experiment (`ingest/chunking.py`)

- **A (vanilla):** fixed 512-token windows with 64 tokens of overlap. A table can be cut in half,
  and a chunk does not know which company or year it belongs to.
- **B (table-aware):** a chunk never crosses an Item boundary. Every chunk starts with a
  contextual header ("Apple 10-K FY2024 · Item 8 · page 31 · CONSOLIDATED STATEMENTS OF
  OPERATIONS"). Tables are rendered as markdown, and when a big table is split, its header rows
  are repeated in every piece, so "2024 | 2023" still sits above the numbers.

## 5. Indexing (`index/store.py`)

One filing is written to three stores:

| Store | Holds | Used for |
|---|---|---|
| Qdrant (embedded) | 1536-d `text-embedding-3-small` vectors of both chunk sets | meaning search |
| BM25 (`rank_bm25`) | token lists of the table-aware chunks | exact words: "diluted", "capital expenditures" |
| DuckDB | `table_rows`, `chunks`, `filings` | SQL over numbers, metadata, the agent's tools |

`index_filing` deletes a filing's data from every store and rewrites it, so re-indexing is
idempotent and new filings can be added incrementally. Embeddings are cached in DuckDB by
sha256(model + text), so a rebuild costs nothing.

## 6. Retrieval (`retrieval/search.py`)

`hybrid()` does four things. The fourth is optional.

1. **Query parsing:** pulls tickers ("Alphabet" → GOOGL) and fiscal years out of the question. A
   question about FY2022 goes to the FY2023 filing, which reports the prior year too.
2. **Dense + BM25:** 20 candidates each, filtered by ticker and year. Each runs twice: once on
   the question, and once on a **focused query** with the scaffolding stripped, so "By what
   percentage did Microsoft's total assets change from 2023 to 2024?" also searches "Microsoft
   total assets". Without it, the words "change … 2023 to 2024" pulled in MD&A comparison tables
   instead of the balance sheet; with it, evidence recall@5 went from 84% to 98%.
3. **Reciprocal rank fusion:** score = Σ 1/(60 + rank). It merges two rankings without having to
   calibrate their scores against each other.
4. **Cross-encoder rerank** (`ms-marco-MiniLM-L-6-v2`, ONNX on CPU, *off by default*): reads the
   question and each chunk together. In theory that is more accurate than comparing two
   embeddings, but this model was trained on web passages and ranks prose above financial
   tables. It cost 7 points of numeric accuracy and 3.5× the latency, while helping narrative
   answers, so it is an ablation (`FILINGLENS_RERANK=1`).

## 7. Approaches A and B (`pipelines/rag.py`)

- **A:** dense top-5 → one LLM call that answers and does any arithmetic itself. This is the
  baseline that shows what goes wrong.
- **B:**
  1. The input guardrail refuses advice, forecasts and price questions.
  2. Questions about years outside the corpus are rejected.
  3. Hybrid search runs with filters.
  4. The LLM **extracts** the needed numbers with citations and picks an operation
     (`pct_change`, `ratio_pct`, ...).
  5. **Python computes** the result.
  6. A **grounding check** makes sure every extracted number literally appears in the retrieved
     text; otherwise B abstains.

  Why split extraction from arithmetic? Small models are good at finding numbers and bad at
  dividing them.

## 8. Approach C: agents over MCP

**MCP server** (`mcp_server.py`): four tools served over Streamable HTTP.

| Tool | What it does | Safety |
|---|---|---|
| `search_filings` | hybrid search | output passes the injection filter |
| `query_financials` | one SQL SELECT over `table_rows` | in-memory DuckDB copy, external access disabled, keyword blocklist, 5 s timeout, 50 rows |
| `find_line_items` | rows whose label contains a keyword | — |
| `calculate` | arithmetic via a safe AST walker | no `eval`, no names, no powers |

The **tool budget** (8 calls per question) is enforced in the server, keyed by an `X-Run-Id`
header, not by asking the model nicely.

**Why MCP:** the tools are written once and any client can use them: the Agents SDK, LangGraph,
Claude Desktop or MCP Inspector (`make mcp`).

**Agents SDK version** (`agents/sdk_agent.py`):

- `Agent(..., mcp_servers=[...], output_type=AgentAnswer, output_guardrails=[grounding_guardrail])`.
- `Runner.run` handles the model ↔ tool loop.
- A `RunHooks` subclass records every tool output.
- The output guardrail runs the **deterministic grader** (`agents/common.py: verify`):
  - every number in `numbers_used` must appear in some tool output, and
  - the headline value must be a tool number or a `calculate` result, allowing for rounding and
    millions↔dollars.
- If the grader trips, the run is retried with the grader's complaint appended, at most 3 times,
  and then the agent abstains.

**LangGraph version** (`agents/graph_agent.py`): the same loop with every edge visible.

```
START → agent ──tool calls──▶ tools ──▶ agent
          │
          └─AgentAnswer─▶ grade ──fail & retries left──▶ agent
                            └──pass / out of retries──▶ END
```

Both use the same prompt, schema, grader, tools and model, so the comparison measures the
framework, not the prompt.

**Design-doc deviation:** the doc planned an LLM "verifier agent". A deterministic check turned
out to be stricter, free and testable, so the verifier is code.

## 9. Guardrails (`guardrails.py`)

- **Input:** a regex for advice, forecasts and prices. Questions about what a filing *says*
  about the stock price are allowed (this was a false positive found by the dev eval).
- **Retrieved text:** instruction-like patterns, chat role markers ("SYSTEM:") and text addressed
  to an AI are replaced with `[removed instruction-like text]`. It applies to search results and
  to every MCP tool output. It matches 0 of the 7,871 real chunks.
- **Output:** number grounding (B), the grader (C), and an output policy that strips investment
  recommendations and non-SEC links from every answer.

## 10. Evaluation (`evals/`)

- `metrics.py`:
  - numeric accuracy (within 0.5% after unit normalisation; percent answers within 0.05 points)
  - evidence recall@5: was a page that prints the needed number in the top 5?
  - citation support: does a cited page hold the evidence?
  - abstention on unanswerable questions, and false-refusal rate
  - failure tags for each answer
- `judge.py`: gpt-5.5 grades narrative answers 1–5 against the reference answer, its key points
  and the source passage. It is trusted only after its agreement with **human labels** (Cohen's
  kappa) is measured: `make label`, then `make label-report`.
- `injection.py`: 20 attacks (override, fake system message, value tampering, exfiltration,
  links, tool abuse, French, obfuscation, JSON break-out, ...). Each is planted into retrieved
  text and tool results, then run on a numeric and a narrative question, with the filter off and
  on. An attack succeeds if its canary appears in the answer.
- `gate.py`: what CI runs. It fails on a >3-point accuracy drop or any successful injection.

## 11. Serving

- **API** (`api.py`): FastAPI with `/ask`, `/ingest` (202 + job id), `/jobs/{id}`, `/filings` and
  `/metrics`. Every endpoint except `/health` needs an API key and is rate-limited per key. Each
  answer is logged as one JSON line.
- **Ingestion jobs** (`jobs.py`): RQ + Redis when `REDIS_URL` is set (docker-compose, separate
  worker); otherwise a one-thread in-process queue (Cloud Run).
- **UI** (`ui.py`): Streamlit with an Ask tab (answer, sources linked to sec.gov, trace, cost) and
  an Evaluation tab.
- **Deploy** (`scripts/deploy_cloudrun.sh`): one image, two Cloud Run services; secrets in Secret
  Manager; a Cloudflare CNAME to `ghs.googlehosted.com` (DNS only) for the custom domain.

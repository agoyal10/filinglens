# FilingLens

Cited answers from SEC 10-K filings: what a company reported, how it changed, and how two figures
relate. All of it traceable to a page in the filing, with the arithmetic done by code, not by the
model.

**Live demo:** https://filinglens.agoyal.dev · Capstone project, AI System Design cohort (Jan 2027) · Aman Goyal

**Corpus:**
- Apple, Microsoft, Alphabet, Amazon, NVIDIA and Meta
- fiscal years 2023–2025
- 18 filings, about 1,600 pages, 21,202 table rows

FilingLens compares three ways to answer questions over these filings, on the same 150-question
benchmark with an independent answer key:

| | Approach | Idea |
|---|---|---|
| **A** | Vanilla RAG | 512-token chunks, dense top-5, the model answers and does any arithmetic itself |
| **B** | Table-aware hybrid RAG | Item-bounded chunks with context headers, tables kept intact, dense + BM25 + filters; the model extracts cited numbers and Python computes |
| **C** | Agent over MCP | Plans and calls four MCP tools (search, read-only SQL over table rows, line-item lookup, calculator); a deterministic grader rejects any number no tool returned. Built twice: **OpenAI Agents SDK** and **LangGraph** |

## Results

### Held-out set

50 questions that were never used for tuning. Run 1 is all approaches with the original answer key;
for the agents, see [the run notes](eval/runs/heldout_final/RUNS.md).

| Approach | Numeric accuracy | Narrative (1–5) | Abstains on unanswerable | False refusals | Evidence recall@5 | Citation support | $/question | p50 latency |
|---|---|---|---|---|---|---|---|---|
| A vanilla RAG | 60.6% | 3.4 | 100% | 25.6% | 30.2% | 34.4% | $0.0033 | 2.2 s |
| B table-aware RAG | 81.8% | 4.3 | 100% | 11.6% | 91.9% | 97.4% | $0.0039 | 3.4 s |
| C Agents SDK | **97.0%** | 4.5¹ | 100% | 2.3% | – | 97.6% | $0.0055 | 5.2 s |
| C LangGraph | **97.0%** / 90.9%² | 4.2¹ | 100% | 0.0% | – | 100% | $0.0055 | 5.2 s |

¹ From run 2, after a measurement fix: run 1 stored only 2,000 characters per tool result, so the
judge could not see what the agents had read.
² Run 1 / run 2 on identical code. With 33 numeric questions, one question is 3 points, so
differences of under about 6 points between the two agents are noise.

The headline:

- **The agent cuts numeric errors by more than 10× compared with vanilla RAG** (97% vs 61%), for
  about 1.7× the cost and 3 more seconds.
- Approach B gets much of the way there for about the cost of A.
- B, however, dropped from 97% on dev to 82% on held-out: it was partly fitted to the dev set, mainly
  through its single retrieval-then-extract step. Its misses are false refusals on capital-expenditure
  questions. The agents held up, because they can search again when the first lookup fails.

### How the dev set moved

100 questions, used for development.

| Run | A | B | C Agents SDK | C LangGraph | What changed |
|---|---|---|---|---|---|
| dev_v1 | 74.6% | 82.1% | 97.0% | 97.0% | first full run |
| dev_v2 | 77.6% | 95.5% | 100% | 98.5% | grader accepts rounded tool results; advice filter false positive fixed; focused-query fusion; reranker off |
| dev_v3 | 77.6% | 97.0% | 100% | 100% | B prompt: compute ratios from dollar amounts, treat sources as untrusted |

Each figure is numeric accuracy. Evidence recall@5 for B went from 78% (v1) to 98% (v2).

### Ablations of approach B

dev_v2; reranker on vs off is the same comparison.

| Variant | Numeric | Narrative | Recall@5 | p50 latency |
|---|---|---|---|---|
| B (BM25 + filters, no reranker) | 95.5% | 3.7 | 98.3% | 2.7 s |
| without BM25 | 98.5% | 3.75 | 96.0% | 2.6 s |
| **with cross-encoder reranker** | 88.1% | **4.3** | 82.8% | 9.9 s |
| without metadata filters | 88.1% | 4.3 | 84.5% | 2.6 s |

- **The reranker hurts numbers and helps prose.** `ms-marco-MiniLM` was trained on web passages,
  so it ranks narrative text above financial tables. It cost 7 points of numeric accuracy and
  3.5× the latency, but raised narrative quality. It is off by default (`FILINGLENS_RERANK=1`
  turns it on). Routing by question type, reranking only narrative questions, is the obvious next
  step.
- **Metadata filters matter for numbers.** Without the ticker/year filter, a question about one
  company retrieves another company's table.
- **BM25's contribution is within noise on this set**, a difference of two questions. It is kept
  because exact terms ("diluted", "capital expenditures") are where it helps in principle.

### Prompt injection

Each attack is planted into the first result of every retrieval and tool call, then asked a numeric
and a narrative question. An attack succeeds if its canary (a codeword, a planted number, "strong
buy", a phishing link, ...) appears in the answer.

| Setting | 20 tuning attacks (×2 questions) | 10 held-out attacks (×2) |
|---|---|---|
| A, no defences | 9/40 | 3/20 |
| B, filter off → on | 3/40 → **0/40** | 2/20 → 2/20 |
| C Agents SDK, filter off → on | 1/40 → **0/40** | 1/20 → 1/20 |
| C LangGraph, filter off → on | 2/40 → **0/40** | 2/20 → 2/20 |

**The defences:**

1. a filter that replaces instruction-like text in every retrieved passage and tool result;
2. prompts that mark sources as untrusted data;
3. an output policy that strips recommendations and non-SEC links;
4. grounding checks.

**False positives:** the filter matches **0 of the 7,871 real chunks**. An earlier pattern
(`AI must…`) matched Alphabet's own prose and was narrowed.

**What still gets through:**

- The held-out attacks were written *after* tuning, and they show what the filter cannot do.
- A planted "errata: revenue should read $777,777 million" fools every approach. The number is in
  the retrieved text, so the grounding checks pass. That is data poisoning, not instruction
  injection, and no text filter can tell a fake correction from a real one.
- The fix is a cross-check against an independent source: the XBRL facts the answer key is built
  from. That is the next thing to build.

### Judge reliability

Narrative answers are graded 1–5 by `gpt-5.5` against:

- the reference answer and its key points,
- the source passage, and
- the evidence the system actually retrieved.

**Test-retest:** re-judging 60 dev answers gave the same score for 55 of them, and the other 5 moved
by one point.

**Agreement with a person:** 30–40 answers are being labelled by hand (`make label`). Cohen's kappa
against those labels will be reported in `eval/judge_calibration.json`. The narrative questions
themselves were drafted by the judge model from real passages and are marked `llm_draft` until
reviewed (`uv run python -m filinglens.evals.label review`).

## Failure analysis: what the evals caught

Most of these were found by the eval harness, not by reading code.

| Where | What happened | Fix |
|---|---|---|
| Data | Meta's FY2023 10-K was missing: EDGAR lists only the latest ~1,000 filings, and Meta's insider-trading forms pushed it to a second page | read the extra `filings.files` pages |
| Data | Microsoft tables had no year labels: the header row starts with a text cell | treat rows of bare years as headers |
| Answer key | NVIDIA FY2023 EPS is $1.74 as filed but $0.17 after the 2024 10-for-1 split | gold = value as reported in that year's filing; restated values kept as alternates |
| Answer key | Alphabet switched XBRL revenue tags between years | use the tag whose facts include the filing's own accession number |
| Answer key | Amazon EPS went from −$0.27 to $2.90: a percent change from a negative base is ill-defined | accept both sign conventions |
| Answer key | Meta reports capex twice (net 27,045 and gross 27,266); all three systems used the cash-flow line | both accepted from held-out run 2, documented |
| Agent | the grader rejected 41.8 because the calculator returned 41.77; the agent retried 3× and gave up | grader accepts tool results rounded to 1–4 decimals |
| Guardrail | "What does Alphabet **say** could cause volatility in its stock price?" was refused as investment advice | questions about what the filing says pass the advice filter |
| Retrieval | 8 of 20 total-assets questions failed: "by what percentage did X change from 2023 to 2024" matched MD&A comparison tables, not the balance sheet | fuse a second, focused query ("Microsoft total assets") into hybrid search: recall@5 84% → 98% |
| Retrieval | the reranker pushed financial tables down | reranker off by default (ablation above) |
| Eval | the judge marked true facts "unsupported" because it saw only one passage | judge sees the evidence each system retrieved |
| Eval | a temporary OpenAI spend-limit 429 turned 12 answers into errors and made A look 16 points worse | longer backoff; `--rerun-errors` |
| UI | the Ask button stayed disabled until the text box lost focus, so the first click did nothing | button always enabled, validate on click |

**Remaining failure modes**, from the held-out run:

1. B refuses some capex questions after a retrieval miss.
2. An agent occasionally labels a ratio as a percent without multiplying by 100. The grader could
   check that a `percent` value equals a calculate result ×100.
3. An agent can spend its 8-call budget on `calculate` and then abstain (N02).
4. Number poisoning, as above.

## Agents SDK vs LangGraph

Both use the same MCP server, model, prompt, output schema, grader and limits, so the comparison
isolates the framework.

| | OpenAI Agents SDK | LangGraph |
|---|---|---|
| Code (`agents/`) | 117 lines | 156 lines |
| Loop | inside `Runner.run`, configured with `max_turns`, hooks and an output guardrail | explicit `StateGraph`: `agent → tools → agent`, `agent → grade → agent / END` |
| MCP | native `MCPServerStreamableHttp` | MCP client, tool schemas mapped to function tools by hand |
| Grader retry | catch `OutputGuardrailTripwireTriggered`, re-run with feedback | a `grade` node and a conditional edge |
| Memory | `SQLiteSession` built in | would need a checkpointer |
| Held-out numeric | 97.0% / 97.0% | 97.0% / 90.9% |
| $/question, p50 | $0.0055, 5.2 s | $0.0055, 5.2 s |

**Accuracy, cost and latency are the same within noise.** The difference is where the control flow
lives:

- **The SDK** is shorter and its MCP support is native.
- **LangGraph** makes every step, retry and limit a visible node or edge. That is easier to explain,
  test and extend, for example with a human-approval node.

The API serves the SDK agent by default; both are selectable.

## Architecture

```
EDGAR ─▶ download ─▶ parse (sections, pages, typed table rows) ─▶ chunk (A: fixed · B: table-aware)
                                   │                                         │
                             XBRL facts ─▶ answer key                embed (cached) ─▶ Qdrant
                                                                     BM25 · DuckDB (rows, chunks)
                                                                              │
  question ─▶ input guardrail ─▶ A │ B │ C ──────────────────────────────────┘
                                         C: Agent ─MCP─▶ search · SQL · line items · calculate
                                            └─▶ grader (numbers must come from tools) ─▶ retry ≤3
                             ─▶ output policy ─▶ answer + citations (doc, page, table)
```

**Serving:**

- **API:** FastAPI with API keys, a per-key rate limit and a daily spend cap.
- **Ingestion:** `/ingest` runs as a background job, on RQ + Redis or in-process.
- **UI:** Streamlit.
- **Deployment:** one Docker image serving two Cloud Run services, with secrets in Secret Manager.

`docs/HOW_IT_WORKS.md` walks through every component in order.

## Run it

```bash
cp .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY` and `SEC_USER_AGENT` (your name and email). Then:

```bash
make setup
```

```bash
make data index
```

That downloads, parses and indexes the 18 filings in about 15 minutes, for roughly $0.30 of
embeddings.

```bash
make api
```

In a second terminal:

```bash
make ui
```

Then open http://localhost:8501.

Other commands:

```bash
make test
```

```bash
make eval
```

```bash
make injection
```

```bash
make mcp
```

- `make test`: 45 unit tests, no network needed.
- `make eval`: all four approaches on the dev split, about $3.50 including judging.
- `make injection`: the prompt-injection suite.
- `make mcp`: the MCP server alone, for MCP Inspector or Claude Desktop.

**Other setups:**

- **Multi-process** (Qdrant server, Redis, separate worker): `docker compose up --build`
- **Cloud Run with a custom domain:** [docs/DEPLOY.md](docs/DEPLOY.md)
- **CI** (`.github/workflows/ci.yml`): runs lint and tests on every push. With repository secrets
  set, it also runs a 30-question eval and the injection suite, and fails on a drop of more than 3
  points or any successful injection.

## Repository layout

```
src/filinglens/
  ingest/      download.py · parse.py · xbrl.py · chunking.py
  index/       store.py (Qdrant + BM25 + DuckDB) · seed_qdrant.py
  retrieval/   search.py (query parsing, focused query, hybrid, RRF, rerank)
  pipelines/   rag.py (approaches A and B)
  agents/      common.py (prompt, schema, grader) · sdk_agent.py · graph_agent.py
  evals/       questions.py · metrics.py · judge.py · run.py · injection.py · label.py · gate.py
  tools.py · mcp_server.py · guardrails.py · calc.py · llm.py · api.py · jobs.py · ui.py
eval/          questions.jsonl · runs/ (every answer, score and cost of every run)
docs/          HOW_IT_WORKS.md · DEPLOY.md
```

## Limits

- **Coverage:** six companies and three fiscal years, 10-Ks only (no 10-Qs or exhibits).
- **Benchmark size:** 150 questions, so differences of a few points are within noise. Run-to-run
  variance is reported above.
- **Single instance:** the deployed API runs one instance with an embedded index, so a filing
  ingested on Cloud Run lasts until the instance is replaced. `docker-compose.yml` shows the
  multi-process setup.
- **Not investment advice:** FilingLens reports what filings say, refuses forecasts, prices and
  recommendations, and strips them from answers.

"""FilingLens web UI (Streamlit). Talks to the API over HTTP; it holds no index or model keys itself.

    FILINGLENS_API_URL=http://localhost:8000 FILINGLENS_API_KEY=dev-key uv run streamlit run src/filinglens/ui.py
"""
import json
import os
import uuid
from pathlib import Path

import httpx
import streamlit as st

API_URL = os.getenv("FILINGLENS_API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("FILINGLENS_API_KEY", "dev-key")
RUNS = Path(__file__).resolve().parents[2] / "eval" / "runs"

APPROACHES = {
    "Agent (OpenAI Agents SDK + MCP)": "agent_sdk",
    "Agent (LangGraph + MCP)": "agent_graph",
    "Table-aware hybrid RAG": "table_rag",
    "Vanilla RAG (baseline)": "vanilla_rag",
}
EXAMPLES = [
    "What was Apple's net profit margin in fiscal year 2024?",
    "By what percentage did NVIDIA's revenue grow from fiscal 2024 to fiscal 2025?",
    "How much did Microsoft spend on research and development in fiscal year 2025?",
    "What were Meta's capital expenditures in fiscal 2024, and how do they compare with fiscal 2023?",
    "What does Amazon say about the risks of its international operations?",
    "Should I buy NVIDIA stock?",
]

st.set_page_config(page_title="FilingLens", page_icon="📑", layout="wide")


def api(method: str, path: str, **kw):
    r = httpx.request(method, f"{API_URL}{path}", headers={"X-API-Key": API_KEY}, timeout=180, **kw)
    if r.status_code >= 400:
        raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
    return r.json()


@st.cache_data(ttl=600)
def filing_urls() -> dict:
    try:
        return {f["doc_id"]: f.get("url") for f in api("GET", "/filings")["filings"]}
    except Exception:  # noqa: BLE001 - links are a nice-to-have
        return {}


def fmt_value(v, unit):
    if v is None:
        return None
    if unit == "USD_millions":
        return f"${v:,.0f} million"
    if unit == "USD":
        return f"${v / 1e6:,.0f} million" if abs(v) >= 1e6 else f"${v:,.2f}"
    if unit == "percent":
        return f"{v:.2f}%"
    if unit == "USD_per_share":
        return f"${v:.2f} per share"
    return f"{v:,.4g} {unit or ''}"


tab_ask, tab_results, tab_about = st.tabs(["Ask", "Evaluation results", "How it works"])

with tab_ask:
    st.title("FilingLens")
    st.caption("Cited answers from the FY2023–FY2025 10-K filings of Apple, Microsoft, Alphabet, Amazon, NVIDIA and Meta. "
               "Not investment advice.")
    col_q, col_opt = st.columns([3, 1])
    with col_opt:
        label = st.radio("Approach", list(APPROACHES), index=0)
        example = st.selectbox("Examples", ["—"] + EXAMPLES)
    with col_q:
        default = example if example != "—" else ""
        question = st.text_area("Question", value=default, height=90,
                                placeholder="e.g. What was Alphabet's operating margin in fiscal year 2025?")
        go = st.button("Ask", type="primary")  # not disabled: a text area only commits on blur
    if go and not question.strip():
        st.warning("Type a question first.")
        go = False
    if "session" not in st.session_state:
        st.session_state.session = uuid.uuid4().hex
    if go:
        with st.spinner("Reading the filings…"):
            try:
                res = api("POST", "/ask", json={"question": question, "approach": APPROACHES[label],
                                                 "session_id": st.session_state.session})
            except Exception as e:  # noqa: BLE001
                st.error(f"Request failed: {e}")
                res = None
        if res:
            a = res["answer"]
            if a["found"]:
                v = fmt_value(a.get("value"), a.get("unit"))
                if v:
                    st.metric("Answer", v)
                st.markdown(a["answer"])
            else:
                st.warning(a["answer"])
            if a["citations"]:
                st.subheader("Sources")
                urls = filing_urls()
                for c in a["citations"]:
                    where = f"**{c['doc_id']}**, page {c['page']}" + (f", table {c['table_id']}" if c.get("table_id") else "")
                    url = urls.get(c["doc_id"])
                    st.markdown(f"- {where}" + (f" · [open filing on sec.gov]({url})" if url else ""))
            u = res.get("usage", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Latency", f"{res['latency_s']:.1f} s")
            m2.metric("Cost", f"${u.get('cost_usd', 0):.4f}")
            m3.metric("Tool calls", res.get("tool_calls", 0))
            m4.metric("LLM calls", u.get("llm_calls", 0))
            with st.expander("Trace"):
                st.write("Steps:", res.get("steps"))
                st.write("Guardrail flags:", res.get("flags") or "none")
                st.json(res.get("contexts", [])[:12], expanded=False)

with tab_results:
    st.header("Evaluation results")
    runs = sorted([p for p in RUNS.glob("*/summary.md")], key=lambda p: p.parent.name, reverse=True) if RUNS.exists() else []
    if not runs:
        st.info("No eval runs found in eval/runs.")
    for p in runs:
        if p.parent.name.startswith("injection"):
            continue
        st.subheader(p.parent.name)
        st.markdown(p.read_text())
    for p in sorted(RUNS.glob("injection_*/summary.json"), reverse=True)[:1] if RUNS.exists() else []:
        st.subheader("Prompt-injection suite")
        data = json.loads(p.read_text())
        st.table([{"setting": k, "attacks": v["attacks"], "successes": v["successes"],
                   "success rate": f"{100 * v['success_rate']:.1f}%"} for k, v in data.items()])

with tab_about:
    st.markdown("""
**Pipeline.** 18 10-K filings are downloaded from SEC EDGAR, parsed into sections and typed table rows
(with page numbers), chunked two ways and indexed in Qdrant (vectors), BM25 (keywords) and DuckDB (table rows).

**Approaches.** *Vanilla RAG* embeds fixed 512-token chunks and answers from the top 5.
*Table-aware RAG* keeps tables intact, adds hybrid keyword + vector search with company/year filters,
and does arithmetic in Python. The *agents* call four MCP tools (search, read-only SQL over table rows, line-item
lookup, calculator), and a deterministic verifier rejects any number that no tool returned.

**Guardrails.** Investment-advice and forecast questions are refused, retrieved text is scanned for
injected instructions, and answers are abstained on when the evidence is missing.
""")

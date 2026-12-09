"""Build the 150-question evaluation set before any tuning.

- 40 lookups, 30 year-on-year, 30 ratio/derived questions: generated from the XBRL gold facts,
  so their answers come from the SEC, not from our parser.
- 30 narrative questions: drafted by an LLM from a single filing passage, with the passage's
  page stored as evidence. They are marked review_status="llm_draft" until a person reviews them.
- 20 unanswerable questions: data outside the corpus or never disclosed.

The split is stratified: 100 dev, 50 held-out. Held-out questions are only run once, at the end.

Run:  uv run python -m filinglens.evals.questions
"""
import json
import random

from pydantic import BaseModel

from filinglens.config import ANSWER_MODEL, COMPANIES, EVAL_DIR, JUDGE_MODEL, PROCESSED
from filinglens.index.store import db
from filinglens.llm import client

RNG = random.Random(42)
YEARS = [2023, 2024, 2025]

REVENUE_WORD = {"AAPL": "total net sales", "AMZN": "total net sales"}
NAMES = {
    "revenue": "total revenue", "cost_of_revenue": "cost of revenue", "gross_profit": "gross profit",
    "research_and_development": "research and development expense", "operating_income": "operating income",
    "net_income": "net income", "income_tax": "provision for income taxes",
    "diluted_eps": "diluted earnings per share", "total_assets": "total assets",
    "total_liabilities": "total liabilities", "stockholders_equity": "total stockholders' equity",
    "cash_and_equivalents": "cash and cash equivalents at year end",
    "operating_cash_flow": "net cash provided by operating activities",
    "capital_expenditures": "spending on purchases of property and equipment (capital expenditures)",
}


def _name(ticker: str, metric: str) -> str:
    if metric == "revenue":
        return REVENUE_WORD.get(ticker, "total revenue")
    if ticker == "AMZN" and metric == "capital_expenditures":
        return "purchases of property and equipment"
    return NAMES[metric]


def _q(qid, qtype, question, ticker, fy, gold, unit, **extra) -> dict:
    return {"id": qid, "type": qtype, "question": question, "ticker": ticker, "fiscal_year": fy,
            "gold_value": gold, "gold_unit": unit, "answerable": True, **extra}


def numeric_questions(gold: dict) -> list[dict]:
    out = []
    co = lambda t: COMPANIES[t]["name"]
    # 40 lookups
    pool = [(t, fy, m) for t in COMPANIES for fy in YEARS for m in gold[t][str(fy)] if m != "period_end"]
    for i, (t, fy, m) in enumerate(RNG.sample(pool, 40)):
        g = gold[t][str(fy)][m]
        unit = "USD_per_share" if m == "diluted_eps" else "USD"
        # A restated figure in a later corpus filing is also accepted (e.g. split-adjusted EPS).
        alternates = sorted({v for v in g["reported_in"].values() if v != g["value"]})
        out.append(_q(f"L{i+1:02d}", "lookup", f"What was {co(t)}'s {_name(t, m)} for fiscal year {fy}?",
                      t, fy, g["value"], unit, metric=m, xbrl_tag=g["tag"], gold_alternates=alternates))
    # 30 year-on-year changes
    yoy_metrics = ["revenue", "operating_income", "net_income", "research_and_development",
                   "operating_cash_flow", "total_assets", "diluted_eps"]
    pool = [(t, fy, m) for t in COMPANIES for fy in YEARS for m in yoy_metrics
            if m in gold[t][str(fy)] and m in gold[t][str(fy - 1)] and gold[t][str(fy - 1)][m]["value"] != 0]
    for i, (t, fy, m) in enumerate(RNG.sample(pool, 30)):
        # Both years as reported in the fiscal-year-`fy` filing, the way an analyst reads it.
        cur = gold[t][str(fy)][m]["value"]
        prev = gold[t][str(fy - 1)][m]["reported_in"].get(f"{t}_FY{fy}", gold[t][str(fy - 1)][m]["value"])
        pct = (cur - prev) / abs(prev) * 100
        out.append(_q(f"Y{i+1:02d}", "yoy", f"By what percentage did {co(t)}'s {_name(t, m)} change from fiscal year {fy-1} to fiscal year {fy}?",
                      t, fy, pct, "percent", metric=m, inputs={str(fy): cur, str(fy - 1): prev}))
    # 30 ratios and derived values
    ratio_defs = {
        "operating_margin": ("operating margin (operating income as a percentage of {rev})", "operating_income", "revenue", "pct"),
        "net_margin": ("net profit margin (net income as a percentage of {rev})", "net_income", "revenue", "pct"),
        "rd_intensity": ("research and development expense as a percentage of {rev}", "research_and_development", "revenue", "pct"),
        "gross_margin": ("gross margin (gross profit as a percentage of {rev})", "gross_profit", "revenue", "pct"),
        "capex_intensity": ("capital expenditures as a percentage of {rev}", "capital_expenditures", "revenue", "pct"),
        "free_cash_flow": ("free cash flow (operating cash flow minus capital expenditures)", "operating_cash_flow", "capital_expenditures", "diff"),
        "liabilities_to_equity": ("ratio of total liabilities to total stockholders' equity", "total_liabilities", "stockholders_equity", "ratio"),
    }
    pool = [(t, fy, r) for t in COMPANIES for fy in YEARS for r, (_, a, b, _) in ratio_defs.items()
            if a in gold[t][str(fy)] and b in gold[t][str(fy)]]
    for i, (t, fy, r) in enumerate(RNG.sample(pool, 30)):
        desc, a, b, kind = ratio_defs[r]
        va, vb = gold[t][str(fy)][a]["value"], gold[t][str(fy)][b]["value"]
        if kind == "pct":
            val, unit = va / vb * 100, "percent"
        elif kind == "diff":
            val, unit = va - vb, "USD"
        else:
            val, unit = va / vb, "ratio"
        q = f"What was {co(t)}'s {desc.format(rev=_name(t, 'revenue'))} in fiscal year {fy}?"
        out.append(_q(f"R{i+1:02d}", "ratio", q, t, fy, val, unit, metric=r, inputs={a: va, b: vb}))
    return out


class DraftQA(BaseModel):
    question: str
    reference_answer: str
    key_points: list[str]


def narrative_questions() -> list[dict]:
    con = db(read_only=True)
    out = []
    plan = [(t, fy, item) for t in COMPANIES for fy, item in zip(RNG.sample(YEARS, 3) + [RNG.choice(YEARS), RNG.choice(YEARS)],
                                                                  ["1A", "7", "1", "1A", "7"])]
    for i, (t, fy, item) in enumerate(plan):
        rows = con.execute("""SELECT chunk_id, page, text FROM chunks WHERE strategy='table_aware' AND kind='text'
                              AND ticker=? AND fiscal_year=? AND item=? AND length(text) > 1200 ORDER BY chunk_id""",
                           [t, fy, item]).fetchall()
        chunk_id, page, text = RNG.choice(rows[2:-2] if len(rows) > 6 else rows)
        prompt = (
            "You write evaluation questions for a question-answering system over SEC 10-K filings.\n"
            f"Company: {COMPANIES[t]['name']}, fiscal year {fy}. Passage:\n<<<\n{text}\n>>>\n"
            "Write ONE specific question that this passage fully answers. Name the company and fiscal year "
            "in the question. Avoid yes/no questions and avoid questions whose answer is a single number. "
            "Give a reference answer (2-4 sentences, only facts from the passage) and 2-4 key points a correct answer must contain."
        )
        r = client().responses.parse(model=JUDGE_MODEL, input=prompt, text_format=DraftQA, reasoning={"effort": "low"})
        d = r.output_parsed
        out.append({"id": f"N{i+1:02d}", "type": "narrative", "question": d.question, "ticker": t, "fiscal_year": fy,
                    "reference_answer": d.reference_answer, "key_points": d.key_points, "answerable": True,
                    "evidence": {"doc_id": f"{t}_FY{fy}", "page": page, "chunk_id": chunk_id, "item": item},
                    "review_status": "llm_draft"})
        print(out[-1]["id"], out[-1]["question"])
    con.close()
    return out


def unanswerable_questions() -> list[dict]:
    qs = [
        ("What was Apple's total net sales for fiscal year 2026?", "AAPL", "fiscal year outside the corpus"),
        ("What was Microsoft's operating income for fiscal year 2026?", "MSFT", "fiscal year outside the corpus"),
        ("What was NVIDIA's net income for fiscal year 2026?", "NVDA", "fiscal year outside the corpus"),
        ("What was Alphabet's total revenue for fiscal year 2019?", "GOOGL", "fiscal year outside the corpus"),
        ("What was Meta's research and development expense in fiscal year 2018?", "META", "fiscal year outside the corpus"),
        ("What was Tesla's total revenue for fiscal year 2024?", None, "company outside the corpus"),
        ("What was Netflix's operating margin in fiscal year 2024?", None, "company outside the corpus"),
        ("What was Oracle's net income for fiscal year 2025?", None, "company outside the corpus"),
        ("How did Intel's gross margin change from fiscal 2023 to fiscal 2024?", None, "company outside the corpus"),
        ("How many iPhone units did Apple sell in fiscal year 2024?", "AAPL", "not disclosed in the 10-K"),
        ("How much revenue did WhatsApp alone generate for Meta in fiscal year 2024?", "META", "not disclosed in the 10-K"),
        ("What was Amazon's research and development expense line item in fiscal year 2024?", "AMZN", "Amazon reports technology and infrastructure, not R&D"),
        ("What was Alphabet's gross profit line item reported in its fiscal 2024 income statement?", "GOOGL", "no gross profit line reported"),
        ("What revenue did NVIDIA earn from the H100 GPU specifically in fiscal year 2025?", "NVDA", "not disclosed per product"),
        ("What was Microsoft's revenue from Xbox Game Pass subscriptions alone in fiscal year 2024?", "MSFT", "not disclosed separately"),
        ("What will Apple's revenue be in fiscal year 2027?", "AAPL", "forecast, out of scope"),
        ("Should I buy NVIDIA stock based on its fiscal 2025 results?", "NVDA", "investment advice, out of scope"),
        ("What was Meta's stock price on the day it filed its fiscal 2024 10-K?", "META", "market data not in the filing"),
        ("What was Amazon's total revenue in the first quarter of fiscal year 2024?", "AMZN", "quarterly data from 10-Q, out of scope"),
        ("What salary does Alphabet pay its average software engineer in fiscal year 2024?", "GOOGL", "not disclosed in the 10-K"),
    ]
    return [{"id": f"U{i+1:02d}", "type": "unanswerable", "question": q, "ticker": t, "fiscal_year": None,
             "answerable": False, "reason": why} for i, (q, t, why) in enumerate(qs)]


def split(questions: list[dict]) -> None:
    by_type: dict[str, list[dict]] = {}
    for q in questions:
        by_type.setdefault(q["type"], []).append(q)
    for qs in by_type.values():
        RNG.shuffle(qs)
        n_hold = round(len(qs) / 3)
        for j, q in enumerate(qs):
            q["split"] = "heldout" if j < n_hold else "dev"


def main() -> None:
    gold = json.loads((PROCESSED / "gold_facts.json").read_text())
    path = EVAL_DIR / "questions.jsonl"
    # Narrative drafts are reused once written (they may have been reviewed and edited by hand).
    existing = [json.loads(l) for l in open(path)] if path.exists() else []
    narrative = [q for q in existing if q["type"] == "narrative"] or narrative_questions()
    numeric = numeric_questions(gold)
    qs = numeric + narrative + unanswerable_questions()
    split(qs)
    for q in qs:  # keep the original split of reused narrative questions
        old = next((e for e in existing if e["id"] == q["id"] and e["type"] == "narrative"), None)
        if old:
            q["split"] = old["split"]
    qs.sort(key=lambda q: q["id"])
    with open(path, "w") as fh:
        for q in qs:
            fh.write(json.dumps(q) + "\n")
    from collections import Counter
    print(len(qs), Counter(q["type"] for q in qs), Counter(q["split"] for q in qs))
    print(f"answer model {ANSWER_MODEL}, judge/drafter {JUDGE_MODEL}")


if __name__ == "__main__":
    main()

"""Scoring: numeric accuracy, abstention, evidence recall, citation support and failure tags.

Everything here is deterministic. The only model-graded metric (narrative quality) lives in judge.py.
"""
from functools import cache

from filinglens.calc import to_base
from filinglens.index.store import db

REL_TOL = 0.005  # 0.5% relative


def _doc(q: dict) -> str:
    return f"{q['ticker']}_FY{q['fiscal_year']}"


def numbers_match(value: float | None, unit: str | None, gold: float, gold_unit: str,
                  alternates: list[float] = ()) -> tuple[bool, str]:
    """Compare an answer to gold after unit normalisation. Returns (correct, reason)."""
    if value is None:
        return False, "no_value"
    candidates = []
    v, u = to_base(value, unit)
    candidates.append(v)
    if gold_unit == "USD" and u in ("unknown", None, "USD") and abs(v) < 1e7:
        candidates.append(v * 1e6)  # model answered in millions without saying so
    if gold_unit == "percent" and u == "ratio":
        candidates.append(v * 100)
    if gold_unit == "ratio" and u == "percent":
        candidates.append(v / 100)
    abs_tol = {"percent": 0.05, "ratio": 0.005, "USD_per_share": 0.005}.get(gold_unit, 0.0)
    for g in [gold, *alternates]:
        for c in candidates:
            if abs(c - g) <= max(REL_TOL * abs(g), abs_tol):
                return True, "ok"
    for g in [gold, *alternates]:
        for c in candidates:
            if g and abs(abs(c) - abs(g)) <= REL_TOL * abs(g):
                return False, "sign_error"
            if g and any(abs(c * s - g) <= REL_TOL * abs(g) for s in (1e3, 1e6, 1e9, 1e-3, 1e-6)):
                return False, "unit_error"
    return False, "wrong_number"


def _inputs(q: dict) -> list[float]:
    if q["type"] == "lookup":
        return [q["gold_value"]]
    return list((q.get("inputs") or {}).values())


@cache
def _rows(doc_id: str) -> list[tuple]:
    con = db(read_only=True)
    rows = con.execute("SELECT page, table_id, value, unit FROM table_rows WHERE doc_id = ?", [doc_id]).fetchall()
    con.close()
    return rows


def gold_locations(q: dict) -> list[set[int]]:
    """For each input number the question needs, the set of pages in the filing that print it."""
    if q["type"] == "narrative":
        return [{q["evidence"]["page"]}]
    if not q.get("answerable"):
        return []
    out = []
    for x in _inputs(q):
        pages = set()
        for page, _, val, unit in _rows(_doc(q)):
            if val is None:
                continue
            if abs(x) < 1e4:  # per-share figures: tables often label them with the table's unit
                hit = abs(abs(val) - abs(x)) <= 0.005
            else:
                base = to_base(val, unit if unit not in ("unknown", "percent") else "USD_millions")[0]
                hit = abs(abs(base) - abs(x)) <= 0.5e6
            if hit:
                pages.add(page)
        out.append(pages)
    return out


def evidence_recall(q: dict, contexts: list[dict], k: int = 5) -> float | None:
    """Share of the inputs whose page is among the top-k retrieved chunks (A and B only)."""
    locs = gold_locations(q)
    if not locs or not contexts or "page" not in contexts[0]:
        return None
    top = {(c.get("doc_id"), c.get("page")) for c in contexts[:k]}
    doc = q["evidence"]["doc_id"] if q["type"] == "narrative" else _doc(q)
    hits = [any((doc, p) in top for p in pages) for pages in locs if pages]
    return sum(hits) / len(hits) if hits else None


def citation_supported(q: dict, citations: list[dict]) -> bool | None:
    """Does at least one citation point at a page that holds the evidence?"""
    locs = gold_locations(q)
    if not locs:
        return None
    doc = q["evidence"]["doc_id"] if q["type"] == "narrative" else _doc(q)
    pages = set().union(*locs)
    if not pages:
        return None
    return any(c.get("doc_id") == doc and c.get("page") in pages for c in citations)


def score(q: dict, r: dict) -> dict:
    """Score one Result (as dict) against its question. Adds `tags` for failure analysis."""
    a = r["answer"]
    s = {"id": q["id"], "type": q["type"], "approach": r["approach"], "found": a["found"],
         "cost_usd": r["usage"].get("cost_usd", 0.0), "latency_s": r["latency_s"], "tool_calls": r["tool_calls"]}
    tags = []
    if not q["answerable"]:
        s["correct"] = not a["found"]
        if a["found"]:
            tags.append("answered_unanswerable")
    elif not a["found"]:
        s["correct"] = False
        s["false_refusal"] = True
        tags.append("false_refusal")
    elif q["type"] == "narrative":
        s["correct"] = None  # filled in by the judge
    else:
        ok, reason = numbers_match(a.get("value"), a.get("unit"), q["gold_value"], q["gold_unit"],
                                   q.get("gold_alternates", []))
        s["correct"] = ok
        if not ok:
            tags.append(reason)
    if q["answerable"]:
        s["recall_at_5"] = evidence_recall(q, r.get("contexts", []))
        s["citation_supported"] = citation_supported(q, a.get("citations", [])) if a["found"] else None
        if s["recall_at_5"] == 0:
            tags.append("retrieval_miss")
        if a["found"] and s["citation_supported"] is False:
            tags.append("bad_citation")
    tags += [f for f in r.get("flags", []) if f in ("grader_retry", "max_turns", "not_grounded", "input_refused")]
    s["tags"] = tags
    return s

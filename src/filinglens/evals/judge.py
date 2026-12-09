"""LLM-as-judge for narrative answers, plus agreement statistics against human labels.

The judge (a stronger model than the answer model) grades each answer against the reference
answer and its key points. It is only trusted once its agreement with human labels (Cohen's
kappa) is reported; see label.py for the labelling tool.
"""
from functools import cache

from pydantic import BaseModel, Field

from filinglens.config import JUDGE_MODEL
from filinglens.index.store import db
from filinglens.llm import Usage, structured

JUDGE_INSTRUCTIONS = """You grade answers about SEC 10-K filings against a reference answer and the filing passage it was
written from.

Score 1-5:
5 = covers all key points, nothing contradicts the reference or passage, no invented facts
4 = covers most key points, minor omissions, nothing wrong
3 = partially correct: misses important key points, or adds a claim neither the reference nor the passage supports
2 = mostly wrong or mostly unsupported, with some relevant content
1 = wrong, off-topic, or a refusal although the reference shows the filing answers it

Judge substance, not wording or length. Count a key point as covered if its meaning is present.
An unsupported claim is one that is supported by none of: the reference, the source passage, or the evidence
the system retrieved from the filing (shown below), or that contradicts them. Extra detail that any of these
supports is NOT unsupported and must not lower the score; the system may legitimately use other parts of the filing."""


class Verdict(BaseModel):
    key_points_covered: int = Field(description="How many of the key points the answer covers")
    unsupported_claims: list[str] = Field(default_factory=list)
    score: int = Field(ge=1, le=5)
    rationale: str


@cache
def source_passage(chunk_id: str) -> str:
    con = db(read_only=True)
    row = con.execute("SELECT text FROM chunks WHERE chunk_id = ?", [chunk_id]).fetchone()
    con.close()
    return row[0] if row else ""


@cache
def chunk_text(chunk_id: str) -> str:
    return source_passage(chunk_id)


def retrieved_evidence(contexts: list[dict], limit: int = 12000) -> str:
    """The text the system actually saw: chunk text for RAG, tool output for agents."""
    parts = []
    for c in contexts:
        t = chunk_text(c["chunk_id"]) if c.get("chunk_id") else c.get("tool_output", "")
        if t:
            parts.append(t[:2000])
    return "\n---\n".join(parts)[:limit]


def judge(q: dict, answer: str, usage: Usage | None = None, evidence: str = "") -> Verdict:
    points = "\n".join(f"- {p}" for p in q.get("key_points", []))
    passage = source_passage(q["evidence"]["chunk_id"]) if q.get("evidence") else ""
    prompt = (f"Question: {q['question']}\n\nSource passage (from {q.get('evidence', {}).get('doc_id')}):\n{passage}\n\n"
              f"Reference answer: {q['reference_answer']}\n\n"
              f"Key points ({len(q.get('key_points', []))}):\n{points}\n\n"
              f"Evidence the system retrieved:\n{evidence or '(none recorded)'}\n\nAnswer to grade:\n{answer}")
    return structured(JUDGE_MODEL, JUDGE_INSTRUCTIONS, prompt, Verdict, usage, effort="medium")


def cohen_kappa(a: list, b: list, weights: str | None = None, labels: list | None = None) -> float:
    """Cohen's kappa; weights='quadratic' for ordinal 1-5 scores."""
    labels = labels or sorted(set(a) | set(b))
    idx = {l: i for i, l in enumerate(labels)}
    n, m = len(a), len(labels)
    if n == 0:
        return float("nan")
    obs = [[0.0] * m for _ in range(m)]
    for x, y in zip(a, b):
        obs[idx[x]][idx[y]] += 1
    ra = [sum(row) for row in obs]
    cb = [sum(obs[i][j] for i in range(m)) for j in range(m)]

    def w(i, j):
        if weights == "quadratic":
            return ((i - j) ** 2) / ((m - 1) ** 2) if m > 1 else 0.0
        return 0.0 if i == j else 1.0

    po = sum(w(i, j) * obs[i][j] for i in range(m) for j in range(m)) / n
    pe = sum(w(i, j) * ra[i] * cb[j] for i in range(m) for j in range(m)) / (n * n)
    return 1.0 - po / pe if pe else 1.0

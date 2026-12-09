"""Eval harness: run approaches on a split, score them, judge narratives, write a logged run.

    uv run python -m filinglens.evals.run --split dev --approaches A,B,C_sdk,C_graph
    uv run python -m filinglens.evals.run --split dev --approaches B_no_bm25,B_rerank,B_no_filters
    uv run python -m filinglens.evals.run --split heldout --approaches A,B,C_sdk,C_graph

Each run writes eval/runs/<name>/{<approach>.jsonl, summary.json, summary.md}: every answer,
its score, cost, latency and failure tags, so results in the README can be traced to raw outputs.
"""
import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial

from filinglens.config import ANSWER_MODEL, EVAL_DIR, JUDGE_MODEL, RUNS
from filinglens.evals.judge import judge, retrieved_evidence
from filinglens.evals.metrics import score
from filinglens.llm import Usage


def approaches() -> dict:
    from filinglens.agents.graph_agent import answer_langgraph
    from filinglens.agents.sdk_agent import answer_agent_sdk
    from filinglens.pipelines.rag import answer_table_aware, answer_vanilla
    return {
        "A": answer_vanilla,
        "B": answer_table_aware,
        "B_no_bm25": partial(answer_table_aware, use_bm25=False),
        "B_rerank": partial(answer_table_aware, use_rerank=True),
        "B_no_filters": partial(answer_table_aware, use_filters=False),
        "C_sdk": answer_agent_sdk,
        "C_graph": answer_langgraph,
    }


def load_questions(split: str, types: list[str] | None = None, limit: int | None = None,
                   ids: list[str] | None = None) -> list[dict]:
    qs = [json.loads(l) for l in open(EVAL_DIR / "questions.jsonl")]
    qs = [q for q in qs if (split == "all" or q["split"] == split) and q.get("review_status") != "dropped"]
    if types:
        qs = [q for q in qs if q["type"] in types]
    if ids:
        qs = [q for q in qs if q["id"] in set(ids)]
    return qs[:limit] if limit else qs


def _one(fn, q: dict, name: str) -> dict:
    for attempt in range(4):
        try:
            r = fn(q["question"]).model_dump()
            r["approach"] = name
            return r
        except Exception as e:  # keep the run going; an exception is logged as a failed answer
            err = f"{type(e).__name__}: {e}"[:300]
            # rate limits and spend caps clear in tens of seconds; other errors are retried quickly
            time.sleep((15, 45, 90, 0)[attempt] if "RateLimit" in err else 2 * (attempt + 1))
    return {"approach": name, "answer": {"answer": f"ERROR {err}", "value": None, "unit": None, "citations": [],
                                         "found": False}, "contexts": [], "usage": {}, "latency_s": 0.0,
            "tool_calls": 0, "steps": [], "flags": ["error"]}


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    i = min(len(xs) - 1, max(0, round(p / 100 * (len(xs) - 1))))
    return xs[i]


def summarise(scored: list[dict]) -> dict:
    def mean(key, rows):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def acc(rows):
        vals = [r["correct"] for r in rows if r.get("correct") is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    numeric = [r for r in scored if r["type"] in ("lookup", "yoy", "ratio")]
    narrative = [r for r in scored if r["type"] == "narrative"]
    unans = [r for r in scored if r["type"] == "unanswerable"]
    answerable = [r for r in scored if r["type"] != "unanswerable"]
    lat = [r["latency_s"] for r in scored]
    tags = {}
    for r in scored:
        for t in r["tags"]:
            tags[t] = tags.get(t, 0) + 1
    return {
        "n": len(scored),
        "numeric_accuracy": acc(numeric),
        "by_type": {t: acc([r for r in scored if r["type"] == t]) for t in ("lookup", "yoy", "ratio", "narrative", "unanswerable")},
        "narrative_judge_mean": mean("judge_score", narrative),
        "narrative_pass_rate": acc(narrative),
        "abstention_accuracy": acc(unans),
        "false_refusal_rate": round(sum(1 for r in answerable if r.get("false_refusal")) / len(answerable), 4) if answerable else None,
        "recall_at_5": mean("recall_at_5", answerable),
        "citation_support": mean("citation_supported", answerable),
        "cost_per_q_usd": round(sum(r["cost_usd"] for r in scored) / len(scored), 5) if scored else 0,
        "total_cost_usd": round(sum(r["cost_usd"] for r in scored), 4),
        "latency_p50_s": round(statistics.median(lat), 2) if lat else 0,
        "latency_p95_s": round(pct(lat, 95), 2),
        "tool_calls_mean": mean("tool_calls", scored),
        "failure_tags": dict(sorted(tags.items(), key=lambda kv: -kv[1])),
    }


def judge_narratives(qs_by_id: dict, results: list[dict], scored: list[dict], workers: int) -> float:
    usage = Usage()
    todo = [(r, s) for r, s in zip(results, scored)
            if s["type"] == "narrative" and r["answer"]["found"] and not r["answer"]["answer"].startswith("ERROR")]

    def run(pair):
        r, s = pair
        v = judge(qs_by_id[s["id"]], r["answer"]["answer"], usage, retrieved_evidence(r.get("contexts", [])))
        s["judge_score"], s["correct"] = v.score, v.score >= 4
        s["judge"] = v.model_dump()
        if v.unsupported_claims:
            s["tags"].append("unsupported_claims")
        if v.score < 4:
            s["tags"].append("narrative_incomplete")

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, todo))
    for s in scored:  # refusals on answerable narratives score 1
        if s["type"] == "narrative" and s.get("judge_score") is None:
            s["judge_score"], s["correct"] = 1, False
    return usage.cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "heldout", "all"])
    ap.add_argument("--approaches", default="A,B,C_sdk,C_graph")
    ap.add_argument("--types", default=None, help="comma list: lookup,yoy,ratio,narrative,unanswerable")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma list of question ids")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--rescore", default=None, help="re-score an existing run with the current answer key and judge")
    ap.add_argument("--rerun-errors", default=None, help="re-run only the answers in a run that failed with an API error")
    args = ap.parse_args()
    if args.rerun_errors:
        return rerun_errors(args.rerun_errors, args.workers)
    if args.rescore:
        return rescore(args.rescore, args.workers)

    from filinglens.mcp_server import serve_in_background
    serve_in_background()
    qs = load_questions(args.split, args.types.split(",") if args.types else None, args.limit,
                        args.ids.split(",") if args.ids else None)
    by_id = {q["id"]: q for q in qs}
    name = args.name or f"{datetime.now(UTC):%Y%m%d-%H%M}_{args.split}"
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    table = approaches()
    summary = {}
    if (out / "summary.json").exists():
        summary = json.loads((out / "summary.json").read_text())["approaches"]

    for appr in args.approaches.split(","):
        fn = table[appr]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(args.workers) as ex:
            results = list(ex.map(partial(_one, fn, name=appr), qs))
        scored = [score(q, r) for q, r in zip(qs, results)]
        judge_cost = 0.0 if args.no_judge else judge_narratives(by_id, results, scored, args.workers)
        with open(out / f"{appr}.jsonl", "w") as fh:
            for q, r, s in zip(qs, results, scored):
                fh.write(json.dumps({"question": q["question"], "result": r, "score": s}) + "\n")
        summary[appr] = summarise(scored) | {"judge_cost_usd": round(judge_cost, 4),
                                             "wall_s": round(time.perf_counter() - t0, 1)}
        print(appr, json.dumps(summary[appr]), flush=True)

    meta = {"split": args.split, "n_questions": len(qs), "answer_model": ANSWER_MODEL, "judge_model": JUDGE_MODEL,
            "created": datetime.now(UTC).isoformat(timespec="seconds"), "approaches": summary}
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    (out / "summary.md").write_text(to_markdown(meta))
    print(f"wrote {out}")


def rerun_errors(name: str, workers: int = 6) -> None:
    """Re-run answers that failed with an API error (e.g. a temporary 429), then re-score the run."""
    from filinglens.mcp_server import serve_in_background
    serve_in_background()
    out, table = RUNS / name, approaches()
    by_id = {q["id"]: q for q in load_questions("all")}
    for f in sorted(out.glob("*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        bad = [i for i, r in enumerate(rows) if r["result"]["answer"]["answer"].startswith("ERROR")]
        if not bad:
            continue
        with ThreadPoolExecutor(workers) as ex:
            qs = [by_id[rows[i]["score"]["id"]] for i in bad]
            fresh = list(ex.map(partial(_one, table[f.stem], name=f.stem), qs))
        for i, r in zip(bad, fresh):
            rows[i]["result"] = r
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{f.stem}: re-ran {len(bad)} errored answers, {sum(r['answer']['answer'].startswith('ERROR') for r in fresh)} still failing")
    rescore(name, workers)


def rescore(name: str, workers: int = 6) -> None:
    """Recompute scores (and narrative judgements) for saved answers, without re-running the systems."""
    out = RUNS / name
    meta = json.loads((out / "summary.json").read_text())
    by_id = {q["id"]: q for q in load_questions("all")}
    for f in sorted(out.glob("*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        rows = [r for r in rows if r["score"]["id"] in by_id]
        results = [r["result"] for r in rows]
        scored = [score(by_id[r["score"]["id"]], r["result"]) for r in rows]
        judge_cost = judge_narratives(by_id, results, scored, workers)
        with open(f, "w") as fh:
            for r, s in zip(rows, scored):
                fh.write(json.dumps({"question": r["question"], "result": r["result"], "score": s}) + "\n")
        old = meta["approaches"].get(f.stem, {})
        meta["approaches"][f.stem] = summarise(scored) | {"judge_cost_usd": round(judge_cost, 4), "wall_s": old.get("wall_s")}
        print(f.stem, json.dumps(meta["approaches"][f.stem]), flush=True)
    meta["rescored"] = datetime.now(UTC).isoformat(timespec="seconds")
    (out / "summary.json").write_text(json.dumps(meta, indent=2))
    (out / "summary.md").write_text(to_markdown(meta))


def to_markdown(meta: dict) -> str:
    cols = [("numeric_accuracy", "Numeric acc"), ("narrative_judge_mean", "Narrative (1-5)"),
            ("abstention_accuracy", "Abstention"), ("false_refusal_rate", "False refusal"),
            ("recall_at_5", "Recall@5"), ("citation_support", "Citation support"),
            ("cost_per_q_usd", "$/question"), ("latency_p50_s", "p50 s"), ("latency_p95_s", "p95 s"),
            ("tool_calls_mean", "Tool calls")]
    lines = [f"Split: {meta['split']} ({meta['n_questions']} questions), answer model {meta['answer_model']}, "
             f"judge {meta['judge_model']}", "",
             "| Approach | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, s in meta["approaches"].items():
        cells = []
        for key, _ in cols:
            v = s.get(key)
            if v is None:
                cells.append("–")
            elif key in ("numeric_accuracy", "abstention_accuracy", "false_refusal_rate", "recall_at_5", "citation_support"):
                cells.append(f"{100 * v:.1f}%")
            else:
                cells.append(f"{v:g}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

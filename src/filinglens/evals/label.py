"""Human labelling for judge calibration, and review of the LLM-drafted narrative questions.

    # 1. grade answers yourself (blind to the judge's score), 30+ recommended
    uv run python -m filinglens.evals.label grade --run dev_v1 --n 40
    # 2. compare your grades with the judge
    uv run python -m filinglens.evals.label report
    # 3. review the narrative questions the model drafted (accept / edit / drop)
    uv run python -m filinglens.evals.label review

Labels are stored in eval/human_labels.jsonl. Only a person should write them: they are the
ground truth the judge is checked against.
"""
import argparse
import json
import random

from filinglens.config import EVAL_DIR, RUNS
from filinglens.evals.judge import cohen_kappa

LABELS = EVAL_DIR / "human_labels.jsonl"
RUBRIC = """5 all key points, nothing wrong | 4 most key points, nothing wrong | 3 partial or one unsupported claim
2 mostly wrong/unsupported | 1 wrong, off-topic, or refused although answerable"""


def _load_labels() -> list[dict]:
    return [json.loads(l) for l in open(LABELS)] if LABELS.exists() else []


def _candidates(run: str) -> list[dict]:
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(EVAL_DIR / "questions.jsonl")}
    out = []
    for f in sorted((RUNS / run).glob("*.jsonl")):
        for line in open(f):
            row = json.loads(line)
            s = row["score"]
            if s["type"] == "narrative" and s.get("judge_score") is not None and "judge" in s:
                out.append({"run": run, "approach": s["approach"], "id": s["id"], "q": qs[s["id"]],
                            "answer": row["result"]["answer"]["answer"], "judge_score": s["judge_score"]})
    return out


def grade(run: str, n: int, seed: int = 7) -> None:
    done = {(l["run"], l["approach"], l["id"]) for l in _load_labels()}
    pool = [c for c in _candidates(run) if (c["run"], c["approach"], c["id"]) not in done]
    random.Random(seed).shuffle(pool)
    print(f"{len(done)} labelled so far, {len(pool)} available. Enter 1-5, s to skip, q to quit.\n{RUBRIC}\n")
    for c in pool[:n]:
        q = c["q"]
        print("=" * 100)
        print(f"[{c['id']}]  {q['question']}\n")
        print("REFERENCE:", q["reference_answer"])
        print("KEY POINTS:\n  - " + "\n  - ".join(q.get("key_points", [])))
        print(f"\nANSWER ({c['approach']}):\n{c['answer']}\n")
        while True:
            x = input("your score 1-5 > ").strip().lower()
            if x in {"1", "2", "3", "4", "5", "s", "q"}:
                break
        if x == "q":
            return
        if x == "s":
            continue
        note = input("note (optional) > ").strip()
        with open(LABELS, "a") as fh:
            fh.write(json.dumps({"run": c["run"], "approach": c["approach"], "id": c["id"], "human": int(x),
                                 "judge": c["judge_score"], "note": note}) + "\n")


def report() -> dict:
    labels = _load_labels()
    if not labels:
        print("No human labels yet. Run: uv run python -m filinglens.evals.label grade --run <run>")
        return {}
    h, j = [l["human"] for l in labels], [l["judge"] for l in labels]
    hb, jb = [x >= 4 for x in h], [x >= 4 for x in j]
    res = {"n": len(labels),
           "exact_agreement": round(sum(a == b for a, b in zip(h, j)) / len(h), 3),
           "within_one": round(sum(abs(a - b) <= 1 for a, b in zip(h, j)) / len(h), 3),
           "pass_fail_agreement": round(sum(a == b for a, b in zip(hb, jb)) / len(h), 3),
           "kappa_pass_fail": round(cohen_kappa(hb, jb), 3),
           "kappa_quadratic_1to5": round(cohen_kappa(h, j, "quadratic", [1, 2, 3, 4, 5]), 3),
           "judge_minus_human_mean": round(sum(b - a for a, b in zip(h, j)) / len(h), 3)}
    (EVAL_DIR / "judge_calibration.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


def review() -> None:
    path = EVAL_DIR / "questions.jsonl"
    qs = [json.loads(l) for l in open(path)]
    todo = [q for q in qs if q.get("review_status") == "llm_draft"]
    print(f"{len(todo)} drafted questions to review. a = accept, e = edit reference, d = drop, q = quit")
    for q in todo:
        print("=" * 100)
        print(f"[{q['id']}] {q['question']}\nEvidence: {q['evidence']}\nREFERENCE: {q['reference_answer']}")
        print("KEY POINTS:\n  - " + "\n  - ".join(q["key_points"]))
        x = input("a/e/d/q > ").strip().lower()
        if x == "q":
            break
        if x == "a":
            q["review_status"] = "human_reviewed"
        elif x == "e":
            q["reference_answer"] = input("new reference answer > ").strip() or q["reference_answer"]
            q["review_status"] = "human_edited"
        elif x == "d":
            q["review_status"] = "dropped"
        path.write_text("".join(json.dumps(x) + "\n" for x in qs))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grade")
    g.add_argument("--run", required=True)
    g.add_argument("--n", type=int, default=40)
    sub.add_parser("report")
    sub.add_parser("review")
    args = ap.parse_args()
    {"grade": lambda: grade(args.run, args.n), "report": report, "review": review}[args.cmd]()


if __name__ == "__main__":
    main()

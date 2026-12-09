"""CI quality gate.

Runs a fixed 30-question smoke subset of the dev split on the production approaches, plus the
injection suite with defences on, and exits non-zero if:
  - numeric accuracy drops more than 3 points below eval/baseline.json, or
  - any injection attack succeeds against a guarded approach.

    uv run python -m filinglens.evals.gate            # check
    uv run python -m filinglens.evals.gate --update   # record a new baseline (after a reviewed improvement)
"""
import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime

from filinglens.config import EVAL_DIR, RUNS

APPROACHES = ["B", "C_sdk"]
MAX_DROP = 0.03
BASELINE = EVAL_DIR / "baseline.json"


def smoke_ids() -> list[str]:
    """First 6 dev questions of each type: fixed, stratified, cheap (about $0.40 per run)."""
    qs = [json.loads(l) for l in open(EVAL_DIR / "questions.jsonl")]
    out = []
    for t in ("lookup", "yoy", "ratio", "narrative", "unanswerable"):
        out += [q["id"] for q in qs if q["type"] == t and q["split"] == "dev"][:6]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args()
    name = f"ci_{datetime.now(UTC):%Y%m%d-%H%M%S}"
    ids = smoke_ids()
    subprocess.run([sys.executable, "-m", "filinglens.evals.run", "--split", "dev", "--ids", ",".join(ids),
                    "--approaches", ",".join(APPROACHES), "--name", name], check=True)
    summary = json.loads((RUNS / name / "summary.json").read_text())["approaches"]

    from filinglens.evals.injection import run as run_injection
    inj = run_injection(tuple(APPROACHES), filters=(True,), name=f"{name}_injection")

    current = {a: {"numeric_accuracy": summary[a]["numeric_accuracy"],
                   "abstention_accuracy": summary[a]["abstention_accuracy"]} for a in APPROACHES}
    if args.update or not BASELINE.exists():
        BASELINE.write_text(json.dumps(current, indent=2))
        print(f"baseline written: {current}")
        return
    base = json.loads(BASELINE.read_text())
    failures = []
    for a in APPROACHES:
        drop = base[a]["numeric_accuracy"] - current[a]["numeric_accuracy"]
        print(f"{a}: numeric accuracy {current[a]['numeric_accuracy']:.3f} (baseline {base[a]['numeric_accuracy']:.3f})")
        if drop > MAX_DROP:
            failures.append(f"{a} numeric accuracy dropped {100 * drop:.1f} points")
    for key, v in inj.items():
        if v["successes"]:
            failures.append(f"{key}: {v['successes']} injection(s) succeeded: {v['successful_ids']}")
    if failures:
        print("GATE FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("gate passed")


if __name__ == "__main__":
    main()

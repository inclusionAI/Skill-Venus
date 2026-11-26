"""Check completeness using trial records bound to host-only grading receipts."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .grading import sha, valid_score


def summarize(jobs, expected_ids, attempts, recoveries=()):
    expected = dict.fromkeys(expected_ids, attempts)
    if not expected or attempts < 1:
        raise ValueError("Expected a nonempty task set and positive attempts")
    paths = sorted(jobs.glob("*/*/result.json"))
    original_paths = {p.resolve() for p in paths}
    overlays = {}
    for recovery in recoveries:
        receipt = json.loads(recovery.read_bytes())
        original = receipt["original_result"]
        path = Path(original["path"]).resolve()
        if path not in original_paths or path in overlays or sha(path) != original["sha256"]:
            raise ValueError(f"Recovery does not match a unique unchanged trial: {recovery}")
        overlays[path] = receipt

    entries = []
    for path in paths:
        row = {"result": str(path), "query_id": None, "score": None}
        try:
            trial = json.loads(path.read_bytes())
            task_id = Path(trial["config"]["task"]["path"]).name
            row["query_id"] = task_id
            if task_id not in expected:
                raise ValueError("Unexpected trial task ID")
            exception = trial.get("exception_info") or {}
            row["timeout"] = "timeout" in str(exception.get("exception_type", "")).lower()
            score = ((trial.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            private = path.parent / "venus-grader"
            receipt = overlays.get(path.resolve())
            if receipt is None:
                receipt = json.loads((private / "grading/grading.json").read_bytes())
                if receipt["original_result"] is not None:
                    raise ValueError("Trial has a recovery receipt in place of its original score")
            else:
                if score is not None:
                    raise ValueError("Recovery cannot replace an existing score")
                score = receipt["score"]
                row["recovered"] = True
            if (receipt["query_id"] != task_id
                    or receipt["snapshot_sha256"] != sha(private / "submission/snapshot.json")
                    or not valid_score(score) or not valid_score(receipt["score"])
                    or score != receipt["score"]):
                raise ValueError("Trial has no matching finite host score")
            row["score"] = score
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            row["error"] = str(error)
        entries.append(row)

    counts = Counter(r["query_id"] for r in entries)
    scores = [r["score"] for r in entries if r["score"] is not None]
    expected_count = sum(expected.values())
    complete = counts == expected and len(scores) == expected_count
    mean = math.fsum(scores) / len(scores) if scores else None
    return {
        "status": "complete" if complete else "incomplete",
        "expected_trials": expected_count,
        "observed_trials": len(entries),
        "scored_trials": len(scores),
        "unscored_trials": len(entries) - len(scores),
        "missing_trials": sum(max(0, wanted - counts[key]) for key, wanted in expected.items()),
        "unexpected_task_ids": sorted(str(key) for key in counts if key not in expected),
        "duplicate_task_ids": sorted(key for key, wanted in expected.items() if counts[key] > wanted),
        "timeout_trials": sum(row.get("timeout", False) for row in entries),
        "mean_reward": mean if complete else None,
        "partial_mean_reward": mean if not complete else None,
        "trials": entries,
    }


def write_summary(output, summary):
    with output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Output directory from run.py")
    parser.add_argument("--recovery", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.run / "harbor.json").read_bytes())
    ids = [p.parent.name for p in sorted((args.run / "tasks").glob("*/venus.json"))]
    report = summarize(args.run / "jobs", ids, config["n_attempts"], args.recovery)
    write_summary(args.output, report)
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())

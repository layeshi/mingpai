"""Score one complete validation split category, never opening sealed items."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1] / "fixtures/bank"


def evaluate(expected, predicted):
    if "before" in expected:
        if not isinstance(predicted, dict) or set(predicted) != {"before", "after"}:
            raise ValueError("expected before/after")
        return fmean(evaluate(expected[k], predicted[k]) for k in ("before", "after"))
    if "loss" in expected:
        if not isinstance(predicted, str) or predicted not in expected["loss"]:
            raise ValueError("unknown action")
        return expected["loss"][predicted] / expected["denominator"]
    return float(expected != predicted)


def score(category, predictions):
    answers = {}
    for line in predictions:
        row = json.loads(line)
        if row["id"] in answers:
            raise ValueError("duplicate prediction")
        answers[row["id"]] = row["choice"]
    losses = []
    summary = json.loads((ROOT / "summary.json").read_text())
    key = f"validation/{category}.jsonl.gz"
    if key not in summary["files"] or category not in summary["counts"]:
        raise ValueError("unknown category")
    data = (ROOT / key).read_bytes()
    if sha256(data).hexdigest() != summary["files"][key]:
        raise ValueError("changed questions")
    for line in gzip.decompress(data).splitlines():
        row = json.loads(line)
        if row["id"] not in answers:
            raise ValueError("incomplete batch")
        losses.append(evaluate(row["answer"], answers.pop(row["id"])))
    if answers:
        raise ValueError("extra predictions")
    return dict(
        category=category,
        n=len(losses),
        optimal=losses.count(0),
        meanLoss=fmean(losses),
        worstLoss=max(losses),
        source=summary["files"][key],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("category")
    p.add_argument("predictions", type=argparse.FileType("r"))
    args = p.parse_args()
    print(json.dumps(score(args.category, args.predictions), indent=2))

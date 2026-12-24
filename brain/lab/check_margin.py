"""Check Monte Carlo precision on frozen paired scores without modifying the verdict."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from train_regional import digest, parse
from verify_regional import interval

REPLICATES = 200000


def precision(folder):
    plan = json.loads((folder / "freeze.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    rule, lineup, first, count = next(g for g in plan["groups"] if g[1] == "base")
    pair = summary[f"{rule}-{lineup}"]
    totals = []
    for mode in plan["policies"]:
        path = folder / f"{rule}-{lineup}-{mode}.tsv.gz"
        if digest(path) != pair[mode]["sha256"]:
            raise ValueError("changed score table")
        data = np.array(parse(gzip.decompress(path.read_bytes()), first, count))
        totals.append(data[:, 2].reshape(count, 4).sum(1))
    before, after = totals
    # A wall contributes (5*sum(B14) - 6*sum(B13))/20 to the target margin.
    # Repeated equal contributions can be counted with a multinomial sampler.
    margin = 5 * after - 6 * before
    values, freq = np.unique(margin, return_counts=True)
    rng = np.random.default_rng(plan["seed"])
    estimates = []
    for first_sample in range(0, REPLICATES, 1000):
        draws = rng.multinomial(
            count, freq / count, size=min(1000, REPLICATES - first_sample)
        )
        estimates.append((draws @ values) / (20 * count))
    if not np.isclose(margin.mean() / 20, pair["paired"]["margin"]):
        raise ValueError("margin mismatch")
    return {
        "rule": rule,
        "walls": count,
        "seed": plan["seed"],
        "replicates": REPLICATES,
        "margin": margin.mean() / 20,
        "supplemental_margin_ci": interval(np.concatenate(estimates)),
        "original_margin_ci": pair["paired"]["margin_ci"],
        "original_passed": pair["paired"]["passed"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(precision(args.folder), indent=2, allow_nan=False))

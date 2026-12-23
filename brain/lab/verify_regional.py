"""Fixed-sample B12 desktop evaluation. Recompute from raw tables with --audit."""

import argparse
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from train_regional import COLUMNS, WORKERS, Experiment, digest, parse, save

GROUPS = [
    ("cs", "base", 51000000, 10000),
    ("sc", "base", 52000000, 10000),
    ("cs", "mixed", 53000000, 2048),
    ("sc", "mixed", 54000000, 2048),
]
BOOTSTRAP = 5000


def interval(sample):
    return np.percentile(sample, [2.5, 97.5]).tolist()


def paired(before, after):
    # Each row has already averaged the four seats. Resample both sides together.
    rng = np.random.default_rng(12)
    walls = len(before)
    draws = []
    for start in range(0, BOOTSTRAP, 50):
        indices = rng.integers(walls, size=(min(50, BOOTSTRAP - start), walls))
        draws.append([side[indices].mean(axis=1) for side in (before, after)])
    base, new = np.concatenate(draws, axis=1)
    x, y = before.mean(), after.mean()
    margin = interval(new - 1.1 * base)
    return {
        "delta": y - x,
        "delta_ci": interval(new - base),
        "relative": y / x - 1 if x > 0 else None,
        "relative_ci": interval(new / base - 1) if base.min() > 0 else None,
        "margin": y - 1.1 * x,
        "margin_ci": margin,
        "passed": bool(x > 0 and margin[0] > 0),
    }


def summarize(out):
    report = {}
    for rule, lineup, first, count in GROUPS:
        stats, scores = {}, {}
        for name in ("B11", "train"):
            path = out / f"{rule}-{lineup}-{name}.tsv.gz"
            rows = np.asarray(parse(gzip.decompress(path.read_bytes()), first, count))
            policy = "B12" if name == "train" else name
            values = dict(zip(COLUMNS[2:-2], rows[:, 2:-2].mean(axis=0).tolist()))
            cost = values.pop("cost")
            values.update(
                loss_per_deal_in=cost / values["deal_in"]
                if values["deal_in"]
                else None,
                peak_us=int(rows[:, -2].max()),
                opponent_us=int(rows[:, -1].max()),
                records=len(rows),
                sha256=digest(path),
            )
            scores[policy] = rows[:, 2].reshape(count, 4).mean(axis=1)
            stats[policy] = values
        comp = paired(scores["B11"], scores["B12"])
        report[f"{rule}-{lineup}"] = dict(walls=count, **stats, **comp)
    report["passed"] = all(report[f"{rule}-base"]["passed"] for rule in ("cs", "sc"))
    return report


def verify(run, weights):
    plan = dict(
        run.manifest,
        weights=weights,
        groups=GROUPS,
        bootstrap=BOOTSTRAP,
        statistic="lower 2.5 percentile of B12 - 1.10 * B11 > 0 for each base group",
        mixed="one B11 in following seat and two regional::choose",
        verifier=digest(Path(__file__)),
        numpy=np.__version__,
    )
    save(run.out / "freeze.json", plan)
    with ThreadPoolExecutor(WORKERS) as pool:
        for rule, lineup, first, count in GROUPS:
            if digest(run.binary) != plan["binary"]:
                raise RuntimeError("binary changed")
            run.compare(
                pool,
                rule,
                first,
                count,
                [("B11", []), ("train", weights[rule])],
                lineup=lineup,
                archive=True,
            )
            print(rule, lineup, count, "walls complete", flush=True)
    if digest(run.binary) != plan["binary"]:
        raise RuntimeError("binary changed")
    report = summarize(run.out)
    save(run.out / "summary.json", report)
    save(run.out / "done.json", {"elapsed_s": time.monotonic() - run.start})
    print("passed", report["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if args.audit:
        if summarize(args.out) != json.loads((args.out / "summary.json").read_text()):
            raise ValueError("cannot reproduce summary")
        print("Raw pairs, file digests and summary match")
        return
    if not args.binary or not args.weights:
        parser.error("supply --binary and --weights or --audit")
    run = Experiment(args.binary, args.out)
    try:
        verify(run, json.loads(args.weights.read_text()))
    except BaseException as exc:
        save(
            run.out / "failure.json",
            {"error": repr(exc), "elapsed_s": time.monotonic() - run.start},
        )
        raise


if __name__ == "__main__":
    main()

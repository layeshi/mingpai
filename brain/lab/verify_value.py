"""Frozen B13 vs B12 paired evaluation. Use --audit to verify the raw archive."""

import argparse
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from select_value import manifest
from train_regional import COLUMNS, ROOT, WORKERS, Experiment, digest, parse, save
from verify_regional import BOOTSTRAP, interval

GROUPS = [
    ("cs", "base", 81000000, 32000),
    ("sc", "base", 82000000, 20000),
    ("cs", "mixed", 83000000, 2048),
    ("sc", "mixed", 84000000, 2048),
]
METRICS = ["net", "win", "deal_in", "cost"]
SEED = 13


def compare(before, after, *, seed=SEED, require_safer=True):
    # Sample complete walls. Identical indices for A/B, all seats and metrics.
    rng = np.random.default_rng(seed)
    size = len(before)
    data = np.ascontiguousarray(np.vstack([before.T, after.T]))
    draws = []
    for offset in range(0, BOOTSTRAP, 32):
        index = rng.integers(size, size=(min(BOOTSTRAP - offset, 32), size))
        draws.append([col[index].mean(axis=1) for col in data])
    a, b = np.split(np.concatenate(draws, axis=1), 2)
    base, new = before.mean(0), after.mean(0)
    result = {}
    for i, key in enumerate(METRICS):
        result[key] = {"delta": new[i] - base[i], "delta_ci": interval(b[i] - a[i])}
        if base[i] > 0:
            result[key].update(
                relative=new[i] / base[i] - 1,
                relative_ci=interval(b[i] / a[i] - 1) if a[i].min() > 0 else None,
            )
    margin = interval(b[0] - 1.20 * a[0])
    result.update(
        margin=new[0] - 1.20 * base[0],
        margin_ci=margin,
        passed=bool(
            base[0] > 0
            and margin[0] > 0
            and (not require_safer or result["deal_in"]["delta_ci"][1] < 0)
        ),
    )
    return result


def summarize(out, groups=GROUPS, policies=("B12", "B13"), **criteria):
    report = {}
    for rule, lineup, first, count in groups:
        walls = []
        group = {"walls": count, "first": first}
        for policy in policies:
            path = out / f"{rule}-{lineup}-{policy}.tsv.gz"
            rows = np.asarray(parse(gzip.decompress(path.read_bytes()), first, count))
            if not (
                np.isin(rows[:, 3:5], [0, 1]).all()
                and (rows[:, 5] >= 0).all()
                and ((rows[:, 5] > 0) == rows[:, 4]).all()
            ):
                raise ValueError("invalid outcome")
            stats = dict(zip(COLUMNS[2:-2], rows[:, 2:-2].mean(axis=0).tolist()))
            stats.update(
                loss_per_deal_in=stats["cost"] / stats["deal_in"]
                if stats["deal_in"]
                else None,
                peak_us=int(rows[:, -2].max()),
                opponent_us=int(rows[:, -1].max()),
                records=len(rows),
                seat_net=rows[:, 2].reshape(count, 4).mean(0).tolist(),
                sha256=digest(path),
            )
            group[policy] = stats
            walls.append(rows[:, 2:6].reshape(count, 4, 4).mean(1))
        group["paired"] = compare(*walls, **criteria)
        report[f"{rule}-{lineup}"] = group
    report["passed"] = all(
        report[f"{rule}-base"]["paired"]["passed"]
        for rule, lineup, *_ in groups
        if lineup == "base"
    )
    return report


def verify(run):
    plan = manifest(run)
    for path in ("include/b13.hpp", "lab/verify_value.py", "lab/verify_regional.py"):
        plan["sources"][path] = digest(ROOT / path)
    plan.update(
        groups=GROUPS,
        bootstrap=BOOTSTRAP,
        seed=SEED,
        numpy=np.__version__,
        treatment="compiled B13 vs compiled B12",
        mixed="following seat B11, two base",
        primary="both base groups require positive B12, lower 2.5 percentile of B13 - 1.20 B12 > 0 and upper 97.5 percentile of deal-in difference < 0",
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
                [("B12", []), ("B13", [])],
                lineup=lineup,
                archive=True,
            )
            print(rule, lineup, count, "complete", flush=True)
    if digest(run.binary) != plan["binary"]:
        raise RuntimeError("binary changed")
    report = summarize(run.out)
    save(run.out / "summary.json", report)
    save(run.out / "done.json", {"elapsed_s": time.monotonic() - run.start})
    print("passed", report["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--audit", action="store_true")
    args.add_argument("--binary", type=Path)
    opts = parser.parse_args()
    if opts.audit:
        plan = json.loads((opts.out / "freeze.json").read_text())
        if (
            plan["groups"] != list(map(list, GROUPS))
            or plan["seed"] != SEED
            or plan["bootstrap"] != BOOTSTRAP
            or plan["columns"] != COLUMNS
        ):
            raise ValueError("freeze mismatch")
        if summarize(opts.out) != json.loads((opts.out / "summary.json").read_text()):
            raise ValueError("raw tables or statistics differ")
        print("All groups, seats, raw digests and summary match")
        return
    run = Experiment(opts.binary, opts.out)
    try:
        verify(run)
    except BaseException as exc:
        save(
            run.out / "failure.json",
            {"error": repr(exc), "elapsed_s": time.monotonic() - run.start},
        )
        raise


if __name__ == "__main__":
    main()

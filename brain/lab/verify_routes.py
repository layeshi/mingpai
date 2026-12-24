"""Freeze one regional B14 comparison against B13, or audit its full tables."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from select_value import manifest
from train_regional import COLUMNS, ROOT, WORKERS, Experiment, digest, save
from verify_value import BOOTSTRAP, summarize

POLICIES = ("B13", "B14")
SEED = 14
GROUPS = {
    "cs-confirm": [("cs", "base", 99000000, 240000)],
    "sc": [("sc", "base", 94000000, 100000), ("sc", "mixed", 96000000, 2048)],
    "cs": [("cs", "base", 97000000, 100000), ("cs", "mixed", 98000000, 2048)],
    "cs-first": [("cs", "base", 93000000, 32000), ("cs", "mixed", 95000000, 2048)],
}


def report(out, groups):
    return summarize(out, groups, POLICIES, seed=SEED, require_safer=False)


def verify(run, groups):
    plan = manifest(run)
    del plan["features"]
    for path in (
        "include/b13.hpp",
        "include/b14.hpp",
        "include/forecast.hpp",
        "src/value_net.hpp",
        "src/b14.cpp",
        "src/routes.cpp",
        "src/forecast.cpp",
        "src/b14_weights.inc",
        "src/b14_forecast.inc",
        "src/b14_ahead.inc",
        "src/b14_refined.inc",
        "src/b14_rank.inc",
        "src/b14_supply.inc",
        "lab/verify_routes.py",
        "lab/verify_value.py",
        "lab/verify_regional.py",
    ):
        plan["sources"][path] = digest(ROOT / path)
    plan.update(
        groups=groups,
        bootstrap=BOOTSTRAP,
        seed=SEED,
        numpy=np.__version__,
        policies=POLICIES,
        mixed="following seat B11, two base",
        primary="base requires positive B13 and lower 2.5 percentile of B14 - 1.20 * B13 > 0",
    )
    save(run.out / "freeze.json", plan)
    with ThreadPoolExecutor(WORKERS) as pool:
        for rule, lineup, first, count in groups:
            if digest(run.binary) != plan["binary"]:
                raise RuntimeError("binary changed")
            run.compare(
                pool,
                rule,
                first,
                count,
                [(policy, []) for policy in POLICIES],
                lineup=lineup,
                archive=True,
            )
            print(rule, lineup, count, "complete", flush=True)
    if digest(run.binary) != plan["binary"]:
        raise RuntimeError("binary changed")
    result = report(run.out, groups)
    save(run.out / "summary.json", result)
    save(run.out / "done.json", {"elapsed_s": time.monotonic() - run.start})
    print("passed", result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--binary", type=Path)
    args = parser.parse_args()
    groups = GROUPS[args.group]
    if args.audit:
        plan = json.loads((args.out / "freeze.json").read_text())
        if (
            plan["groups"] != list(map(list, groups))
            or plan["policies"] != list(POLICIES)
            or plan["seed"] != SEED
            or plan["bootstrap"] != BOOTSTRAP
            or plan["columns"] != COLUMNS
        ):
            raise ValueError("freeze mismatch")
        if report(args.out, groups) != json.loads(
            (args.out / "summary.json").read_text()
        ):
            raise ValueError("raw tables or statistics differ")
        print("All groups, seats, raw digests and summary match")
    else:
        if args.group == "cs-first":
            parser.error("archived first candidate, use --audit")
        if args.group == "cs-confirm":
            original = ROOT / "evidence/b14/cs-validation/freeze.json"
            if digest(args.binary) != json.loads(original.read_text())["binary"]:
                raise ValueError("confirmation requires the frozen Changsha executable")
        run = Experiment(args.binary, args.out)
        try:
            verify(run, groups)
        except BaseException as exc:
            save(
                run.out / "failure.json",
                {"error": repr(exc), "elapsed_s": time.monotonic() - run.start},
            )
            raise

"""Independent four-seat B15 verification. Preserve every outcome, including failed gates."""

import argparse
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
from train_regional import COLUMNS, ROOT, WORKERS, Experiment, digest, parse, save

TARGETS = {"cs": [1.3292, 0.35, 0.105, 0.10], "sc": [0.9188, 0.68, 0.32, 0.25]}
METRICS = ["net", "win", "deal_in", "high", "cost", "kong", "check"]
VERSIONS = ["B13", "B14", "balance"]


def read(out, rule, group, policy, first, count):
    path = out / f"{rule}-{group}-{policy}.tsv.gz"
    a = np.asarray(parse(gzip.decompress(path.read_bytes()), first, count))
    if not np.isin(a[:, [3, 4, 6, 11]], [0, 1]).all() or (a[:, 6] > a[:, 3]).any():
        raise ValueError("invalid hand flags")
    if not ((a[:, 5] > 0) == a[:, 4]).all() or (a[:, 5] < 0).any():
        raise ValueError("invalid payments")
    if rule == "cs" and (a[:, 3] + a[:, 4] > 1).any():
        raise ValueError("inconsistent Changsha settlement")
    raw = a[:, [COLUMNS.index(k) for k in METRICS]].reshape(count, 4, -1)
    return dict(
        sha256=digest(path),
        games=len(a),
        totals=dict(zip(METRICS, raw.sum((0, 1)).tolist())),
        peak_us=int(a[:, 12:].max()),
        by_seat_net=raw[:, :, 0].mean(0).tolist(),
        **dict(zip(METRICS, raw.mean((0, 1)).tolist())),
    ), raw.mean(1)


def gates(rule, row):
    # Do not round away a missed rate or reject a score at exact equality.
    total = row["balance"]["totals"]
    n = row["balance"]["games"]
    limits = [Fraction(str(x)) * n for x in TARGETS[rule]]
    base = row["B14"]["totals"]["net"]
    guard = row["B13"]["totals"]
    return {
        "net": total["net"] >= limits[0],
        "win": total["win"] >= limits[1],
        "deal_in": total["deal_in"] <= limits[2],
        "high": total["high"] >= limits[3],
        "relative": base > 0 and 20 * total["net"] >= 23 * base,
        "defense": total["deal_in"] < guard["deal_in"]
        and total["cost"] < guard["cost"],
    }


def groups_for(first, count):
    if first < 200000000 or count < 50000 or first + count + 8192 > 1000000000:
        raise ValueError("invalid independent wall range")
    return [
        ["base", first, count],
        ["mixed", first + count, 4096],
        ["strong", first + count + 4096, 4096],
    ]


def audit(out):
    plan = json.loads((out / "freeze.json").read_text())
    rule = plan["rule"]
    if not (
        plan["targets"] == TARGETS[rule]
        and plan["columns"] == COLUMNS
        and plan["policies"] == VERSIONS
        and plan["groups"] == groups_for(*plan["groups"][0][1:])
        and plan["bootstrap"] == 5000
        and plan["seed"] == 1515
        and len(plan["weights"]) == 24
    ):
        raise ValueError("inconsistent freeze")
    result = {"freeze_sha256": digest(out / "freeze.json")}
    for group, first, count in plan["groups"]:
        data = []
        row = {}
        for policy in VERSIONS:
            stats, a = read(out, rule, group, policy, first, count)
            row[policy] = stats
            data.append(a)
        b13, b14, model = data
        rng = np.random.default_rng(1515)
        values = np.column_stack(
            (
                model,
                b14[:, 0],
                b13[:, 2],
                b13[:, 4],
                model[:, 0] - 1.15 * b14[:, 0],
                model[:, 2] - b13[:, 2],
                model[:, 4] - b13[:, 4],
            )
        )
        draws = []
        for i in range(0, 5000, 25):
            ids = rng.integers(count, size=(25, count))
            draws.append(np.array([v[ids].mean(1) for v in values.T]).T)
        samples = np.concatenate(draws)
        avg = values.mean(0)
        labels = METRICS + [
            "B14_net",
            "B13_deal_in",
            "B13_cost",
            "margin",
            "deal_in_delta",
            "cost_delta",
        ]

        def ci(x):
            return np.percentile(x, [2.5, 97.5]).tolist()

        row["intervals"] = {k: ci(samples[:, i]) for i, k in enumerate(labels)}
        if avg[7] > 0:
            row["gain"] = avg[0] / avg[7] - 1
            if (samples[:, 7] > 0).all():
                row["intervals"]["gain"] = ci(samples[:, 0] / samples[:, 7] - 1)
        if group == "base":
            result["gates"] = gates(rule, row)
            intervals = row["intervals"]
            s, w, d, h = TARGETS[rule]
            result["confidence_checks"] = {
                "net": intervals["net"][0] >= s,
                "win": intervals["win"][0] >= w,
                "deal_in": intervals["deal_in"][1] <= d,
                "high": intervals["high"][0] >= h,
                "relative": intervals["margin"][0] >= 0,
                "defense": intervals["deal_in_delta"][1] < 0
                and intervals["cost_delta"][1] < 0,
            }
        result[group] = row
    result["passed"] = all(result["gates"].values())
    return result


def run(args):
    if (
        args.rule not in TARGETS
        or args.binary is None
        or args.first is None
        or not args.weights
    ):
        raise ValueError("supply rule, binary, first wall and all 24 weights")
    groups = groups_for(args.first, args.count)
    for log in (ROOT / "evidence/b15").rglob("freeze.json"):
        for _, first, n in json.loads(log.read_text())["groups"]:
            if first < args.first + args.count + 8192 and args.first < first + n:
                raise ValueError(f"reused validation walls: {log}")
    run = Experiment(args.binary, args.out)
    plan = run.manifest
    plan.pop("features")
    plan.update(
        rule=args.rule,
        groups=groups,
        weights=args.weights,
        targets=TARGETS[args.rule],
        policies=VERSIONS,
        bootstrap=5000,
        seed=1515,
        numpy=np.__version__,
    )
    for pat in (
        "src/*",
        "include/*",
        "lab/**/*.hpp",
        "vendor/mahjong/*",
        "lab/verify_balance.py",
        "CMakeLists.txt",
    ):
        for p in ROOT.glob(pat):
            if p.is_file():
                plan["sources"][str(p.relative_to(ROOT))] = digest(p)
    save(args.out / "freeze.json", plan)
    with ThreadPoolExecutor(WORKERS) as pool:
        for group, first, count in groups:
            if digest(run.binary) != plan["binary"]:
                raise RuntimeError("binary changed")
            run.compare(
                pool,
                args.rule,
                first,
                count,
                [("B13", []), ("B14", []), ("balance", args.weights)],
                lineup=group,
                archive=True,
            )
            print(group, "done", flush=True)
    if digest(run.binary) != plan["binary"]:
        raise RuntimeError("binary changed")
    report = audit(args.out)
    save(args.out / "summary.json", report)
    save(args.out / "done.json", {"seconds": time.monotonic() - run.start})
    print(report["gates"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--weights", nargs=24, type=int)
    p.add_argument("--rule", choices=["cs", "sc"])
    p.add_argument("--first", type=int)
    p.add_argument("--count", type=int, default=50000)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.audit:
        if audit(args.out) != json.loads((args.out / "summary.json").read_text()):
            raise ValueError("summary mismatch")
        print("verified")
    else:
        run(args)

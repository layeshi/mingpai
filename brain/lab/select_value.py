"""Fixed development comparison of attack and defense settings for B13."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from train_regional import ROOT, WORKERS, Experiment, digest, save

STYLES = {
    "cs": [
        [125, 60, 110, 50, 8, -1, -3, 0, 0, 3, 8, 1],
        [135, 65, 200, 40, 10, -3, -4, 0, 0, 6, 13, 1],
        [140, 70, 235, 20, 10, -7, -4, 0, 0, 5, 18, 2],
        [145, 50, 185, 50, 7, 0, -6, 0, 0, -4, 9, 1],
        [155, 80, 170, 55, 16, -2, -4, 0, 0, 3, 8, 0],
        [175, 85, 225, 30, 8, -7, -5, 0, 0, 9, 18, 2],
        [150, 65, 180, 20, 8, -5, -4, 0, 0, 8, 20, 2],
        [135, 75, 165, 35, 10, -6, -5, 0, 0, 6, 16, 1],
    ],
    "sc": [
        [260, 10, 200, 0, 5, 12, 0, 15, 50, 23, 5, 42],
        [330, 15, 235, 10, 7, 12, 0, 10, 42, 17, 13, 30],
        [320, 15, 350, 10, 7, 12, 0, 11, 42, 18, 13, 33],
        [340, 12, 300, 10, 7, 12, 0, 10, 45, 18, 13, 33],
        [310, 10, 265, 0, 6, 12, 0, 12, 45, 20, 9, 38],
        [350, 10, 280, 5, 7, 13, 0, 12, 46, 20, 13, 38],
        [375, 10, 320, 10, 6, 12, 0, 8, 46, 21, 16, 38],
        [300, 10, 230, 0, 6, 12, 0, 10, 45, 20, 9, 38],
    ],
}
FIELDS = [
    "win",
    "self",
    "risk",
    "interrupt",
    "feed",
    "pung",
    "chow",
    "kong",
    "check",
    "ready",
    "outs",
    "keep_triplet",
]
FIRST = {"cs": 73000000, "sc": 74000000}
WALLS = 8192


def manifest(run):
    result = dict(run.manifest, features=FIELDS)
    for path in (
        "include/b12.hpp",
        "include/mcr.hpp",
        "include/regional.hpp",
        "src/suit_fit.hpp",
        "src/value.cpp",
        "include/value.hpp",
        "src/b13_weights.inc",
        "lab/select_value.py",
    ):
        result["sources"][path] = digest(ROOT / path)
    return result


def select(rows):
    base, *others = rows
    # Spend some of the estimated score improvement on fewer deal-ins, while
    # retaining a margin above the target and protecting the win rate.
    eligible = [
        r
        for r in others
        if r["net"] > 1.25 * base["net"]
        and r["deal_in"] < base["deal_in"] - 0.015
        and r["win"] > base["win"] - 0.01
    ]
    if not eligible:
        raise ValueError("no development candidate")
    return max(eligible, key=lambda r: r["net"] - 3 * r["deal_in"] + 0.5 * r["win"])


def screen(run):
    save(
        run.out / "plan.json",
        dict(manifest(run), first=FIRST, walls=WALLS, styles=STYLES),
    )
    selected = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for rule, styles in STYLES.items():
            results = run.compare(
                pool,
                rule,
                FIRST[rule],
                WALLS,
                [("B12", [])] + [("value", w) for w in styles],
            )
            save(run.out / f"{rule}.json", results)
            print(rule, results[0], flush=True)

    for rule in STYLES:
        best = select(json.loads((run.out / f"{rule}.json").read_text()))
        selected[rule] = best["weights"]
        print(rule, best, flush=True)
    save(run.out / "styles.json", selected)
    save(run.out / "done.json", {"elapsed_s": time.monotonic() - run.start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run = Experiment(args.binary, args.out)
    try:
        screen(run)
    except BaseException as exc:
        save(
            run.out / "failure.json",
            {"error": repr(exc), "elapsed_s": time.monotonic() - run.start},
        )
        raise

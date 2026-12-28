"""Train B12 from local match returns. Each generation shares walls within one rule only."""

import argparse
import gzip
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import fmean, pstdev

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "flush",
    "pairs",
    "pungs",
    "outs",
    "risk",
    "claim",
    "keepPair",
    "keepTriplet",
    "shortSuit",
    "openingPair",
    "openingTriplet",
    "openingLink",
    "gift",
]
COLUMNS = [
    "seed",
    "seat",
    "net",
    "win",
    "deal_in",
    "cost",
    "high",
    "kong",
    "check",
    "show",
    "birds",
    "multi",
    "peak_us",
    "opponent_us",
]
INITIAL = {
    "cs": [240, 150, 220, 12, 34, -8, 0, 0, 0, 0, 0, 0, 0],
    "sc": [140, 60, 85, 12, 28, 38, 42, 230, 32, 38, 100, 8, 50],
}
SIGMA = {
    "cs": [105, 85, 100, 6, 23, 25, 12, 25, 0, 0, 0, 0, 0],
    "sc": [80, 60, 65, 6, 24, 38, 30, 115, 25, 28, 60, 7, 32],
}
LOW = [0, -50, -50, 1, 0, -80, -15, -20, 0, 0, 0, 0, 0]
HIGH = [550, 400, 480, 45, 140, 150, 180, 650, 160, 180, 400, 60, 240]
WORKERS, SECONDS = 8, 3600
GENERATIONS, POPULATION, ELITES, WALLS = 7, 16, 4, 768
DEV = 2048


def save(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def parse(raw, first, count):
    rows = [list(map(int, line.split())) for line in raw.splitlines()]
    if len(rows) != count * 4 or any(
        len(row) != len(COLUMNS)
        or row[:2] != [first + i // 4, i % 4]
        or not 0 <= row[-2] < 500000
        or not 0 <= row[-1] < 500000
        for i, row in enumerate(rows)
    ):
        raise ValueError("invalid seat, wall or timing")
    return rows


class Experiment:
    def __init__(self, binary, out):
        self.binary, self.out = binary, out
        self.start = time.monotonic()
        out.mkdir(parents=True, exist_ok=False)
        self.manifest = {
            "versions": {"cs": "cs-v2", "sc": "sc-v1"},
            "workers": WORKERS,
            "seconds": SECONDS,
            "binary": digest(binary),
            "columns": COLUMNS,
            "features": FIELDS,
            "sources": {
                name: digest(ROOT / name)
                for name in (
                    "src/attack.cpp",
                    "src/regional.cpp",
                    "src/changsha.cpp",
                    "include/regional.hpp",
                    "src/learnt.cpp",
                    "src/practice.cpp",
                    "lab/regional_score.cpp",
                    "lab/train_regional.py",
                    "include/learnt.hpp",
                )
            },
        }

    def batch(self, job):
        rule, first, count, mode, lineup, weights = job
        left = self.start + SECONDS - time.monotonic()
        if left <= 0 or (self.out / "stop").exists():
            raise RuntimeError("stopped")
        cmd = [self.binary, "cs-v2" if rule == "cs" else rule, str(first), str(count), mode, lineup]
        try:
            raw = subprocess.check_output(
                cmd,
                input=" ".join(map(str, weights)).encode(),
                timeout=left,
                stderr=subprocess.PIPE,
            )
            return parse(raw, first, count)
        except Exception as exc:
            raise RuntimeError((job, str(exc), getattr(exc, "stderr", None))) from exc

    def compare(
        self, pool, rule, first, count, candidates, lineup="base", archive=False
    ):
        jobs = [
            (rule, start, min(128, first + count - start), mode, lineup, w)
            for mode, w in candidates
            for start in range(first, first + count, 128)
        ]
        batches = iter(pool.map(self.batch, jobs))
        result = []
        for mode, w in candidates:
            rows = [
                row for _ in range(first, first + count, 128) for row in next(batches)
            ]
            if archive:
                raw = "".join("\t".join(map(str, row)) + "\n" for row in rows).encode()
                (self.out / f"{rule}-{lineup}-{mode}.tsv.gz").write_bytes(
                    gzip.compress(raw, mtime=0)
                )
            result.append(
                {
                    "mode": mode,
                    "weights": w,
                    "net": fmean(r[2] for r in rows),
                    "win": fmean(r[3] for r in rows),
                    "deal_in": fmean(r[4] for r in rows),
                    "high": fmean(r[6] for r in rows),
                    "peak_us": max(r[-2] for r in rows),
                }
            )
        return result


def train(run, pool):
    seed = 122312
    save(
        run.out / "plan.json",
        dict(
            run.manifest,
            initial=INITIAL,
            sigma=SIGMA,
            minimum=LOW,
            maximum=HIGH,
            seed=seed,
            generations=GENERATIONS,
            population=POPULATION,
            elites=ELITES,
            walls=WALLS,
            dev=DEV,
            train_starts=[31000000, 32000000],
            dev_starts=[41001000, 42001000],
        ),
    )
    policies = {}
    for index, rule in enumerate(("cs", "sc")):
        rng = random.Random(seed + index)
        mean, sd = INITIAL[rule], SIGMA[rule]
        finalists = [mean]
        for g in range(GENERATIONS):
            first = 31000000 + index * 1000000 + g * WALLS
            population = [mean]
            while len(population) < POPULATION:
                weights = [
                    min(hi, max(lo, round(rng.gauss(mu, scale))))
                    for mu, scale, lo, hi in zip(mean, sd, LOW, HIGH)
                ]
                if weights not in population:
                    population.append(weights)
            results = run.compare(
                pool, rule, first, WALLS, [("train", w) for w in population]
            )
            # Cross-entropy method. Do not compare rewards across different generations' walls.
            ranked = sorted(results, key=lambda x: -x["net"])
            elite = [r["weights"] for r in ranked[:ELITES]]
            mean = [round(fmean(col)) for col in zip(*elite)]
            sd = [
                max(0.22 * base, 0.5 * old + 0.5 * pstdev(col))
                for old, base, col in zip(sd, SIGMA[rule], zip(*elite))
            ]
            save(
                run.out / f"{rule}-{g}.json",
                {
                    "first": first,
                    "candidates": results,
                    "mean": mean,
                    "sigma": sd,
                    "elapsed_s": round(time.monotonic() - run.start, 2),
                },
            )
            print(rule, g, "train", round(ranked[0]["net"], 4), mean, flush=True)
            if g in (2, 4, GENERATIONS - 1):
                finalists.extend([mean, elite[0]])
        # The starting values are a control. Select only descendants updated from match data.
        first = 41001000 + index * 1000000
        dev = run.compare(
            pool, rule, first, DEV, [("train", w) for w in finalists] + [("B11", [])]
        )
        best = max(dev[1:-1], key=lambda x: x["net"])
        policies[rule] = best["weights"]
        save(
            run.out / f"{rule}-dev.json",
            {"first": first, "candidates": dev, "best": best},
        )
        print(rule, "development", dev[-1], best, flush=True)
    save(run.out / "weights.json", policies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run = Experiment(args.binary, args.out)
    try:
        with ThreadPoolExecutor(WORKERS) as pool:
            train(run, pool)
    except BaseException as exc:
        save(
            run.out / "failure.json",
            {"error": repr(exc), "elapsed_s": time.monotonic() - run.start},
        )
        raise
    save(run.out / "done.json", {"elapsed_s": time.monotonic() - run.start})


if __name__ == "__main__":
    main()

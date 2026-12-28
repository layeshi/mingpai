"""Changsha action ranking from pairs of continuations on the same simulated table."""

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from train_regional import ROOT, SECONDS, WORKERS, digest, save
from train_value import check

FIRST, COUNT, BATCH = 85195000, 240000, 2000
HOLDOUT = 8
PENALTIES = [2, 20, 200, 2000]


def generate(binary, folder, start):
    folder.mkdir(parents=True)
    inputs = [
        "lab/choice_samples.cpp",
        "lab/train_choices.py",
        "src/b14.cpp",
        "src/value.cpp",
        "src/routes.cpp",
        "src/forecast.cpp",
        "src/b14_weights.inc",
        "src/b14_forecast.inc",
        "src/b14_refined.inc",
        "src/b14_ahead.inc",
        "src/b13_weights.inc",
        "src/regional.cpp",
        "src/changsha.cpp",
        "include/regional.hpp",
        "include/b13.hpp",
        "include/b14.hpp",
    ]
    plan = {
        "first": FIRST,
        "deals": COUNT,
        "batch": BATCH,
        "workers": WORKERS,
        "seconds": SECONDS,
        "binary": digest(binary),
        "versions": {"cs": "cs-v2", "sc": "sc-v1"},
        "sources": {p: digest(ROOT / p) for p in inputs},
    }
    save(folder / "plan.json", plan)

    def job(seed):
        path = folder / str(seed)
        subprocess.run(
            [binary, str(seed), str(BATCH), path],
            timeout=check(folder, start),
            check=True,
        )
        return path.name, digest(path)

    with ThreadPoolExecutor(WORKERS) as pool:
        files = dict(pool.map(job, range(FIRST, FIRST + COUNT, BATCH)))
    if digest(binary) != plan["binary"]:
        raise ValueError("choice generator changed")
    save(folder / "samples.json", files)


def export(weights, target):
    rows = ["{" + ", ".join(f"{v:.8e}f" for v in row) + "}" for row in weights]
    if len(rows) != len(PENALTIES) or any(len(row) != 256 for row in weights):
        raise ValueError("incorrect rank model dimensions")
    target.write_text(
        "constexpr float cfWeights[4][256]={\n" + ",\n".join(rows) + "};\n"
    )


def fit(folder, out):
    # Each observation is the difference of 255 action features and one
    # realized score difference. The fixed -1 in the final column makes
    # the quadratic form below a sum of squared prediction errors.
    hashes = json.loads((folder / "samples.json").read_text())
    gram = np.zeros((256, 256))
    rows = 0
    for first in range(FIRST, FIRST + COUNT, BATCH):
        path = folder / str(first)
        if digest(path) != hashes[path.name]:
            raise ValueError(f"sample mismatch {path}")
        data = np.fromfile(path, dtype="f").reshape(-1, 256)
        if not np.isfinite(data).all():
            raise ValueError("non-finite training features")
        gram += data.T @ data
        rows += len(data)
        if first + BATCH == FIRST + COUNT - HOLDOUT * BATCH:
            train = gram.copy()
            fit_rows = rows
    dev = gram - train
    prior = np.zeros(256)
    prior[[164, 169, 174, 179]] = [0.75, 0.15, 0.05, 0.05]
    prior[160] = 0.4
    prior[180:188] = [-1.6, -7, -0.6, -0.1, 0, -0.6, 0, 0]
    prior[189:192] = [-0.04, -0.04, 0.12]
    prior[202] = -0.02
    prior[-1] = -1.0
    # Shrink the hand-shape indicators more strongly than the existing
    # networks' outputs and estimated immediate deal-in risks.
    scale = np.full(256, 0.18)
    scale[160:180] = 1
    scale[180:182] = 3
    scale[182:188] = 1.3
    scale[188:202] = 0.3
    scale[202:218] = 0.15
    scale[231:255] = 0.45
    weights = []
    for penalty in PENALTIES:
        reg = np.diag(penalty / scale[:-1] ** 2)
        coeff = prior.copy()
        coeff[:-1] += np.linalg.solve(train[:-1, :-1] + reg, (-train @ prior)[:-1])
        weights.append(coeff)
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "rank.json",
        {
            "numpy": np.__version__,
            "train_pairs": fit_rows,
            "development_pairs": rows - fit_rows,
            "penalties": PENALTIES,
            "weights": [w.tolist() for w in weights],
            "development_mse": [
                float(w @ dev @ w / (rows - fit_rows)) for w in weights
            ],
        },
    )
    export(weights, out / "b14_rank.inc")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--binary", type=Path)
    group.add_argument("--samples", type=Path)
    group.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        export(json.loads((args.out / "rank.json").read_text())["weights"], args.export)
    elif args.samples:
        fit(args.samples, args.out)
    else:
        start = time.monotonic()
        args.out.mkdir(parents=True)
        data = args.out / "data"
        try:
            generate(args.binary, data, start)
            fit(data, args.out)
        except BaseException as e:
            save(
                args.out / "failure.json",
                {"error": repr(e), "elapsed_s": time.monotonic() - start},
            )
            raise
        save(args.out / "done.json", {"elapsed_s": time.monotonic() - start})

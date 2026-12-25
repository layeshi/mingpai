"""Cross-fit adjusted B14 suit interventions and check actual unadjusted totals."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expand import FIRST, HELD, parts
from paired_adjustment import crossfit
from samples import COLS, ROOT, check, digest, labels, load, save

SPEC = np.array(
    [
        [0.3, 1.05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.3, 1.05, 1.5, 4, -6, -0.6, 0, 1.5, 0, 0, 0, 0],
        [0.3, 1.05, 3, 5, -9, -1, 0, 2, 0, 0, 0, 0],
    ]
)
MARGIN = np.array([0.0, 0.0, 0.05])


def one(a, h, j):
    x = a[:, :288].astype("d")
    y, c = labels(a)
    y = y[:, j] - y[:, 0]
    c = c[:, j] - c[:, 0]
    fold = (a[:, 288].astype(int) + 154480000 - FIRST) * 5 // (HELD - FIRST)
    held = labels(h)[0]
    return crossfit(x, y, c, fold, h[:, :288], held[:, j] - held[:, 0])


def assess(a, p):
    y, _ = labels(a)
    q = p @ SPEC.T
    result = []
    for mode in range(4):
        for spec in range(3 if mode < 3 else 1):
            chosen = (
                q[:, mode, spec] > MARGIN[spec]
                if mode < 2
                else q[:, :, spec].min(1) > MARGIN[spec]
                if mode == 2
                else a[:, 290] == 3
            )
            j = 2 if mode in (1, 3) else 1
            changes = chosen[:, None] * (y[:, j] - y[:, 0])
            result.append(
                {
                    "mode": mode,
                    "spec": spec,
                    "groups": len(y),
                    "changed": int(chosen.sum()),
                    "counts": np.bincount(a[chosen, 290].astype(int), minlength=4)[
                        1:
                    ].tolist(),
                    "delta": changes.mean(0).tolist(),
                    "se": (changes.std(0, ddof=1) / np.sqrt(len(y))).tolist(),
                }
            )
    return result


def fit(folder):
    start = monotonic()
    check(folder, start)
    a, h = parts(load(folder))
    runs = [one(a, h, j) for j in (1, 2)]
    oof = assess(a, np.stack([r[0] for r in runs], axis=1))
    held = assess(h, np.stack([r[1] for r in runs], axis=1))
    advance = []
    for i, (r, q) in enumerate(zip(oof, held, strict=True)):
        if r["delta"][0] > 0 and q["delta"][0] > 0:
            advance.append(i)
        print(
            i,
            r["changed"],
            q["changed"],
            round(r["delta"][0], 6),
            round(q["delta"][0], 6),
            round(q["se"][0], 6),
        )
    check(folder, start)
    save(
        folder / "model.json",
        {"models": [r[2] for r in runs], "input": digest(folder / "samples.json")},
    )
    save(
        folder / "fit.json",
        {
            "columns": COLS,
            "oof": oof,
            "held": held,
            "advance": advance,
            "specs": SPEC.tolist(),
            "margins": MARGIN.tolist(),
            "seconds": monotonic() - start,
        },
    )
    print("advance", advance)


if __name__ == "__main__":
    fit(ROOT / "suit-choice")

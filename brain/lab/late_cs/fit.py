"""Compare lower-risk discards, weighting every initial decision equally."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_adjustment import crossfit
from samples import COLS, FIRST, HELD, ROOT, check, digest, labels, load, save, split

SPEC = np.array(
    [
        [0.3, 1.05, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.3, 1.05, 1.5, 4, -6, -0.6, 0, 1.5, 0, 0],
        [0.3, 1.05, 2, 8, -6, -0.6, 1, 4, 0, 0],
        [0.3, 1.05, 2, 4, -10, -1, 0, 1, 0, 0],
    ]
)


def pairs(a):
    b, n, old = split(a)
    ids = np.flatnonzero(a[:, 262])
    orig = np.repeat(old, n)[ids]
    count = np.add.reduceat(a[:, 262], b).astype(int)
    weights = 1 / np.repeat(count, count)
    assert len(weights) == len(ids) and np.isclose(weights.sum(), len(old))
    x = np.column_stack([a[orig, :256], a[ids, :256]]).astype("d")
    y = labels(a)
    control = a[:, 280:296].astype("d")
    return (
        x,
        y[ids] - y[orig],
        control[ids] - control[orig],
        weights,
        count,
        a[ids, 256].astype(int) + 154880000,
    )


def assess(y, count, pred):
    b = np.cumsum(count) - count
    result = []
    for check_risk in (False, True):
        for k, spec in enumerate(SPEC):
            gain = pred @ spec
            if check_risk:
                gain[(pred[:, 4] >= 0) | (pred[:, 5] >= 0)] = -np.inf
            best = np.maximum.reduceat(gain, b)
            index = np.minimum.reduceat(
                np.where(gain == np.repeat(best, count), np.arange(len(y)), len(y)), b
            )
            enabled = best > 0
            changes = y[index] * enabled[:, None]
            result.append(
                {
                    "mode": k,
                    "check_risk": check_risk,
                    "groups": len(count),
                    "changes": int(enabled.sum()),
                    "delta": changes.mean(0).tolist(),
                    "se": (changes.std(0, ddof=1) / np.sqrt(len(count))).tolist(),
                }
            )
    return result


def fit(folder):
    start = monotonic()
    check(folder, start)
    a = load(folder)
    cut = np.searchsorted(a[:, 256], HELD - 154880000)
    x, y, c, w, n, wall = pairs(a[:cut])
    xh, yh, _, wh, nh, hw = pairs(a[cut:])
    assert (
        FIRST <= wall.min() and wall.max() < HELD <= hw.min() and hw.max() < HELD + 8192
    )
    fold = (wall - FIRST) * 5 // (HELD - FIRST)
    oof, held, model = crossfit(x, y, c, fold, xh, yh, w, wh)
    left, right = assess(y, n, oof), assess(yh, nh, held)

    def ok(s):
        d = s["delta"]
        return d[4] < 0 and (d[0] >= 0 or d[2] >= 0)

    advance = []
    for i, (r, s) in enumerate(zip(left, right, strict=True)):
        print(
            i,
            r["changes"],
            s["changes"],
            np.round(r["delta"][:6], 5),
            np.round(s["delta"][:6], 5),
        )
        if ok(r) and ok(s):
            advance.append(i)
    check(folder, start)
    save(
        folder / "model.json",
        {"source": digest(folder / "samples.json"), "models": [model]},
    )
    save(
        folder / "fit.json",
        {
            "columns": COLS,
            "oof": left,
            "held": right,
            "specs": SPEC.tolist(),
            "advance": advance,
            "seconds": monotonic() - start,
        },
    )
    print("advance", advance)


if __name__ == "__main__":
    fit(ROOT / "latecs")

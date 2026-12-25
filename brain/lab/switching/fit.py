"""Factor the current action out of two candidate follow-up policies."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_adjustment import crossfit
from switching.samples import COLS, FIRST, HELD, ROOT, check, digest, labels, load, save

SPEC = np.array(
    [
        [0.3, 1.05, 0, 0, 0, 0, 0, 0, 0],
        [0.3, 1.05, 1.5, 4, -6, -0.6, 0, 1.5, 0],
        [0.3, 1.05, 1.5, 7, -6, -0.6, 1.5, 4, 0],
    ]
)


def effects(a):
    y, c = labels(a)

    def contrasts(z):
        b = z[:, 1] - z[:, 0]
        d = z[:, 3] - z[:, 2]
        return np.stack([b, d, (b + d) * 0.5], axis=1)

    return contrasts(y), contrasts(c)


def assess(pred, actual):
    q = pred @ SPEC.T
    report = []
    for mode in range(4):
        for spec in range(len(SPEC)):
            switch = q[:, mode, spec] > 0 if mode < 3 else (q[:, :2, spec] > 0).all(1)
            d = actual * switch[:, None, None]
            report.append(
                {
                    "mode": mode,
                    "spec": spec,
                    "n": len(switch),
                    "changes": int(switch.sum()),
                    "delta": d.mean(0).tolist(),
                    "se": (d.std(axis=0, ddof=1) / np.sqrt(len(switch))).tolist(),
                }
            )
    return report


def fit(folder):
    start = monotonic()
    check(folder, start)
    a = load(folder)
    wall = a[:, 512].astype(int) + 154740000
    assert (
        (np.diff(wall) > 0).all() and FIRST <= wall.min() and wall.max() < HELD + 8192
    )
    cut = np.searchsorted(wall, HELD)
    fold = (wall[:cut] - FIRST) * 5 // (HELD - FIRST)
    y, c = effects(a)
    models = []
    x = a[:cut, :512].astype("d")
    for i in range(3):
        check(folder, start)
        models.append(
            crossfit(x, y[:cut, i], c[:cut, i], fold, a[cut:, :512], y[cut:, i])
        )
        print("fit", i, monotonic() - start, flush=True)
    oof = assess(np.stack([r[0] for r in models], axis=1), y[:cut])
    held = assess(np.stack([r[1] for r in models], axis=1), y[cut:])
    advance = []
    for i, (u, v) in enumerate(zip(oof, held, strict=True)):
        if (
            min(u["delta"][0][0], v["delta"][0][0], u["delta"][2][0], v["delta"][2][0])
            > 0
        ):
            advance.append(i)
        print(
            i,
            u["changes"],
            v["changes"],
            round(u["delta"][0][0], 5),
            round(v["delta"][0][0], 5),
            round(v["delta"][2][0], 5),
            flush=True,
        )
    check(folder, start)
    save(
        folder / "model.json",
        {"models": [r[2] for r in models], "source": digest(folder / "samples.json")},
    )
    save(
        folder / "fit.json",
        {
            "columns": COLS,
            "specs": SPEC.tolist(),
            "oof": oof,
            "held": held,
            "advance": advance,
            "seconds": monotonic() - start,
        },
    )
    print("advance", advance)


if __name__ == "__main__":
    fit(ROOT / "switching")

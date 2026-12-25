"""Use the same legal-group trainer as the four-settlement experiment with policy TD targets."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bellman.samples import HELD, ROOT, check, digest, load, save, split
from futures.collect import split as trainer_split
from futures.fit_futures import (
    PRIOR,
    SOURCE,
    assess,
    finite_difference,
    train_model,
    weights,
)


def project(a, held):
    """Map the observation and grouping columns; holdout uses only the actual original play."""
    b = np.zeros((len(a), 272), "f")
    b[:, :224] = a[:, :224]
    b[:, 224:227] = a[:, 224:227]
    b[:, 227] = a[:, 230]
    b[:, 228:231] = a[:, 227:230]
    assert all(
        np.array_equal(i, j) for i, j in zip(split(a), trainer_split(b), strict=True)
    )
    if held:
        assert (a[:, 234] == 1).all()
        # A single final result, broadcast only so the trainer's evaluation takes that value.
        b[:, 236:268] = np.tile(a[:, 272:280], (1, 4))
        b[:, 268:272] = a[:, 239, None]
    else:
        assert (a[:, 234] == 0).all()
        b[:, 236:268] = a[:, 240:272]
    return b


def fit(folder, epochs=8):
    start = monotonic()
    check(folder, start)
    a = load(folder)
    cut = np.searchsorted(a[:, 224], HELD - 154650000)
    assert a[:cut, 224].max() < a[cut:, 224].min()
    train = project(a[:cut], False)
    held = project(a[cut:], True)
    del a
    report = {
        "gradient_error": finite_difference(),
        "source": digest(SOURCE),
        "prior": digest(PRIOR),
        "manifest": digest(folder / "samples.json"),
        "parent": assess(held, weights(SOURCE)),
        "advance": [],
    }
    for k in (1, 4):
        history = train_model(folder, train, held, k, start, epochs, prefix="csBellman")
        report[str(k)] = history
        if (
            history[-1]["mse"][0] < report["parent"]["mse"][0]
            or history[-1]["anchored"]["full_change"] > 0
        ):
            report["advance"].append(k)
    check(folder, start)
    report["seconds"] = monotonic() - start
    save(folder / "fit.json", report)
    print("advance", report["advance"])


if __name__ == "__main__":
    fit(ROOT / "bellman")

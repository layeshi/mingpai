"""Recheck the three original action types and keep the final 16,384 walls apart."""

import json
from time import monotonic

import numpy as np
from samples import ROOT, check, describe, digest, generate, load, save

FIRST = 154500000
HELD = 154614688


def parts(a):
    cut = np.searchsorted(a[:, 288], HELD - 154480000)
    assert 0 < cut < len(a) and np.all(np.diff(a[:, 288]) > 0)
    return a[:cut], a[cut:]


if __name__ == "__main__":
    start = monotonic()
    folder = ROOT / "suit-choice"
    old = ROOT / "suit-choice-check"
    binary = ROOT / "suit-choice-bin/collect"
    check(folder, start)
    assert json.loads((old / "summary.json").read_text())["advance"]
    assert digest(binary) == json.loads((old / "plan.json").read_text())["binary"]
    generate(binary, [], FIRST, 131072, 128, folder, start, workers=8)
    train, held = parts(load(folder))
    report = {
        "train": describe(train),
        "held": describe(held),
        "first_held": HELD,
        "seconds": monotonic() - start,
    }
    check(folder, start)
    save(folder / "summary.json", report)
    print(len(train), len(held), report["seconds"])

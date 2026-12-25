"""Audit the relaxed single-suit completion sequence and its paired changes."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, generate, save

ROOT = Path("build/b15")


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 936)
    assert np.isfinite(a).all()
    m = a[:, :12].astype(int)
    assert np.array_equal(m, a[:, :12])
    x = a[:, 12:876].reshape(-1, 3, 9, 32)
    y = a[:, 876:].reshape(-1, 10, 6)
    wall = m[:, 0] + 154320000
    assert (
        first <= wall.min() and wall.max() < first + count and (np.diff(wall) > 0).all()
    )
    assert np.array_equal(wall % 4, m[:, 1])
    idx = np.arange(len(a))
    hand = x[idx, m[:, 2], :, :5].argmax(2)
    assert np.array_equal(hand.sum(1) + 3 * (4 - m[:, 5]), m[:, 3])
    assert np.array_equal(hand > 0, y[:, :9, 0]) and (y[:, 9, 0] == 1).all()
    assert (y[idx, m[:, 7], 0] == 1).all()
    assert np.isin(y[:, :, :3], [0, 1]).all() and np.array_equal(
        y[:, :, 1] + y[:, :, 2], y[:, :, 3] > 0
    )
    assert (y[y[:, :, 0] == 0] == 0).all() and (y[:, :, 3] <= m[:, 8, None]).all()
    assert (y[:, :, 4] <= m[:, 9, None]).all() and (y[:, :, 5] <= m[:, 5, None]).all()
    assert (
        (y[:, :, 3] == 0) | ((y[:, 9, 3, None] > 0) & (y[:, :, 3] >= y[:, 9, 3, None]))
    ).all()
    return a


def describe(a):
    y = a[:, 876:].reshape(-1, 10, 6)
    old = y[np.arange(len(a)), a[:, 7].astype(int)]
    outside = y[:, 9]
    missed = (outside[:, 3] > 0) & (old[:, 3] == 0)
    return {
        "groups": len(a),
        "inside": int((a[:, 7] != 9).sum()),
        "outside_opportunities": int((outside[:, 3] > 0).sum()),
        "old_opportunities": int((old[:, 3] > 0).sum()),
        "missed": int(missed.sum()),
        "missed_self": int(outside[missed, 1].sum()),
        "earlier": int(((old[:, 3] > 0) & (old[:, 3] > outside[:, 3])).sum()),
        "total_self_delta": int((outside[:, 1] - old[:, 1]).sum()),
        "miss_by_cards": np.bincount(a[missed, 3].astype(int), minlength=14).tolist(),
    }


def load(folder):
    plan = json.loads((folder / "plan.json").read_text())
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    rows = []
    for s in range(plan["first"], plan["first"] + plan["count"], plan["batch"]):
        path = folder / f"{s}.raw"
        assert digest(path) == hashes[path.name]
        rows.append(read(path, s, plan["batch"]))
    return np.concatenate(rows)


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = ROOT / "suit-window-bin"
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print(describe(read(b / "probe1.raw", 154320000, 128)))
    folder = ROOT / "suit-window-check"
    generate(b / "collect", [], 154321000, 8192, 64, folder, start, workers=2)
    report = describe(load(folder))
    report["seconds"] = monotonic() - start
    check(folder, start)
    save(folder / "summary.json", report)
    print(report)

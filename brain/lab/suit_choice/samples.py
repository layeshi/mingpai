"""Verify all three continuations on the first real suit disagreement per wall."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, generate, save

ROOT = Path("build/b15")
COLS = [
    "net",
    "plain",
    "win",
    "high",
    "deal",
    "cost",
    "self",
    "big_self",
    "paid_self",
    "flush",
    "pung",
    "seven",
]


def labels(a):
    y = a[:, 297:].reshape(-1, 3, 29).astype("d")
    return y[:, :, [24, 0, 1, 2, 3, 4, 5, 6, 7, 25, 26, 27]], y[:, :, 8:24]


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 384)
    assert np.isfinite(a).all()
    m = a[:, 288:297].astype(int)
    assert np.array_equal(m, a[:, 288:297])
    wall = m[:, 0] + 154480000
    assert (
        first <= wall.min() and wall.max() < first + count and (np.diff(wall) > 0).all()
    )
    assert np.array_equal(m[:, 1], wall % 4) and np.isin(m[:, 2], [1, 2, 3]).all()
    assert np.array_equal(a[:, 285:288], np.eye(3)[m[:, 2] - 1])
    assert (m[:, 4] >= 6).all() and (m[:, 5] > 0).all()
    for mode, old, new in [(1, [1], [1]), (2, [0], [2, 3]), (3, [2, 3], [0])]:
        sub = m[m[:, 2] == mode]
        assert np.isin(sub[:, 7], old).all() and np.isin(sub[:, 8], new).all()
    z = a[:, 297:].reshape(-1, 3, 29)
    assert (
        (z[:, 0, 28] == 0).all()
        and (z[:, 1, 28] == 1).all()
        and (z[:, 2, 28] >= 1).all()
    )
    same = z[:, 2, 28] == 1
    assert np.array_equal(z[same, 1], z[same, 2])
    y, _ = labels(a)
    assert np.array_equal(y, y.astype(int))
    assert np.isin(y[:, :, [2, 3, 4, 6, 7, 8, 9, 10, 11]], [0, 1]).all()
    assert np.array_equal(y[:, :, 3], y[:, :, 9:].max(2))
    assert np.array_equal(y[:, :, 3], y[:, :, 1] >= 6)
    assert np.array_equal(y[:, :, 4], y[:, :, 5] > 0)
    assert np.array_equal(y[:, :, 2], y[:, :, 1] > 0)
    return a


def describe(a):
    def part(b):
        y, _ = labels(b)
        d = y[:, 1:] - y[:, :1]
        return {
            "n": len(b),
            "totals": y.sum(0).tolist(),
            "delta": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
        }

    return {
        "columns": COLS,
        "all": part(a),
        "by_mode": {
            str(k): part(a[a[:, 290] == k])
            for k in (1, 2, 3)
            if (a[:, 290] == k).sum() > 1
        },
        "multiple": int((a[:, -1] > 1).sum()),
    }


def load(folder):
    p = json.loads((folder / "plan.json").read_text())
    h = json.loads((folder / "samples.json").read_text())["hashes"]
    rows = []
    for k in range(p["first"], p["first"] + p["count"], p["batch"]):
        f = folder / f"{k}.raw"
        assert digest(f) == h[f.name]
        rows.append(read(f, k, p["batch"]))
    return np.concatenate(rows)


if __name__ == "__main__":
    start = monotonic()
    b = ROOT / "suit-choice-bin"
    check(ROOT, start)
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("pilot", read(b / "probe1.raw", 154480000, 128).shape)
    folder = ROOT / "suit-choice-check"
    generate(b / "collect", [], 154481000, 16384, 128, folder, start, workers=8)
    a = load(folder)
    result = describe(a)
    result["advance"] = len(a) >= 500 and any(d[9] > 0 for d in result["all"]["delta"])
    check(folder, start)
    result["seconds"] = monotonic() - start
    save(folder / "summary.json", result)
    print(len(a), result["advance"], result["all"]["delta"])

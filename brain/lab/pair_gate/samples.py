"""Audit the first closed pair choice for all three matched continuations."""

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
    y = a[:, 521:].reshape(-1, 3, 29).astype("d")
    return y[:, :, [24, 0, 1, 2, 3, 4, 5, 6, 7, 25, 26, 27]], y[:, :, 8:24]


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 608)
    assert np.isfinite(a).all()
    m = a[:, 512:521].astype(int)
    assert np.array_equal(m, a[:, 512:521])
    wall = m[:, 0] + 155110000
    assert ((first <= wall) & (wall < first + count)).all() and (
        np.diff(wall) > 0
    ).all()
    assert np.array_equal(m[:, 1], wall % 4)
    assert np.array_equal(m[:, 2], a[:, 511]) and np.isin(m[:, 2], [0, 1]).all()
    assert np.array_equal(m[:, 3], a[:, 500]) and np.isin(m[:, 3], [3, 4, 5, 6]).all()
    assert np.array_equal(a[:, 501:505], np.eye(4)[m[:, 3] - 3])
    assert (m[:, 1] != m[:, 6]).all() and (m[:, 5] > 0).all()
    y, c = labels(a)
    assert np.array_equal(y[:, :, 3], y[:, :, 1] >= 6)
    assert np.array_equal(y[:, :, 4], y[:, :, 5] > 0)
    assert np.array_equal(y[:, :, 2], y[:, :, 1] > 0)
    assert np.array_equal(y[:, :, 3], y[:, :, 9:].max(2))
    z = a[:, -1] == 0
    assert np.array_equal(y[z, 0], y[z, 2]) and np.array_equal(c[z, 0], c[z, 2])
    return a


def summary(a):
    def part(b):
        y, _ = labels(b)
        base = b[:, 514].astype(int)
        d = y - y[np.arange(len(b)), base, None]
        return {
            "n": len(b),
            "totals": y.sum(0).tolist(),
            "vs_base": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
            "different": int((y[:, 0, 0] != y[:, 1, 0]).sum()),
            "extended": int((b[:, -1] > 0).sum()),
        }

    return {
        "columns": COLS,
        "order": ["pass", "peng", "hold"],
        "all": part(a),
        "by_base": {str(k): part(a[a[:, 514] == k]) for k in (0, 1)},
        "by_base_pairs": {
            f"{k}-{n}": part(a[(a[:, 514] == k) & (a[:, 515] == n)])
            for k in (0, 1)
            for n in range(3, 7)
            if ((a[:, 514] == k) & (a[:, 515] == n)).sum() >= 2
        },
    }


def load(folder):
    p = json.loads((folder / "plan.json").read_text())
    h = json.loads((folder / "samples.json").read_text())["hashes"]
    pieces = []
    for k in range(p["first"], p["first"] + p["count"], 64):
        f = folder / f"{k}.raw"
        assert digest(f) == h[f.name]
        pieces.append(read(f, k, 64))
    return np.concatenate(pieces)


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    binary = Path("build/b15pairgate/pair_gate_collect")
    b = ROOT / "pair-gate-bin"
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("probe", len(read(b / "probe1.raw", 155110000, 128)))
    folder = ROOT / "pair-gate-check"
    generate(binary, [], 155111000, 8192, 64, folder, start, workers=2)
    result = summary(load(folder))
    check(folder, start)
    save(folder / "summary.json", result)
    print(
        result["all"]["n"],
        result["all"]["different"],
        [s["n"] for s in result["by_base"].values()],
    )

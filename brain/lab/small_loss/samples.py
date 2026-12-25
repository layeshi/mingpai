"""Separate immediate and eventual small and big liabilities after a 762 disagreement."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "small-loss-bin/collect"
COLS = [
    "net",
    "plain",
    "win",
    "high",
    "deal",
    "cost",
    "small",
    "big",
    "immediate_small",
    "immediate_big",
    "big_ron",
    "big_self",
    "self",
    "paid_self",
    "small_cost",
    "big_cost",
]


def labels(a):
    r = a[:, 520:].reshape(-1, 3, 28).astype("d")
    y = r[:, :, :8]
    small = y[:, :, 4] == 1
    big = y[:, :, 4] == 6
    fee = r[:, :, 25]
    immediate = r[:, :, 26]
    values = np.stack(
        [
            r[:, :, 24],
            y[:, :, 0],
            y[:, :, 1],
            y[:, :, 2],
            y[:, :, 3],
            fee,
            small,
            big,
            immediate == 1,
            immediate == 6,
            y[:, :, 2] - y[:, :, 6],
            y[:, :, 6],
            y[:, :, 5],
            y[:, :, 7],
            fee * small,
            fee * big,
        ],
        axis=2,
    )
    return values, r[:, :, 8:24]


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 604)
    assert np.isfinite(a).all()
    m = a[:, 512:520].astype(int)
    assert np.array_equal(m, a[:, 512:520])
    wall = m[:, 0] + 157100000
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(m[:, 1], wall % 4) and (m[:, 5] != m[:, 6]).all()
    for i in [0, 256]:
        assert (a[:, i + 193] == 1).all()
        assert np.allclose(a[:, i + 200] * 54, m[:, 3]) and np.allclose(
            a[:, i + 208] * 4, m[:, 4]
        )
        assert np.allclose(a[:, i + 214] * 26, m[:, 5 + i // 256]) and np.array_equal(
            a[:, i + 202], m[:, 2]
        )
    assert (a[:, 329] <= a[:, 73]).all()
    assert (
        np.maximum(0, a[:, 328] - a[:, 329]) + 0.0019999
        <= np.maximum(0, a[:, 72] - a[:, 73])
    ).all()
    for j in (80, 84, 85, 89):
        assert (a[:, j + 256] >= a[:, j]).all()
    y, c = labels(a)
    assert np.array_equal(y[:, :, 3], y[:, :, 1] >= 6)
    assert np.array_equal(y[:, :, 2], y[:, :, 1] > 0)
    assert np.array_equal(y[:, :, 4], y[:, :, 5] > 0)
    assert np.array_equal(y[:, :, 4], y[:, :, 6] + y[:, :, 7])
    assert (y[:, :, 8:10] <= y[:, :, 6:8]).all()
    assert np.array_equal(y[:, 1, 8:10], y[:, 2, 8:10])
    assert (
        np.isin(y[:, :, 14], [0, 1, 2, 3]).all()
        and np.isin(y[:, :, 15], [0, 6, 12, 18]).all()
    )
    z = a[:, -1] == 0
    assert np.array_equal(y[z, 1], y[z, 2]) and np.array_equal(c[z, 1], c[z, 2])
    return a


def summary(a, walls):
    y, _ = labels(a)
    d = y[:, 1:] - y[:, :1]
    hit = int((d[:, 0, 0] != 0).sum())
    return {
        "columns": COLS,
        "order": ["762", "once", "repeat"],
        "walls": walls,
        "positions": len(a),
        "different": hit,
        "totals": y.sum(0).tolist(),
        "delta": d.mean(0).tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(y))).tolist(),
        "delta_per_wall": (d.sum(0) / walls).tolist(),
        "extra": int((a[:, -1] > 0).sum()),
        "expand": bool(
            len(a) >= 400
            and hit >= 100
            and (d[:, 0, 6].sum() < 0 or d[:, 0, 8].sum() < 0)
        ),
    }


def load(folder):
    m = json.loads((folder / "plan.json").read_text())
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    items = []
    for k in range(m["first"], m["first"] + m["count"], 64):
        p = folder / f"{k}.raw"
        assert digest(p) == hashes[p.name]
        items.append(read(p, k, 64))
    return np.concatenate(items)


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = BINARY.parent
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("probe", len(read(b / "probe1.raw", 157100000, 128)))
    folder = ROOT / "small-loss-check"
    info = {
        "first": 157101000,
        "count": 16384,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    result = summary(load(folder), info["count"])
    check(folder, start)
    result["seconds"] = monotonic() - start
    save(folder / "summary.json", result)
    print(result["positions"], result["different"], result["expand"], result["seconds"])
    print(np.array(result["totals"]).astype(int))

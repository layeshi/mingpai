"""Audit each distinct current action under the same three continuation policies."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "gpi-bin/collect"
COLS = ["plain", "win", "high", "deal", "cost", "self", "big_self", "paid_self", "net"]


def labels(a):
    z = a[:, 783:].reshape(-1, 3, 3, 25)
    return z[:, :, :, [0, 1, 2, 3, 4, 5, 6, 7, 24]].astype("d"), z[
        :, :, :, 8:24
    ].astype("d")


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 1008)
    assert np.isfinite(a).all()
    m = a[:, 768:783].astype(int)
    assert np.array_equal(m, a[:, 768:783])
    wall = m[:, 0] + 155260000
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(m[:, 1], wall % 4)
    assert np.isin(m[:, 2], range(3)).all() and np.isin(m[:, 3], range(4)).all()
    assert (m[:, 6] > 1).all()
    x = a[:, :768].reshape(-1, 3, 256)
    assert np.allclose(x[:, :, 200] * 54, m[:, 4:5])
    assert np.array_equal(x[:, :, 192:200], np.eye(8)[m[:, 12:15]])
    key = m[:, 9:12]
    assert np.all((key >= 0) & (key <= np.arange(3))) and (key.max(1) > 0).all()
    i = np.arange(len(a))[:, None]
    assert np.array_equal(key, key[i, key]) and np.array_equal(x, x[i, key])
    y, c = labels(a)
    assert np.array_equal(y, y[i, key]) and np.array_equal(c, c[i, key])
    assert np.array_equal(y[:, :, :, 0] > 0, y[:, :, :, 1])
    assert np.array_equal(y[:, :, :, 0] >= 6, y[:, :, :, 2])
    assert np.array_equal(y[:, :, :, 4] > 0, y[:, :, :, 3])
    won = m[:, 12:] == 6
    assert (np.ptp(y[:, :, :, 8], axis=2)[won] == 0).all()
    return a


def load(folder):
    p = json.loads((folder / "plan.json").read_text())
    h = json.loads((folder / "samples.json").read_text())["hashes"]
    pieces = []
    for k in range(p["first"], p["first"] + p["count"], 64):
        f = folder / f"{k}.raw"
        assert digest(f) == h[f.name]
        pieces.append(read(f, k, 64))
    return np.concatenate(pieces)


def summary(a):
    y, _ = labels(a)
    net = y[:, :, :, 8]
    immediate = np.ptp(net, axis=1).max(1) > 0
    subsequent = np.ptp(net, axis=2).max(1) > 0
    interaction = np.ptp(net - net[:, :, :1], axis=1).max(1) > 0
    d = y - y[:, :1, :1]
    return {
        "n": len(a),
        "order": ["762", "794", "B14"],
        "columns": COLS,
        "different_now": int(immediate.sum()),
        "different_later": int(subsequent.sum()),
        "both": int((immediate & subsequent).sum()),
        "interaction": int(interaction.sum()),
        "three_distinct": int((a[:, 777:780] == np.arange(3)).all(1).sum()),
        "prefix": np.bincount(a[:, 770].astype(int), minlength=3).tolist(),
        "means": y.mean(0).tolist(),
        "vs762": d.mean(0).tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
    }


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = ROOT / "gpi-bin"
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("probe", len(read(b / "probe1.raw", 155260000, 128)))
    folder = ROOT / "gpi-check"
    info = {
        "first": 155261000,
        "count": 4096,
        "workers": 2,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    result = summary(load(folder))
    check(folder, start)
    result["seconds"] = monotonic() - start
    save(folder / "summary.json", result)
    print(result["n"], result["both"], result["interaction"])

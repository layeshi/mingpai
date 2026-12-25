"""Audit factorial continuations at the first 762/794 disagreement."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
FIRST = 154760000
HELD = 154850112
COLS = ["net", "plain", "win", "high", "deal", "cost", "self", "big_self", "paid_self"]


def labels(a):
    z = a[:, 524:].reshape(-1, 4, 25).astype("d")
    return z[:, :, [24, 0, 1, 2, 3, 4, 5, 6, 7]], z[:, :, 8:24]


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 624)
    assert np.isfinite(a).all()
    m = a[:, 512:524].astype(int)
    assert np.array_equal(m, a[:, 512:524])
    wall = m[:, 0] + 154740000
    assert (
        first <= wall.min() and wall.max() < first + count and np.all(np.diff(wall) > 0)
    )
    assert np.array_equal(m[:, 1], wall % 4) and (m[:, 4] >= 2).all()
    for k in range(2):
        x = a[:, 256 * k : 256 * (k + 1)]
        assert np.array_equal(x[:, 192:200], np.eye(8)[m[:, 5 + k]])
        assert np.allclose(x[:, 200] * 54, m[:, 3]) and np.allclose(
            x[:, 211] * 15, m[:, 4]
        )
        assert np.allclose(x[:, 208] * 4, m[:, 8]) and np.array_equal(
            x[:, 201:204], m[:, 9:12]
        )
        assert np.array_equal(x[:, 209], m[:, 7] > 0)
        p = x[:, 224:248].reshape(-1, 3, 8)
        assert (p >= 0).all() and (p.sum(2) <= 1.000001).all()
    y, c = labels(a)
    assert (
        np.array_equal(y, y.astype(int))
        and np.isin(y[:, :, [2, 3, 4, 6, 7, 8]], [0, 1]).all()
    )
    assert np.array_equal(y[:, :, 1] > 0, y[:, :, 2]) and np.array_equal(
        y[:, :, 1] >= 6, y[:, :, 3]
    )
    assert np.array_equal(y[:, :, 5] > 0, y[:, :, 4])
    for k in (0, 1):
        won = m[:, 5 + k] == 6
        assert np.array_equal(y[won, k], y[won, k + 2]) and (c[won, k] == 0).all()
    return a


def describe(a):
    y, _ = labels(a)
    d0 = y[:, 1] - y[:, 0]
    d1 = y[:, 3] - y[:, 2]
    diff = np.stack(
        [d0, d1, (d0 + d1) * 0.5, y[:, 2] - y[:, 0], y[:, 3] - y[:, 0], d1 - d0], axis=1
    )
    return {
        "groups": len(a),
        "changed_both": int(((d0[:, 0] != 0) & (d1[:, 0] != 0)).sum()),
        "categories": np.bincount(
            a[:, 517].astype(int) * 8 + a[:, 518].astype(int), minlength=64
        )
        .reshape(8, 8)
        .tolist(),
        "order": [
            "current_then762",
            "current_then794",
            "mean_current",
            "future_only",
            "all",
            "interaction",
        ],
        "columns": COLS,
        "delta": diff.mean(0).tolist(),
        "se": (diff.std(0, ddof=1) / np.sqrt(len(y))).tolist(),
    }


def load(folder):
    p = json.loads((folder / "plan.json").read_text())
    h = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = []
    for k in range(p["first"], p["first"] + p["count"], 64):
        path = folder / f"{k}.raw"
        assert h[path.name] == digest(path)
        parts.append(read(path, k, 64))
    return np.concatenate(parts)


if __name__ == "__main__":
    start = monotonic()
    b = ROOT / "switching-bin"
    check(ROOT, start)
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("pilot", read(b / "probe1.raw", 154740000, 128).shape)
    if len(sys.argv) == 1:
        first, n, tag = 154741000, 8192, "switching-check"
    else:
        assert sys.argv[1:] == ["--train"]
        pilot = ROOT / "switching-check"
        r = json.loads((pilot / "summary.json").read_text())
        assert r["groups"] >= 2000 and r["changed_both"] >= 500
        assert (
            digest(b / "collect")
            == json.loads((pilot / "plan.json").read_text())["binary"]
        )
        first, n, tag = FIRST, 98304, "switching"
    folder = ROOT / tag
    info = {
        "first": first,
        "count": n,
        "binary": digest(b / "collect"),
        "batch": 64,
        "workers": 8,
        "seconds": 3600,
    }
    collect(folder, b / "collect", info, read)
    a = load(folder)
    if tag == "switching":
        cut = np.searchsorted(a[:, 512], HELD - 154740000)
        report = {
            "train": describe(a[:cut]),
            "held": describe(a[cut:]),
            "first_held": HELD,
        }
    else:
        report = describe(a)
    report["seconds"] = monotonic() - start
    check(folder, start)
    save(folder / "summary.json", report)
    print("complete", len(a), report["seconds"])

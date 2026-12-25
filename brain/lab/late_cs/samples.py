"""Late discard branches. Require nondecreasing ordinary and high live-wait counts."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
FIRST = 154900000
HELD = 155022880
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
    "immediate",
]


def split(a):
    b = np.flatnonzero(a[:, 260] == 0)
    return b, a[b, 259].astype(int), np.flatnonzero(a[:, 261])


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 296)
    if not len(a):
        return a
    m = a[:, 256:272].astype(int)
    assert np.isfinite(a).all() and np.array_equal(m, a[:, 256:272])
    wall, seat, left, size, index, orig, alt, packs, tile, claim, now = m[:, :11].T
    wall = wall + 154880000
    b, n, old = split(a)
    assert (
        np.all(np.diff(wall[b]) > 0)
        and first <= wall.min()
        and wall.max() < first + count
    )
    assert np.array_equal(seat, wall % 4) and ((left >= 0) & (left <= 20)).all()
    assert np.array_equal(np.diff(np.r_[b, len(a)]), n) and np.all(size >= 2)
    assert np.array_equal(index, np.arange(len(a)) - np.repeat(b, n))
    assert np.array_equal(m[:, :4], np.repeat(m[b, :4], n, axis=0))
    assert np.isin(m[:, [5, 6, 9, 10]], [0, 1]).all() and (orig + alt <= 1).all()
    assert (np.add.reduceat(orig, b) == 1).all() and (
        np.add.reduceat(alt, b) >= 1
    ).all()
    assert (
        np.allclose(tile, a[:, 214] * 26)
        and np.allclose(left, 54 * a[:, 200])
        and (a[:, 193] == 1).all()
    )
    assert np.allclose(packs, a[:, 208] * 4) and np.array_equal(claim, a[:, 202])
    base = np.repeat(old, n)
    feasible = a[:, 72] + np.float32(0.01) <= a[base, 72]
    for j, k in ((80, 85), (84, 89)):
        feasible &= (a[:, k] >= a[base, k]) & (
            a[:, j] - a[:, k] >= a[base, j] - a[base, k]
        )
    assert np.array_equal(feasible, alt)
    assert np.all(a[orig + alt == 0, 266:] == 0)
    y = a[:, 272:280]
    assert np.array_equal(y, y.astype(int)) and np.array_equal(y[:, 0] > 0, y[:, 1])
    assert np.array_equal(y[:, 0] >= 6, y[:, 2]) and np.array_equal(
        y[:, 3], y[:, 4] > 0
    )
    assert np.all(now <= y[:, 3])
    return a


def labels(a):
    return a[:, [267, 272, 273, 274, 275, 276, 277, 278, 279, 266]].astype("d")


def choose(a, score):
    b, n, old = split(a)
    best = np.minimum.reduceat(score, b)
    idx = np.minimum.reduceat(
        np.where(score == np.repeat(best, n), np.arange(len(a)), len(a)), b
    )
    return np.where(score[old] == best, old, idx)


def describe(a):
    b, _, old = split(a)
    alt = choose(a, np.where(a[:, 262] > 0, a[:, 72], np.inf))
    y = labels(a)
    d = y[alt] - y[old]
    return {
        "groups": len(b),
        "legal": len(a),
        "alternatives": int(a[:, 262].sum()),
        "columns": COLS,
        "base": y[old].mean(0).tolist(),
        "safest": y[alt].mean(0).tolist(),
        "delta": d.mean(0).tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
        "base_waits": int((a[old, 80] > 0).sum()),
    }


def load(folder):
    p = json.loads((folder / "plan.json").read_text())
    h = json.loads((folder / "samples.json").read_text())["hashes"]
    pieces = []
    for k in range(p["first"], p["first"] + p["count"], 64):
        path = folder / f"{k}.raw"
        assert digest(path) == h[path.name]
        pieces.append(read(path, k, 64))
    return np.concatenate(pieces)


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = ROOT / "latecs-bin"
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("pilot", read(b / "probe1.raw", 154880000, 128).shape)
    if len(sys.argv) == 1:
        first, n, tag = 154881000, 8192, "latecs-check"
    else:
        assert sys.argv[1:] == ["--train"]
        pilot = ROOT / "latecs-check"
        r = json.loads((pilot / "summary.json").read_text())
        assert r["groups"] >= 400 and r["delta"][4] < 0
        assert (
            digest(b / "collect")
            == json.loads((pilot / "plan.json").read_text())["binary"]
        )
        first, n, tag = FIRST, 131072, "latecs"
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
    if tag == "latecs":
        cut = np.searchsorted(a[:, 256], HELD - 154880000)
        result = {
            "train": describe(a[:cut]),
            "held": describe(a[cut:]),
            "first_held": HELD,
        }
    else:
        result = describe(a)
    result["seconds"] = monotonic() - start
    check(folder, start)
    save(folder / "summary.json", result)
    print(result)

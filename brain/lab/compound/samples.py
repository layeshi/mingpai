"""Identify complete response groups with complete nested discard sets."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
FIRST = 155060000
HELD = 155088672


def split(a):
    v = np.flatnonzero(a[:, 263] == 0)
    b = np.flatnonzero(a[v, 261] == 0)
    n = a[v, 262].astype(int)
    m = a[v[b], 260].astype(int)
    return v, b, n, m


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 296)
    assert len(a) > 0 and np.isfinite(a).all()
    meta = a[:, 256:272].astype(int)
    assert np.array_equal(a[:, 256:272], meta)
    (
        offset,
        seat,
        target,
        left,
        _na,
        i,
        nd,
        j,
        kind,
        old,
        keep,
        ok,
        lost,
        _,
        _tile,
        packs,
    ) = meta.T
    wall = offset + 155050000
    v, b, n, m = split(a)
    z = v[b]
    assert (
        first <= wall.min()
        and wall.max() < first + count
        and np.all(np.diff(wall[z]) > 0)
    )
    assert np.array_equal(seat, wall % 4) and np.all((target >= 0) & (target < 4))
    assert np.array_equal(np.diff(np.r_[v, len(a)]), n) and np.array_equal(
        np.diff(np.r_[b, len(v)]), m
    )
    assert np.array_equal(i[v], np.arange(len(v)) - np.repeat(b, m))
    assert np.array_equal(j, np.arange(len(j)) - np.repeat(v, n))
    assert np.array_equal(
        meta[:, :5], np.repeat(meta[z, :5], np.add.reduceat(n, b), axis=0)
    )
    assert np.array_equal(
        meta[:, [5, 6, 8, 9, 11, 12]],
        np.repeat(meta[v][:, [5, 6, 8, 9, 11, 12]], n, axis=0),
    )
    assert (
        np.all(m >= 2)
        and np.isin(kind, [0, 2, 3]).all()
        and np.isin(meta[:, 9:13], [0, 1]).all()
    )
    assert (np.add.reduceat(old[v], b) == 1).all() and (
        np.add.reduceat(keep, v) == 1
    ).all()
    assert (np.add.reduceat((kind[v] == 0).astype(int), b) == 1).all()
    assert (nd[kind == 0] == 1).all() and np.array_equal(ok + lost, kind != 0)
    assert np.array_equal(keep, a[:, 255]) and np.array_equal(
        a[:, 252:255], np.eye(3)[np.maximum(0, kind - 1)]
    )
    assert np.allclose(54 * a[:, 200], left) and np.allclose(
        4 * a[:, 208], packs + (kind != 0)
    )
    assert np.array_equal(a[:, 202], kind != 0) and np.array_equal(a[:, 203], kind == 0)
    repeat = np.repeat(v, n)
    assert np.array_equal(a[lost == 1, 269:], a[repeat[lost == 1], 269:])
    y = a[:, 272:280]
    assert np.array_equal(y, y.astype(int)) and np.array_equal(y[:, 0] > 0, y[:, 1])
    assert np.array_equal(y[:, 0] >= 6, y[:, 2]) and np.array_equal(
        y[:, 4] > 0, y[:, 3]
    )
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
    v, b, n, _m = split(a)
    varies = np.maximum.reduceat(a[:, 269], v) != np.minimum.reduceat(a[:, 269], v)
    any_change = np.logical_or.reduceat(varies, b)
    old = (a[:, 265] * a[:, 266]) == 1
    assert old.sum() == len(b)
    return {
        "decisions": len(b),
        "actions": len(v),
        "joint": len(a),
        "calls": int((a[v, 264] > 0).sum()),
        "intercepted": int(a[v, 268].sum()),
        "forced": int(((n == 1) & (a[v, 264] > 0)).sum()),
        "different": int(any_change.sum()),
        "original": a[old][:, [269, 272, 273, 274, 275, 276, 277, 278]]
        .mean(0, dtype="d")
        .tolist(),
    }


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    binary = Path("build/b15compound/compound_collect")
    b = ROOT / "compound-bin"
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("pilot", summary(read(b / "probe1.raw", 155050000, 128)))
    if len(sys.argv) == 1:
        first, count, tag = 155051000, 2048, "compound-check"
    else:
        assert sys.argv[1:] == ["--train"]
        pilot = ROOT / "compound-check"
        r = json.loads((pilot / "summary.json").read_text())
        assert r["decisions"] >= 500 and r["different"] >= 250
        assert digest(binary) == json.loads((pilot / "plan.json").read_text())["binary"]
        first, count, tag = FIRST, 32768, "compound"
    folder = ROOT / tag
    info = {
        "first": first,
        "count": count,
        "binary": digest(binary),
        "batch": 64,
        "workers": 8,
        "seconds": 3600,
    }
    collect(folder, binary, info, read)
    a = load(folder)
    if tag == "compound":
        cut = np.searchsorted(a[:, 256], HELD - 155050000)
        result = {
            "train": summary(a[:cut]),
            "held": summary(a[cut:]),
            "first_held": HELD,
        }
    else:
        result = summary(a)
    check(folder, start)
    result["seconds"] = monotonic() - start
    save(folder / "summary.json", result)
    print(result)

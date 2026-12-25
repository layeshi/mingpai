"""Validate declined ordinary wins, retaining all eight coupled continuations."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "take-small-bin/collect"
COLS = [
    "net",
    "plain",
    "win",
    "high",
    "deal",
    "cost",
    "big_ron",
    "big_self",
    "self",
    "paid_self",
]


def labels(a):
    y = a[:, 520:].reshape(-1, 8, 2, 10).astype("d")
    return np.stack(
        [
            y[:, :, :, 8],
            y[:, :, :, 0],
            y[:, :, :, 1],
            y[:, :, :, 2],
            y[:, :, :, 3],
            y[:, :, :, 9],
            y[:, :, :, 2] - y[:, :, :, 6],
            y[:, :, :, 6],
            y[:, :, :, 5],
            y[:, :, :, 7],
        ],
        axis=3,
    )


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 680)
    assert np.isfinite(a).all()
    m = a[:, 512:520].astype(int)
    assert np.array_equal(m, a[:, 512:520])
    wall = m[:, 0] + 157400000
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(m[:, 1], wall % 4) and (m[:, 1] != m[:, 2]).all()
    assert (a[:, 454] == 1).all() and (a[:, 209] == 1).all() and (a[:, 210] == 0).all()
    assert np.array_equal(a[:, 192:200], np.eye(8)[m[:, 4]]) and (m[:, 4] != 6).all()
    assert np.allclose(a[:, 200] * 54, m[:, 3]) and np.array_equal(
        a[:, 208] * 4, m[:, 5]
    )
    y = labels(a)
    assert np.array_equal(y[:, :, :, 1] > 0, y[:, :, :, 2]) and np.array_equal(
        y[:, :, :, 1] >= 6, y[:, :, :, 3]
    )
    assert np.array_equal(y[:, :, :, 4], y[:, :, :, 5] > 0)
    assert (y[:, :, 1, 3:] == 0).all()
    assert (np.ptp(y[:, :, 1, 2], axis=1) == 0).all()
    return a


def summary(a, walls):
    y = labels(a)
    d = y[:, :, 1] - y[:, :, 0]
    once = d[:, 0]
    mean = d.mean(1)
    return {
        "positions": len(a),
        "walls": walls,
        "columns": COLS,
        "skipped": np.bincount(a[:, 516].astype(int), minlength=8).tolist(),
        "different": int((once[:, 0] != 0).sum()),
        "totals": y[:, 0].sum(0).tolist(),
        "delta": once.mean(0).tolist(),
        "delta8": mean.mean(0).tolist(),
        "se8": (mean.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
        "delta_per_wall": (once.sum(0) / walls).tolist(),
        "expand": bool(
            len(a) >= 120 and (once[:, 0] != 0).sum() >= 60 and once[:, 2].sum() > 0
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
    assert digest(b / "check1.raw") == digest(b / "check2.raw")
    probe = read(b / "check1.raw", 157400128, 768)
    assert len(probe) > 0
    print("probe", len(probe))
    folder = ROOT / "take-small-check"
    info = {
        "first": 157401000,
        "count": 32768,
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

"""Compare original multi-step labels with the actual 762 continuation."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "replan-bin/collect"
COLS = [
    "net",
    "plain",
    "win",
    "high",
    "deal",
    "cost",
    "high_ron",
    "high_self",
    "self",
    "small",
    "big",
    "income",
    "paid_self",
    "ordinary",
]
OFFSET = 159300000


def labels(a):
    z = a[:, 524:].reshape(-1, 6, 30).astype("d")
    y = np.stack(
        [
            z[:, :, 24],
            z[:, :, 0],
            z[:, :, 1],
            z[:, :, 2],
            z[:, :, 3],
            z[:, :, 25],
            z[:, :, 2] - z[:, :, 6],
            z[:, :, 6],
            z[:, :, 5],
            z[:, :, 4] == 1,
            z[:, :, 4] == 6,
            z[:, :, 26],
            z[:, :, 27],
            z[:, :, 1] - z[:, :, 2],
        ],
        axis=2,
    )
    return y, z[:, :, 8:24]


def valid(a):
    return a[:, 517:519] != a[:, 516:517]


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 704)
    assert np.isfinite(a).all()
    wall = a[:, 512].astype(int) + OFFSET
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(wall % 4, a[:, 513]) and (a[:, 514] >= 16).all()
    use = valid(a)
    assert use.any(1).all()
    x = a[:, :512].reshape(-1, 2, 256)
    assert (x[~use] == 0).all()
    assert np.all(x[:, :, 224] == use * np.arange(2))
    assert np.allclose(x[:, :, 152] * 54, use * a[:, 514:515])
    assert np.array_equal(x[:, :, 157], use * (1 - a[:, 515:516]))
    p = a[:, 520:522].copy()
    p[(~use) | (x[:, :, 88] - x[:, :, 16] > np.float32(0.012))] = 0
    assert np.array_equal(a[:, 519], np.column_stack([np.zeros(len(a)), p]).argmax(1))
    z = a[:, 524:].reshape(-1, 6, 30)
    assert np.array_equal(
        z[:, :, 24], z[:, :, 26] + z[:, :, 28] - z[:, :, 25] - z[:, :, 27]
    )
    assert np.array_equal(z[:, :, 3], z[:, :, 25] > 0)
    assert np.array_equal(z[:, :, 1], z[:, :, 26] > 0)
    same = a[:, 517] == a[:, 518]
    assert np.array_equal(z[same, 1], z[same, 2])
    for i in range(2):
        assert np.array_equal(z[~use[:, i], i + 1], z[~use[:, i], 0])
        assert np.array_equal(z[~use[:, i], i + 4], z[~use[:, i], 3])
    if first >= 159320000:
        assert (z[:, 3:] == 0).all()
    return a


def load(folder):
    info = json.loads((folder / "plan.json").read_text())
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    items = []
    for k in range(info["first"], info["first"] + info["count"], 64):
        p = folder / f"{k}.raw"
        assert digest(p) == hashes[p.name]
        items.append(read(p, k, 64))
    return np.concatenate(items)


def summary(a):
    y, _ = labels(a)
    v = valid(a)
    result = []
    for i in [0, 1]:
        sel = v[:, i]
        b = y[sel]
        new = b[:, 1 + i] - b[:, 0]
        old = b[:, 4 + i] - b[:, 3]
        change = new - old
        rate = np.mean(change[:, 0] != 0)
        result.append(
            {
                "name": ["preserve", "speed"][i],
                "n": len(b),
                "different": int((change[:, 0] != 0).sum()),
                "rate": rate,
                "old": old.sum(0).tolist(),
                "actual": new.sum(0).tolist(),
                "diff": change.sum(0).tolist(),
                "se": (change.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
                "sign_reversed": int((new[:, 0] * old[:, 0] < 0).sum()),
                "expand": bool(len(b) >= 1000 and rate >= 0.1),
            }
        )
    return {
        "n": len(a),
        "columns": COLS,
        "arms": result,
        "expand": [i for i, r in enumerate(result) if r["expand"]],
    }


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = BINARY.parent
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("probe", len(read(b / "probe1.raw", OFFSET, 128)))
    folder = ROOT / "replan-check"
    info = {
        "first": 159301000,
        "count": 16384,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    doc = summary(load(folder))
    check(folder, start)
    doc["seconds"] = monotonic() - start
    save(folder / "summary.json", doc)
    for r in doc["arms"]:
        print(r["name"], r["n"], r["different"], r["rate"], r["expand"])

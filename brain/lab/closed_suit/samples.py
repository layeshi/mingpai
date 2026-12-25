"""Measure closed-hand flush retention on training walls."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "closed-suit-bin/collect"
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
    "flush_ron",
    "flush_self",
    "chow_flush_ron",
    "chow_flush_self",
    "first_chow",
    "pung",
    "deal_big",
    "deal_small",
    "ordinary",
    "seven",
]


def labels(a):
    z = a[:, 524:].reshape(-1, 3, 32).astype("d")
    q = z[:, :, :8]
    ron = q[:, :, 2] - q[:, :, 6]
    flush = z[:, :, 27]
    chow = z[:, :, 26] == 1
    y = np.stack(
        [
            z[:, :, 24],
            q[:, :, 0],
            q[:, :, 1],
            q[:, :, 2],
            q[:, :, 3],
            z[:, :, 25],
            ron,
            q[:, :, 6],
            q[:, :, 5],
            ron * flush,
            q[:, :, 6] * flush,
            ron * flush * chow,
            q[:, :, 6] * flush * chow,
            chow,
            z[:, :, 29],
            q[:, :, 4] == 6,
            q[:, :, 4] == 1,
            q[:, :, 1] - q[:, :, 2],
            z[:, :, 31],
        ],
        axis=2,
    )
    return y, z[:, :, 8:24]


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 620)
    assert np.isfinite(a).all()
    m = a[:, 512:524].astype(int)
    wall = m[:, 0] + 158400000
    assert np.array_equal(m, a[:, 512:524])
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(m[:, 1], wall % 4)
    assert (m[:, 6] // 9 != m[:, 7] // 9).all() and (m[:, 4] >= 6).all()
    assert (m[:, 9] >= m[:, 8]).all()
    x = a[:, :512].reshape(-1, 2, 256)
    assert (x[:, :, 193] == 1).all() and (x[:, :, 208:210] == 0).all()
    assert np.allclose(x[:, :, 200] * 54, m[:, 2:3]) and np.allclose(
        x[:, :, 214] * 26, m[:, 6:8]
    )
    assert (x[:, 1, 216] == 0.25).all() and (
        x[:, 1, [80, 84, 85, 89]] >= x[:, 0, [80, 84, 85, 89]]
    ).all()
    z = a[:, 524:].reshape(-1, 3, 32)
    same = z[:, 2, 28] == 0
    assert np.array_equal(z[same, 1], z[same, 2])
    y, _ = labels(a)
    assert np.array_equal(y[:, :, 2], y[:, :, 1] > 0)
    assert np.array_equal(y[:, :, 3], y[:, :, 1] >= 6)
    assert np.array_equal(y[:, :, 4], y[:, :, 5] > 0)
    return a


def summary(a, walls):
    y, _ = labels(a)

    def group(b):
        d = b[:, 1:] - b[:, :1]
        return {
            "n": len(b),
            "totals": b.sum(0).tolist(),
            "different": (d[:, :, 0] != 0).sum(0).tolist(),
            "delta": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
        }

    masks = {
        "all": np.ones(len(a), bool),
        "six": a[:, 516] == 6,
        "seven": a[:, 516] == 7,
        "eight_plus": a[:, 516] >= 8,
        "pair_rich": a[:, 517] >= 4,
        "single": a[:, 523] == 1,
        "improved": a[:, 521] > a[:, 520],
    }
    out = {k: group(y[m]) for k, m in masks.items() if m.sum() > 1}
    g = out["all"]
    expand = [
        k + 1
        for k, (count, d) in enumerate(zip(g["different"], g["delta"], strict=True))
        if count >= 500 and d[6] > 0 and d[3] > 0 and d[4] <= 0.01
    ]
    return {
        "columns": COLS,
        "walls": walls,
        "order": ["762", "once", "repeat"],
        "groups": out,
        "expand": expand,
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
    print("probe", len(read(b / "probe1.raw", 158400000, 128)))
    folder = ROOT / "closed-suit-check"
    info = {
        "first": 158401000,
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
    g = result["groups"]["all"]
    print(g["n"], g["different"], result["expand"], result["seconds"])
    print(np.array(g["totals"]).astype(int))

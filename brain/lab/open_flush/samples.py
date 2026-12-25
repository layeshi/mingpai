"""Factor first-chow disagreements and later same-suit play on training walls."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "open-flush-bin/collect"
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
    "now_chow",
    "deal_big",
    "deal_small",
    "ordinary",
]


def labels(a):
    z = a[:, 524:].reshape(-1, 4, 32).astype("d")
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
        ],
        axis=2,
    )
    return y, z[:, :, 8:24]


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 652)
    assert np.isfinite(a).all()
    m = a[:, 512:524].astype(int)
    wall = m[:, 0] + 158000000
    assert np.array_equal(m, a[:, 512:524])
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(m[:, 1], wall % 4) and (m[:, 6:8] == 2).any(1).all()
    assert np.array_equal(m[:, 8], m[:, 9] == m[:, 10])
    x = a[:, :512].reshape(-1, 2, 256)
    assert (
        np.array_equal(x[:, :, 192:200], np.eye(8)[m[:, 6:8]])
        and (x[:, :, 208] == 0).all()
    )
    assert np.allclose(x[:, :, 200] * 54, m[:, 2:3]) and (x[:, :, 209] == 0).all()
    z = a[:, 524:].reshape(-1, 4, 32)
    same = m[:, 8] == 1
    assert np.array_equal(z[same, ::2], z[same, 1::2])
    assert np.array_equal(z[:, :2, 29], z[:, 2:, 29])
    assert not (z[:, :, 29] > (z[:, :, 26] == 1)).any()
    for j in (0, 1):
        unchanged = z[:, j + 2, 28] == 0
        assert np.array_equal(z[unchanged, j, :28], z[unchanged, j + 2, :28])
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

    same = a[:, 520] == 1
    masks = {
        "all": np.ones(len(a), bool),
        "same": same,
        "different": ~same,
        "762_chow_only": a[:, 519] != 2,
        "b14_chow_only": a[:, 518] != 2,
        "both_chow_different": ~same & (a[:, 518] == 2) & (a[:, 519] == 2),
        "at_least_six": a[:, 516] >= 6,
        "below_six": a[:, 516] < 6,
    }
    out = {k: group(y[m]) for k, m in masks.items() if m.sum() > 1}
    g = out["all"]
    expand = [
        k + 1
        for k, (count, d) in enumerate(zip(g["different"], g["delta"], strict=True))
        if count >= 500 and d[6] > 0 and d[9] > 0
    ]
    return {
        "columns": COLS,
        "walls": walls,
        "order": ["762", "opening", "after", "both"],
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
    print("probe", len(read(b / "probe1.raw", 158000000, 128)))
    folder = ROOT / "open-flush-check"
    info = {
        "first": 158001000,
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
    g = result["groups"]["all"]
    print(g["n"], g["different"], result["expand"], result["seconds"])
    print(np.array(g["totals"]).astype(int))

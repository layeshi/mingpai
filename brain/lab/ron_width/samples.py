"""Audit taking a wider high hand wait, including its discard risk."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save
from small_loss.samples import labels
from small_loss.samples import summary as matched

ROOT = Path("build/b15")
BINARY = ROOT / "ron-width-bin/collect"


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 604)
    assert np.isfinite(a).all()
    m = a[:, 512:520].astype(int)
    assert np.array_equal(m, a[:, 512:520])
    wall = m[:, 0] + 157350000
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
    assert ((a[:, 85] > 0) & (a[:, 341] > a[:, 85])).all()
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
    result = matched(a, walls)
    result["expand"] = bool(
        result["positions"] >= 300
        and result["different"] >= 100
        and max(row[10] for row in result["delta"]) > 0
    )
    preserves = a[:, 336] - a[:, 341] >= a[:, 80] - a[:, 85]
    risk = a[:, 328] > a[:, 72]
    packs = a[:, 516] > 0
    masks = {
        "kept": preserves,
        "lost": ~preserves,
        "risk_up": risk,
        "risk_flat_or_down": ~risk,
        "melded": packs,
        "closed": ~packs,
    }
    result["groups"] = {
        k: matched(a[m], walls) for k, m in masks.items() if m.sum() >= 2
    }
    for g in result["groups"].values():
        del g["expand"]
    return result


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
    print("probe", len(read(b / "probe1.raw", 157350000, 128)))
    folder = ROOT / "ron-width-check"
    info = {
        "first": 157351000,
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

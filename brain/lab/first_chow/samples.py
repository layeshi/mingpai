"""Measure the first chow decision, grouping only by information available at that point."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pair_gate.samples import COLS, labels
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "first-chow-bin/collect"


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 608)
    assert np.isfinite(a).all()
    m = a[:, 512:521].astype(int)
    assert np.array_equal(m, a[:, 512:521])
    wall = m[:, 0] + 155450000
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(m[:, 1], wall % 4)
    assert np.isin(m[:, [2, 7, 8]], [0, 1]).all()
    assert (a[:, 194] == 1).all() and (a[:, 448] == 1).all()
    assert np.allclose(a[:, 200] * 54, m[:, 5])
    assert np.array_equal(a[:, 208] * 4, m[:, 6])
    assert np.array_equal(a[:, 341] > 0, m[:, 8])
    y, c = labels(a)
    assert np.array_equal(y[:, :, 3], y[:, :, 1] >= 6)
    assert np.array_equal(y[:, :, 4], y[:, :, 5] > 0)
    assert np.array_equal(y[:, :, 2], y[:, :, 1] > 0)
    assert np.array_equal(y[:, :, 3], y[:, :, 9:].max(2))
    z = a[:, -1] == 0
    assert np.array_equal(y[z, 1], y[z, 2]) and np.array_equal(c[z, 1], c[z, 2])
    return a


def summary(a):
    def part(b):
        y, _ = labels(b)
        y = np.concatenate(
            [
                y,
                (y[:, :, 3] - y[:, :, 7])[:, :, None],
                (y[:, :, 2] - y[:, :, 3] - y[:, :, 6] + y[:, :, 7])[:, :, None],
            ],
            axis=2,
        )
        d = y[:, 1:] - y[:, :1]
        return {
            "n": len(b),
            "totals": y.sum(0).tolist(),
            "delta": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
            "different": int((d[:, 0, 0] != 0).sum()),
            "later": int((b[:, -1] > 0).sum()),
        }

    groups = {
        "all": np.ones(len(a), bool),
        "pairs2": a[:, 515] <= 2,
        "pairs3": a[:, 515] == 3,
        "pairs4": a[:, 515] >= 4,
        "pure": a[:, 514] == 1,
        "mixed": a[:, 514] == 0,
        "ordinary_wait": a[:, 519] == 1,
        "big_wait": a[:, 520] == 1,
        "no_ordinary_wait": a[:, 519] == 0,
        "late": a[:, 517] <= 16,
        "early": a[:, 517] > 16,
    }
    return {
        "order": ["762", "pass", "no_chow"],
        "columns": COLS + ["big_ron", "small_ron"],
        "groups": {k: part(a[g]) for k, g in groups.items() if g.sum() > 1},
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
    print("probe", len(read(b / "probe1.raw", 155450000, 128)))
    folder = ROOT / "first-chow-check"
    info = {
        "first": 155451000,
        "count": 8192,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    result = summary(load(folder))
    check(folder, start)
    r = result["groups"]["all"]
    result["expand"] = r["n"] >= 1000 and r["different"] >= 500 and r["delta"][0][3] > 0
    result["seconds"] = monotonic() - start
    save(folder / "summary.json", result)
    print(r["n"], r["different"], result["expand"], result["seconds"])
    print(np.round(np.array(r["delta"])[:, :6], 6))

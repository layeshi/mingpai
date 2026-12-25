"""Measure the first disagreement over a response, grouping only by information available at that point."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pair_gate.samples import COLS, labels
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "claim-reward-bin/collect"


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 608)
    assert np.isfinite(a).all()
    m = a[:, 512:519].astype(int)
    assert np.array_equal(m, a[:, 512:519])
    wall = m[:, 0] + 155720000
    assert ((first <= wall) & (wall < first + n)).all() and (
        np.diff(wall) > 0
    ).all()
    assert np.array_equal(m[:, 1], wall % 4)
    assert np.array_equal(
        m[:, 2], np.where(m[:, 3] == 0, 1, np.where(m[:, 4] == 0, 2, 3))
    )
    assert np.array_equal(a[:, 192:200], np.eye(8)[m[:, 3]])
    assert np.array_equal(a[:, 448:456], np.eye(8)[m[:, 4]])
    assert ((a[:, 519] >= 2.799) & (a[:, 519] <= 14.001)).all()
    assert np.allclose(a[:, 200] * 54, m[:, 5]) and np.array_equal(
        a[:, 208] * 4, m[:, 6]
    )
    assert np.all(a[:, 225].astype("d") + a[:, 227] < a[:, 481].astype("d") + a[:, 483])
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
        "take": a[:, 514] == 1,
        "decline": a[:, 514] == 2,
        "change": a[:, 514] == 3,
        "new_chow": (a[:, 514] == 1) & (a[:, 516] == 2),
        "new_pung": (a[:, 514] == 1) & (a[:, 516] == 3),
        "skip_chow": (a[:, 514] == 2) & (a[:, 515] == 2),
        "skip_pung": (a[:, 514] == 2) & (a[:, 515] == 3),
        "below_7": a[:, 519] < 7,
        "above_7": a[:, 519] >= 7,
    }
    return {
        "order": ["794_fixed_opening", "once", "repeat"],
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
    print("probe", len(read(b / "probe1.raw", 155720000, 128)))
    folder = ROOT / "claim-reward-check"
    info = {
        "first": 155721000,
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
    result["expand"] = (
        r["n"] >= 500
        and r["different"] >= 200
        and any(row[3] > 0 for row in r["delta"])
    )
    result["seconds"] = monotonic() - start
    save(folder / "summary.json", result)
    print(r["n"], r["different"], result["expand"], result["seconds"])
    print(np.round(np.array(r["delta"])[:, :6], 6))

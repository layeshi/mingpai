"""Measure whole paths after exposed chows preclude all three high-paying shapes."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "ordinary-bin/collect"
COLS = [
    "plain",
    "win",
    "high",
    "deal",
    "cost",
    "self",
    "big_self",
    "paid_self",
    "net",
    "actions",
]
FIRST = 155360000
HELD = FIRST + 65536 - 8192


def read(p, first, n):
    a = np.fromfile(p, "f").reshape(n, 60)
    assert np.isfinite(a).all() and np.array_equal(a, a.astype(int))
    seeds = np.arange(first, first + n)
    assert np.array_equal(a[:, 0].astype(int) + 155350000, seeds)
    assert np.array_equal(a[:, 1], seeds % 4) and np.isin(a[:, 2], [0, 1]).all()
    trigger = a[:, 2] == 1
    assert (a[trigger, 4] >= 2).all() and (a[trigger, 5] >= 1).all()
    z = a[:, 10:].reshape(n, 5, 10)
    assert np.array_equal(z[:, :, 1], z[:, :, 0] > 0) and np.array_equal(
        z[:, :, 2], z[:, :, 0] >= 6
    )
    assert np.array_equal(z[:, :, 3], z[:, :, 4] > 0)
    assert not z[trigger, :, 2].any() and (z[trigger, :, 9] >= 1).all()
    assert (z[~trigger] == z[~trigger, :1]).all()
    return a


def summary(a):
    z = a[:, 10:].reshape(-1, 5, 10).astype("d")
    trigger = a[:, 2] == 1

    def summarize(y):
        d = y - y[:, :1]
        return {
            "n": len(y),
            "means": y.mean(0).tolist(),
            "delta": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(y))).tolist(),
        }

    return {
        "columns": COLS,
        "order": ["762", "794", "B13", "B14", "698"],
        "all": summarize(z),
        "trigger": summarize(z[trigger]),
        "different": int((np.ptp(z[:, :, 8], 1) > 0).sum()),
        "unchanged_totals": z[~trigger, 0].sum(0).tolist(),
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
    print("probe", int(read(b / "probe1.raw", 155350000, 128)[:, 2].sum()))
    if len(sys.argv) == 1:
        first, n, tag = 155351000, 8192, "ordinary-check"
    else:
        assert sys.argv[1:] == ["--train"]
        p = ROOT / "ordinary-check"
        r = json.loads((p / "summary.json").read_text())
        assert r["trigger"]["n"] >= 500 and r["different"] >= 200
        assert digest(BINARY) == json.loads((p / "plan.json").read_text())["binary"]
        first, n, tag = FIRST, 65536, "ordinary"
    folder = ROOT / tag
    info = {
        "first": first,
        "count": n,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    a = load(folder)
    if first == FIRST:
        train = summary(a[: HELD - first])
        result = {
            "train": train,
            "held": summary(a[HELD - first :]),
            "first_held": HELD,
        }
    else:
        train = result = summary(a)
    result["seconds"] = monotonic() - start
    check(folder, start)
    save(folder / "summary.json", result)
    print(train["trigger"]["n"], train["different"], result["seconds"])
    print(np.round(np.array(train["all"]["delta"])[:, [8, 1, 3, 4, 5]], 6))

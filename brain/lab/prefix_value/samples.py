"""Decompose full score differences by successive changes on the comparison path."""

import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shard_training import check, collect, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "prefix-value-bin/collect"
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
    "small_deal",
    "big_deal",
    "flush_ron",
    "chow_flush_ron",
    "credit",
    "paid_self",
    "show",
]
GROUPS = [
    "start",
    "win",
    "kong",
    "closed_chow",
    "later_chow",
    "closed_pung",
    "later_pung",
    "closed_early",
    "closed_late",
    "chow_suit_early",
    "chow_suit_late",
    "other_early",
    "other_late",
]


def read(path, first, n):
    a = np.fromfile(path, np.int32).reshape(-1, 28)
    assert np.array_equal(a[:, 0] % 4, a[:, 1])
    ends = a[:, 5] == -1
    start = a[:, 3] == 0
    assert np.array_equal(start, np.r_[True, ends[:-1]]) and ends[-1]
    assert np.array_equal(a[start, 0], np.repeat(np.arange(first, first + n), 2))
    assert np.array_equal(a[start, 2], np.tile([14, 794], n))
    assert np.array_equal(a[start, 12:][::2], a[start, 12:][1::2])
    assert (a[ends, 5:12] == -1).all()
    assert (np.diff(a[:, 4])[~ends[:-1]] > 0).all()
    assert (np.diff(a[:, 3])[~ends[:-1]] == 1).all()
    assert (np.diff(a[:, [0, 2]], axis=0)[~ends[:-1]] == 0).all()
    z = a[:, 12:]
    assert np.array_equal(z[:, 0], z[:, 13] + z[:, 15] - z[:, 5] - z[:, 14])
    assert np.array_equal(z[:, 3], z[:, 6] + z[:, 7]) and np.array_equal(
        z[:, 4], z[:, 9] + z[:, 10]
    )
    assert np.array_equal(z[:, 2], z[:, 13] > 0) and np.array_equal(
        z[:, 4], z[:, 5] > 0
    )
    return a


def classify(a):
    assert (a[:, 5] >= 0).all()
    x, y = a[:, 9:11].T
    opened = (a[:, 6] > 0).astype(int)
    kind = np.where(opened == 0, 0, np.where((a[:, 7] == 1) & (a[:, 8] == 1), 1, 2))
    g = np.select(
        [
            (x == 7) | (y == 7),
            (x == 6) | (y == 6),
            np.isin(x, [4, 5]) | np.isin(y, [4, 5]),
            (x == 2) | (y == 2),
            (x == 3) | (y == 3),
            (x == 1) & (y == 1),
        ],
        [0, 1, 2, 3 + opened, 5 + opened, 7 + 2 * kind + (a[:, 5] < 28)],
        default=-1,
    )
    assert (g >= 0).all()
    return g


def summary(a, first, n):
    start = a[:, 3] == 0
    ends = a[:, 5] == -1
    old = a[start, 12:]
    new = a[ends, 12:]
    steps = a[~ends]
    d = np.diff(a[:, 12:], axis=0)[~ends[:-1]]
    g = classify(steps)
    result = {}
    for i, name in enumerate(["B14", "794"]):
        who = steps[:, 2] == [14, 794][i]
        total = new[i::2] - old[i::2]
        rows = np.zeros((n, len(GROUPS), len(COLS)), np.int64)
        np.add.at(rows, (steps[who, 0] - first, g[who]), d[who])
        assert np.array_equal(total, rows.sum(1))

        def metrics(z, count):
            v = z.sum(0)
            return {
                "decisions": int(count),
                "walls_nonzero": int((z[:, 0] != 0).sum()),
                "totals": v.tolist(),
                "per_wall": z.mean(0).tolist(),
                "se": (z.std(0, ddof=1) / np.sqrt(n)).tolist(),
                "attack": bool(count >= 200 and v[0] > 0 and v[6] > 0),
                "defense": bool(count >= 200 and v[0] > 0 and v[9] < 0 and v[10] <= 0),
            }

        result[name] = {
            "from": old[i::2].sum(0).tolist(),
            "to": new[i::2].sum(0).tolist(),
            "total": metrics(total, who.sum()),
            "groups": {
                key: metrics(rows[:, j], (who & (g == j)).sum())
                for j, key in enumerate(GROUPS)
            },
        }
    return {"first": first, "walls": n, "columns": COLS, "results": result}


def load(folder, info, hashes):
    items = []
    for k in range(info["first"], info["first"] + info["count"], 64):
        p = folder / f"{k}.raw"
        assert digest(p) == hashes[p.name]
        items.append(read(p, k, 64))
    return np.concatenate(items)


if __name__ == "__main__":
    import json

    start = monotonic()
    check(ROOT, start)
    b = BINARY.parent
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    smoke = summary(read(b / "probe1.raw", 158800000, 128), 158800000, 128)
    print("probe", [d["total"]["decisions"] for d in smoke["results"].values()])
    folder = ROOT / "prefix-value-check"
    info = {
        "first": 158801000,
        "count": 16384,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    collect(folder, BINARY, info, read)
    a = load(folder, info, json.loads((folder / "samples.json").read_text())["hashes"])
    doc = summary(a, info["first"], info["count"])
    check(folder, start)
    doc["seconds"] = monotonic() - start
    save(folder / "summary.json", doc)
    for key, r in doc["results"].items():
        print(key, r["total"]["totals"])
        for tag, z in r["groups"].items():
            if z["attack"] or z["defense"]:
                print(key, tag, z["decisions"], z["totals"])

"""Pool only matching fixed versions on separate development batches, by physical wall."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_contrast import parent
from train_regional import digest, parse, save


def read(path):
    return json.loads(path.read_text())


def decompose(raw):
    net, win, deal, cost, high, kong, check, show, bird = raw[:, 2:11].T
    plain = net - show - bird
    assert (
        not (kong.any() or check.any())
        and np.isin(plain, [0, 1, 3, 6, 18, -1, -6]).all()
    )
    assert np.array_equal(plain > 0, win) and np.array_equal(plain >= 6, high)
    assert (plain[deal == 1] < 0).all() and (
        net[deal == 1] - show[deal == 1] + cost[deal == 1] == 0
    ).all()
    fields = {
        "net": net,
        "win": win,
        "high": high,
        "deal": deal,
        "cost": cost,
        "show": show,
        "bird": bird,
        "plain": plain,
        "small_ron": plain == 1,
        "small_self": plain == 3,
        "big_ron": plain == 6,
        "big_self": plain == 18,
        "deal_small": (plain == -1) & (deal == 1),
        "deal_big": (plain == -6) & (deal == 1),
        "paid_self_small": (plain == -1) & (deal == 0),
        "paid_self_big": (plain == -6) & (deal == 0),
    }
    return {k: v.reshape(-1, 4).mean(1) for k, v in fields.items()}


def assemble(root):
    records = []
    parts = []
    walls = set()
    for f in sorted(root.glob("*/comparison.json")):
        meta = read(f)
        if meta["rule"] != "cs" or parent() not in meta["items"]:
            continue
        j = meta["items"].index(parent())
        first, count = meta["first"], meta["count"]
        assert 180000000 <= first < first + count <= 200000000
        assert walls.isdisjoint(range(first, first + count))
        walls.update(range(first, first + count))
        folder = f.parent
        paths = [
            folder / f"cs-candidate-{j}.tsv.gz",
            folder / "reference/cs-base-B14.tsv.gz",
            folder / "reference/cs-base-B13.tsv.gz",
        ]
        assert digest(paths[0]) == meta["tables"][paths[0].name]
        batch = [
            np.asarray(parse(gzip.decompress(p.read_bytes()), first, count))
            for p in paths
        ]
        assert all(np.array_equal(a[:, :2], batch[0][:, :2]) for a in batch)
        assert all(np.array_equal(a[:, 9], batch[0][:, 9]) for a in batch)
        records.append(np.stack(batch))
        parts.append(
            {
                "folder": folder.name,
                "index": j,
                "first": first,
                "count": count,
                "tables": [digest(p) for p in paths],
            }
        )
    data = np.concatenate(records, axis=1)
    cols = [decompose(a) for a in data]
    result = {
        "parts": parts,
        "games": data.shape[1],
        "order": ["762", "B14", "B13"],
        "measures": {},
    }
    for k in cols[0]:
        u, b, c = [m[k] for m in cols]
        result["measures"][k] = {
            "means": [u.mean(), b.mean(), c.mean()],
            "vs14": (u - b).mean(),
            "paired_se": float((u - b).std(ddof=1) / np.sqrt(len(walls))),
        }
    result["gain"] = cols[0]["net"].mean() / cols[1]["net"].mean() - 1
    return result


if __name__ == "__main__":
    root = Path("brain/evidence/b15")
    result = assemble(root)
    save(root / "fixed-762.json", result)
    print(result["games"], result["gain"])
    for k, v in result["measures"].items():
        print(k, np.round(v["means"], 5), round(v["vs14"], 5), round(v["paired_se"], 5))

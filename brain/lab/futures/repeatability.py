"""Repeatability of label differences. This never supplies actions to any player."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futures.collect import POINTS, ROOT, check, digest, read, save, split


def training(folder):
    m = json.loads((folder / "plan.json").read_text())
    assert m["first"] == 154120000 and m["batch"] == 32
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    rows = []
    for k in range(m["first"], 154140480, m["batch"]):
        p = folder / f"{k}.raw"
        assert digest(p) == hashes[p.name]
        a = read(p, k, m["batch"])
        rows.append(a[(a[:, 232:235] == 0).all(1)])
    a = np.concatenate(rows)
    assert a[:, 224].max() < 40480 and np.all(a[:, 232:235] == 0)
    return a


def groups(a, b, n, old):
    assert np.array_equal(np.repeat(a[b, 224], n), a[:, 224])
    assert np.all(np.diff(a[b, 224]) > 0)
    k = a[:, 231].astype(int)

    def any_kind(*kinds):
        return np.maximum.reduceat(np.isin(k, kinds), b)

    # The ready-hand bins only use the original player's own post-discard waits.
    z = np.full(len(b), "discards", dtype="<U24")
    z[a[old, 80] > 0] = "ready"
    z[a[old, 85] > 0] = "big_ready"
    z[a[b, 202] == 1] = "post_call"
    z[any_kind(2)] = "chow"
    z[any_kind(3)] = "pung"
    z[any_kind(4, 5)] = "replacement"
    z[any_kind(6)] = "win"
    return z


def inspect(a):
    b, n, old = split(a)
    z = groups(a, b, n, old)
    y = a[:, 236:268].astype("d").reshape(-1, 4, 8)
    plain = y @ POINTS
    win = y[:, :, :4].sum(2)
    high = y[:, :, 1] + y[:, :, 3]
    deal = y[:, :, 4] + y[:, :, 5]
    cost = deal + 5 * y[:, :, 5]
    data = np.stack(
        (plain, win, high, deal, cost, y[:, :, 3], y[:, :, 1], a[:, 268:]), axis=-1
    )
    specs = {
        "plain": plain,
        "balanced": plain
        + 1.5 * win
        + 4 * high
        - 6 * deal
        - 0.6 * cost
        + 1.5 * y[:, :, 3],
    }
    out = {
        "columns": [
            "plain",
            "win",
            "high",
            "deal",
            "cost",
            "big_self",
            "big_ron",
            "net",
        ],
        "positions": len(old),
        "actions": len(a),
    }
    for name, score in specs.items():
        folds = []
        for j in range(4):
            idx = [k for k in range(4) if k != j]
            val = score[:, idx].sum(1)
            top = np.maximum.reduceat(val, b)
            pick = np.minimum.reduceat(
                np.where(val == np.repeat(top, n), np.arange(len(a)), len(a)), b
            )
            pick[top == val[old]] = old[top == val[old]]
            assert np.array_equal(a[pick, 224], a[old, 224])
            assert np.all(val[pick] >= val[old])
            delta = data[pick] - data[old]
            folds.append(
                np.column_stack([pick != old, delta[:, idx].mean(1), delta[:, j]])
            )
        avg = np.mean(folds, axis=0)
        out[name] = {}
        for label in ["all", *np.unique(z)]:
            q = avg if label == "all" else avg[z == label]
            m = q.mean(0)
            s = q.std(0, ddof=1) / np.sqrt(len(q))
            out[name][str(label)] = {
                "positions": len(q),
                "change": float(m[0]),
                "three": m[1:9].tolist(),
                "fourth": m[9:].tolist(),
                "se_fourth": s[9:].tolist(),
            }
            print(
                name,
                label,
                len(q),
                np.round(m[[0, 1, 9, 10, 11, 12, 14, 15]], 5),
                round(s[9], 5),
            )
    return out


if __name__ == "__main__":
    started = monotonic()
    folder = ROOT / "futures-train"
    check(folder, started)
    doc = inspect(training(folder))
    doc.update(
        {
            "input": digest(folder / "samples.json"),
            "first": 154120000,
            "count": 20480,
            "training_only": True,
            "seconds": monotonic() - started,
        }
    )
    check(folder, started)
    save(Path("brain/evidence/b15/futures-train/repeatability.json"), doc)

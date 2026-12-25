"""Assess last-discard consistency on old training snapshots only."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, save

ROOT = Path("build/b15")
DEST = ROOT / "inverse-play"
EXE = DEST / "check"


def stats(a):
    x = a[:, 5:].reshape(-1, 17, 2)
    value = x[:, :, 0]
    compatible = x[:, :, 1]
    assert np.isin(compatible, [0, 1]).all()
    report = {
        "hands": len(a),
        "real": int(compatible[:, 0].sum()),
        "sampled_rate": float(compatible[:, 1:].mean()),
        "levels": [],
    }
    for factor in (1, 3, 9):
        q = value + compatible * np.log(factor)
        q -= q.max(1, keepdims=True)
        loss = np.log(np.exp(q).sum(1)) - q[:, 0]
        top = (q[:, 0] == 0) / (q == 0).sum(1)
        if factor == 1:
            reference = loss
        # The three opponents in a snapshot share a single wall.
        _, idx = np.unique(a[:, 0], return_inverse=True)
        delta = loss - reference
        cluster = np.bincount(idx, weights=delta - delta.mean())
        se = (
            np.linalg.norm(cluster)
            / len(a)
            * np.sqrt(len(cluster) / (len(cluster) - 1))
        )
        report["levels"].append(
            {
                "factor": factor,
                "loss": float(loss.mean()),
                "top": float(top.mean()),
                "delta": float(delta.mean()),
                "se": float(se),
            }
        )
    return report


def run(first, n, name):
    folder = ROOT / "belief"
    start = monotonic()
    check(DEST, start)
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    rows = []
    for k in range(first, first + n, 500):
        f = folder / f"{k}.raw"
        assert digest(f) == hashes[f.name]
        path = DEST / f"{k}.txt"
        with path.open("x") as out:
            subprocess.run(
                [EXE, str(k), f], stdout=out, timeout=check(DEST, start), check=True
            )
        a = np.loadtxt(path)
        assert a.shape[1] == 39 and np.array_equal(
            a[:, 1].reshape(-1, 3), np.tile(np.arange(3), (len(a) // 3, 1))
        )
        rows.append(a)
    a = np.concatenate(rows)
    history = a[a[:, 3] >= 0]
    report = {
        "first": first,
        "count": n,
        "all": len(a),
        "with_history": stats(history),
        "base": stats(history[history[:, 2] == 0]),
        "other": stats(history[history[:, 2] == 1]),
        "exe": digest(EXE),
        "manifest": digest(folder / "samples.json"),
        "seconds": monotonic() - start,
    }
    check(DEST, start)
    save(DEST / f"{name}.json", report)
    for key in ("base", "other", "with_history"):
        r = report[key]
        print(
            key,
            r["hands"],
            r["real"],
            round(r["sampled_rate"], 4),
            [(round(b["loss"], 5), round(b["top"], 5)) for b in r["levels"]],
        )
    assert report["base"]["real"] == report["base"]["hands"]
    return report


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run(151000000, 2000, "pilot")
    else:
        assert sys.argv[1:] == ["--held"]
        p = json.loads((DEST / "pilot.json").read_text())
        assert p["exe"] == digest(EXE) and p["base"]["hands"] == p["base"]["real"]
        run(151060000, 4000, "held")

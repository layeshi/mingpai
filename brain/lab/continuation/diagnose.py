"""Resumable player-view study of the closest high-paying completions."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, save


def collect(binary, first, count, batch, out, start, workers=8):
    if not 1 <= workers <= 8:
        raise ValueError("worker limit")
    spec = {
        "first": first,
        "count": count,
        "batch": batch,
        "workers": workers,
        "seconds": 3600,
        "binary": digest(binary),
    }
    if out.exists():
        assert json.loads((out / "plan.json").read_text()) == spec
    else:
        out.mkdir()
        save(out / "plan.json", spec)

    def job(i):
        timeout = check(out, start)
        p = out / f"{i}.raw"
        if not p.exists():
            tmp = p.with_suffix(".part")
            subprocess.run(
                [binary, str(i), str(batch), tmp], timeout=timeout, check=True
            )
            tmp.replace(p)
        return p.name, digest(p)

    with ThreadPoolExecutor(workers) as pool:
        hashes = dict(pool.map(job, range(first, first + count, batch)))
    assert digest(binary) == spec["binary"]
    save(out / "samples.json", {"hashes": hashes, "seconds": monotonic() - start})
    return [out / k for k in hashes]


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 24)
    w = a[:, 0].astype(int) + 153300000
    assert (
        np.isfinite(a).all()
        and w.min() >= first
        and w.max() < first + n
        and np.all(w % 4 == a[:, 1])
    )
    assert np.isin(a[:, 2], [0, 1]).all() and np.all(a[:, 8] >= a[:, 9])
    group = w * 2 + a[:, 2].astype(int)
    assert np.all(np.diff(group) >= 0)
    idx = np.flatnonzero(a[:, 3] == 0)
    sizes = np.diff(np.r_[idx, len(a)])
    assert np.all(np.diff(group[idx]) > 0)
    assert np.array_equal(a[:, 3], np.arange(len(a)) - np.repeat(idx, sizes))
    assert np.array_equal(a[:, 18:], np.repeat(a[idx, 18:], sizes, axis=0))
    assert np.isin(a[:, 8:10], [1, 2, 3, 6]).all()
    return a


def summary(a):
    diff = a[:, 8] > a[:, 9]

    def one(g):
        x = a[g]
        b, idx = np.unique(x[:, 0], return_index=True)
        return {
            "choices": len(x),
            "games": len(b),
            "means_net_win_high_loss": x[idx, 19:23].mean(0, dtype="d").tolist()
            if len(b)
            else None,
        }

    masks = {
        "all": np.ones(len(a), bool),
        "defer": diff,
        "give_up": diff & (a[:, 8] == 6),
        "live": diff & (a[:, 9] == 1),
        "need_two": diff & (a[:, 9] == 2),
        "need_three": diff & (a[:, 9] == 3),
        "play": diff & (a[:, 6] == 1),
        "pass": diff & (a[:, 6] == 0),
        "claim": diff & np.isin(a[:, 6], [2, 3]),
        "low_risk": diff & (a[:, 14] <= 0.01),
    }
    for k, label in enumerate(["pungs", "pairs", "flush"]):
        masks[label] = diff & (a[:, 11] == k)
    return {name: one(g) for name, g in masks.items()}


if __name__ == "__main__":
    start = monotonic()
    root = Path("build/b15")
    probe = read(root / "continuation-bin/probe.raw", 153290000, 128)
    out = root / "retreat"
    files = collect(Path(sys.argv[1]), 153300000, 8000, 125, out, start)
    a = np.concatenate([read(p, 153300000 + 125 * i, 125) for i, p in enumerate(files)])
    report = {k: summary(a[a[:, 2] == j]) for j, k in enumerate(("762", "794"))}
    save(out / "summary.json", report)
    print(len(probe), len(a))
    for k, v in report.items():
        print(k, {m: (u["choices"], u["games"]) for m, u in v.items()})

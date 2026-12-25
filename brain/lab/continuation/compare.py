"""One triad per wall at the first opportunity for a high-value continuation."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from diagnose import check, collect, digest, save


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 360)
    assert np.isfinite(a).all()
    if not len(a):
        return a
    m = a[:, 256:264].astype(int)
    assert np.array_equal(m, a[:, 256:264])
    s, seat, i, j, size, left, d, k = m.T
    s = s + 153320000
    assert (
        np.all(np.diff(s) > 0)
        and first <= s.min()
        and s.max() < first + n
        and np.array_equal(seat, s % 4)
    )
    assert np.all((i >= 0) & (j >= 0) & (i < size) & (j < size) & (i != j))
    assert (
        np.array_equal(left, a[:, 245])
        and np.array_equal(d, a[:, 238])
        and np.all(d < a[:, 230])
    )
    assert np.array_equal(np.eye(3)[k], a[:, 250:253]) and np.isin(d, [1, 2, 3]).all()
    end = a[:, 264:].reshape(-1, 3, 32)
    assert np.all(end[:, :2, 25] == 0) and np.array_equal(
        end[:, :, 25], end[:, :, 26:29].sum(2)
    )
    same = end[:, 2, 25] == 0
    assert np.array_equal(end[same, 1, :], end[same, 2, :])
    assert np.isin(end[:, :, [1, 2, 3, 5, 6, 7]], [0, 1]).all() and np.all(
        end[:, :, 2] <= end[:, :, 1]
    )
    return a


def report(a):
    y = a[:, 264:].reshape(-1, 3, 32)

    def assess(g):
        stats = {"n": int(g.sum()), "further": int((y[g, 2, 25] > 0).sum())}
        for i, k in [(1, "once"), (2, "repeat")]:
            d = y[g, i].astype("d") - y[g, 0]
            stats[k] = {
                "change": d[:, :8].mean(0).tolist(),
                "full": float(d[:, 24].mean()),
                "se": float(d[:, 24].std(ddof=1) / np.sqrt(len(d))),
            }
        return stats

    groups = {
        "all": np.ones(len(a), bool),
        "one": a[:, 262] == 1,
        "two": a[:, 262] == 2,
        "three": a[:, 262] == 3,
        "pungs": a[:, 263] == 0,
        "pairs": a[:, 263] == 1,
        "flush": a[:, 263] == 2,
        "safer": a[:, 253] <= 0.01,
        "early": a[:, 245] >= 30,
    }
    return {k: assess(v) for k, v in groups.items() if v.sum() >= 2}


def run(binary):
    start = monotonic()
    root = Path("build/b15")
    probe = root / "continuation-bin/recheck.raw"
    subprocess.run(
        [binary, "153310000", "128", probe], check=True, timeout=check(root, start)
    )
    assert digest(probe) == digest(root / "continuation-bin/contrast.raw")
    print("probe", len(read(probe, 153310000, 128)), flush=True)
    out = root / "retreat-compare"
    paths = collect(binary, 153320000, 64000, 125, out, start)
    rows = [read(p, 153320000 + i * 125, 125) for i, p in enumerate(paths)]
    summary = {
        "probe": digest(probe),
        "train": report(np.concatenate(rows[:480])),
        "held": report(np.concatenate(rows[480:])),
    }
    save(out / "outcomes.json", summary)
    for s in ("train", "held"):
        for k, v in summary[s].items():
            print(
                s,
                k,
                v["n"],
                v["further"],
                v["once"]["full"],
                v["repeat"]["full"],
                v["repeat"]["se"],
            )


if __name__ == "__main__":
    run(Path(sys.argv[1]))

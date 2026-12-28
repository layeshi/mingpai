"""Check conditional-discard control variables against complete paired outcomes."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, digest, generate, save


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 512)
    assert np.isfinite(a).all()
    offset, seat, step, i, j, n, k, l, left = a[:, 448:457].astype(int).T
    seed = offset + 153200000
    assert (
        seed.min() >= first
        and seed.max() < first + count
        and np.all(np.diff(seed) >= 0)
    )
    assert np.array_equal(seed % 4, seat) and np.all(
        (i != j) & (i >= 0) & (i < n) & (j >= 0) & (j < n)
    )
    assert np.array_equal(a[:, 192:200], np.eye(8)[k]) and np.array_equal(
        a[:, 416:424], np.eye(8)[l]
    )
    assert np.allclose(a[:, 200] * 54, left) and np.array_equal(a[:, 200], a[:, 424])
    assert np.array_equal(step, np.r_[0, np.diff(seed) == 0]) and not np.any(
        step[1:] * step[:-1]
    )
    y = a[:, 464:480].reshape(-1, 8)
    net, win, big, deal, cost, self_draw, high_draw, paid = y.T
    assert np.isin(y[:, [1, 2, 3, 5, 6, 7]], [0, 1]).all() and np.all(
        win + deal + paid <= 1
    )
    assert (
        np.array_equal(high_draw, big * self_draw)
        and np.all(big <= win)
        and np.all(self_draw <= win)
    )
    assert np.array_equal(cost > 0, deal > 0)
    assert np.all(net[paid > 0] < 0)
    other = (win == 0) & (paid == 0)
    assert np.array_equal(net[other], -cost[other])
    assert np.all(net[win > 0] > 0)
    assert np.all(net[big > 0] >= 6)
    return a, int(Path(str(path) + ".checked").read_text())


def assess(a, split):
    y = (a[:, 472:480] - a[:, 464:472]).astype("d")
    x = a[:, 480:].astype("d")
    report = {}
    for label, idx in [("immediate", 16), ("release", 24), ("ready", 32)]:
        z = x[:, :idx]
        d = z[:split]
        coef = np.linalg.solve(d.T @ d + np.eye(idx) * 0.5, -d.T @ y[:split])
        held = y[split:]
        adjusted = held + z[split:] @ coef
        report[label] = {
            "coef": coef.tolist(),
            "before": held.var(0).tolist(),
            "after": adjusted.var(0).tolist(),
            "raw_mean": held.mean(0).tolist(),
            "corrected_mean": adjusted.mean(0).tolist(),
        }
        print(label, held.var(0).round(5), adjusted.var(0).round(5), flush=True)
    return report


def run(binary):
    start = monotonic()
    root = Path("build/b15")
    path = root / "td-bin/release-again.raw"
    subprocess.run(
        [binary, "153190000", "128", path], check=True, timeout=check(root, start)
    )
    p, m = read(path, 153190000, 128)
    assert digest(path) == digest(root / "td-bin/release.raw") and m == int(
        (root / "td-bin/release.raw.checked").read_text()
    )
    print("probe", len(p), m, flush=True)
    folder = root / "release"
    files = generate(binary, [], 153200000, 64000, 250, folder, start, workers=8)
    groups = []
    data = []
    for i, f in enumerate(files):
        check(folder, start)
        a, n = read(f, 153200000 + 250 * i, 250)
        groups.append({"rows": len(a), "checked": n, "held": i >= 240})
        data.append(a)
    split = sum(len(a) for a in data[:240])
    info = assess(np.concatenate(data), split)
    save(
        folder / "report.json",
        {
            "parts": groups,
            "probe": digest(path),
            "probe_checked": m,
            "analysis": info,
            "train": split,
            "checks": sum(g["checked"] for g in groups),
            "seconds": monotonic() - start,
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))

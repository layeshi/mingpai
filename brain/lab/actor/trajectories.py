"""Collect on-policy choices. True scores and events are labels only."""

import sys
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, digest, generate, save


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 240)
    assert np.isfinite(a).all()
    m = a[:, 224:232].astype(int)
    assert np.array_equal(m, a[:, 224:232])
    offset, seat, step, index, size, kind, left, _score = m.T
    wall = offset + 153000000
    assert (
        np.all(np.diff(wall) >= 0)
        and first <= wall.min()
        and wall.max() < first + count
    )
    assert np.array_equal(seat, wall % 4) and np.all(
        (index >= 0) & (index < size) & (size >= 2)
    )
    assert np.array_equal(a[:, 192:200], np.eye(8)[kind]) and np.allclose(
        left, 54 * a[:, 200]
    )
    start = np.flatnonzero(step == 0)
    n = np.diff(np.r_[start, len(a)])
    assert start[0] == 0 and np.all(np.diff(wall[start]) > 0)
    assert np.array_equal(step, np.arange(len(a)) - np.repeat(start, n))
    assert np.array_equal(a[:, 231:], np.repeat(a[start, 231:], n, axis=0))
    assert np.isin(a[:, 232:], [0, 1]).all() and np.all(a[:, 232:].sum(1) <= 1)
    return a, len(start)


def collect(binary):
    root = Path("build/b15")
    start = monotonic()
    check(root, start)
    a, n = read(root / "td-bin/pilot.raw", 152980000, 128)
    print("pilot", a.shape, n, flush=True)
    out = root / "trajectories"
    paths = generate(binary, [], 153000000, 64000, 250, out, start, workers=8)
    report = []
    for i, p in enumerate(paths):
        check(out, start)
        a, n = read(p, 153000000 + 250 * i, 250)
        report.append({"rows": len(a), "games": n, "held": i >= 240})
    save(
        out / "groups.json",
        {"parts": report, "probe": digest(root / "td-bin/pilot.raw")},
    )
    print("rows", sum(p["rows"] for p in report), monotonic() - start, flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))

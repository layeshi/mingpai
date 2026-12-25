"""Verify all legal branches of a single decision and estimate label dispersion."""

import json
import sys
from pathlib import Path
from time import monotonic, sleep

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, generate, save

ROOT = Path("build/b15")
POINTS = np.array([1, 6, 3, 18, -1, -6, -1, -6])


def split(a):
    b = np.flatnonzero(a[:, 229] == 0)
    return b, a[b, 228].astype(int), np.flatnonzero(a[:, 230])


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 272)
    assert len(a) and np.isfinite(a).all()
    m = a[:, 224:236].astype(int)
    assert np.array_equal(m, a[:, 224:236])
    wall, seat, target, left, count, index, chosen, kind = m[:, :8].T
    wall = wall + 154100000
    b, size, original = split(a)
    assert (
        first <= wall.min() and wall.max() < first + n and (np.diff(wall[b]) > 0).all()
    )
    assert np.array_equal(seat, wall % 4) and ((target >= 0) & (target < 12)).all()
    assert np.allclose(a[:, 200] * 54, left) and np.array_equal(
        a[:, 192:200], np.eye(8)[kind]
    )
    assert (kind < 7).all() and (count > 1).all() and np.isin(chosen, [0, 1]).all()
    assert np.array_equal(np.diff(np.r_[b, len(a)]), size)
    assert np.array_equal(index, np.arange(len(a)) - np.repeat(b, size))
    assert np.all(np.add.reduceat(chosen, b) == 1) and len(original) == len(b)
    assert np.abs(np.add.reduceat(a[:, 96:192], b, axis=0)).max() < 1.0e-4
    for c in [0, 1, 2, 3, 4, 8, 9, 10, 11]:
        assert np.array_equal(m[:, c], np.repeat(m[b, c], size))
    y = a[:, 236:268].reshape(-1, 4, 8)
    assert np.isin(y, [0, 1]).all() and (y.sum(2) <= 1).all()
    assert np.isin(m[:, 8:11], range(6)).all() and ((m[:, 8:11] > 0).sum(1) <= 1).all()
    assert np.array_equal(a[:, 268:], a[:, 268:].astype(int))
    return a


def describe(a):
    b, n, old = split(a)
    events = a[:, 236:268].reshape(-1, 4, 8)

    def compare(v):
        d = v - np.repeat(v[old], n, axis=0)

        # Each decision contributes the mean over its non-reference actions.
        def avg(x):
            return float(np.mean(np.add.reduceat(x, b) / (n - 1)))

        full = avg((d * d).mean(1))
        four = avg(d.mean(1) ** 2)
        noise = avg(d.var(1, ddof=1))
        return {
            "one": full,
            "four": four,
            "within": noise,
            "between": full - noise,
            "future_variation": avg((np.ptp(d, axis=1) > 0).astype(float)),
        }

    return {
        "groups": len(b),
        "actions": len(a),
        "settlements": 4 * len(a),
        "base_opponents": int((a[b, 232:235].sum(1) == 0).sum()),
        "legal": a[:, 192:200].sum(0).tolist(),
        "chosen": a[old, 192:200].sum(0).tolist(),
        "net": compare(a[:, 268:].astype("d")),
        "plain": compare(events @ POINTS),
        "win": compare(events[:, :, :4].sum(2)),
        "high": compare(events[:, :, [1, 3]].sum(2)),
        "deal": compare(events[:, :, 4:6].sum(2)),
    }


def load(folder):
    meta = json.loads((folder / "plan.json").read_text())
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = []
    for k in range(meta["first"], meta["first"] + meta["count"], meta["batch"]):
        path = folder / f"{k}.raw"
        assert hashes[path.name] == digest(path)
        parts.append(read(path, k, meta["batch"]))
    return np.concatenate(parts)


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    libs = ROOT / "futures-bin"
    assert digest(libs / "probe1.raw") == digest(libs / "probe2.raw")
    print("probe", describe(read(libs / "probe1.raw", 154100000, 128)))
    folder = ROOT / "futures-pilot"
    folder.mkdir()
    generate(
        libs / "collect",
        [],
        154110000,
        1536,
        32,
        ROOT / "futures-pilot-a",
        start,
        workers=2,
    )
    while not Path("brain/evidence/b15/position-repeat/recheck.json").exists():
        check(folder, start)
        sleep(3)
    check(folder, start)
    generate(
        libs / "collect",
        [],
        154111536,
        2560,
        32,
        ROOT / "futures-pilot-b",
        start,
        workers=8,
    )
    report = describe(
        np.concatenate([load(ROOT / ("futures-pilot-" + letter)) for letter in "ab"])
    )
    report["probe_hash"] = digest(libs / "probe1.raw")
    report["seconds"] = monotonic() - start
    check(folder, start)
    save(folder / "report.json", report)
    print(report)

"""Check every legal branch and measure one-step bootstrap targets on played-out hands."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futures.collect import POINTS, ROOT, check, digest, generate, save

FIRST = 154660000
HELD = 154721440


def split(a):
    b = np.flatnonzero(a[:, 228] == 0)
    return b, a[b, 227].astype(int), np.flatnonzero(a[:, 229])


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 280)
    assert np.isfinite(a).all()
    m = a[:, 224:240].astype(int)
    assert np.array_equal(a[:, 224:240], m)
    offset, seat, target, size, index, chosen, left = m[:, :7].T
    wall = offset + 154650000
    b, n, old = split(a)
    assert (
        first <= wall.min()
        and wall.max() < first + count
        and np.all(np.diff(wall[b]) > 0)
    )
    assert np.array_equal(seat, wall % 4) and np.all((target >= 0) & (target < 16))
    assert (size >= 2).all() and np.array_equal(np.diff(np.r_[b, len(a)]), n)
    assert np.array_equal(index, np.arange(len(a)) - np.repeat(b, n))
    assert (
        np.isin(chosen, [0, 1]).all()
        and np.all(np.add.reduceat(chosen, b) == 1)
        and len(old) == len(b)
    )
    assert np.allclose(left, a[:, 200] * 54) and (a[:, 204] == 0).all()
    assert (
        np.isin(m[:, 7:10], [0, 2, 3, 5, 6]).all()
        and ((m[:, 7:10] > 0).sum(1) <= 1).all()
    )
    assert np.array_equal(m[:, 10], (wall < FIRST) | (wall >= HELD))
    assert np.isin(m[:, 11:15], [0, 1]).all()
    assert np.array_equal(
        m[:, [0, 1, 2, 3, 6, 7, 8, 9, 10]],
        np.repeat(m[b][:, [0, 1, 2, 3, 6, 7, 8, 9, 10]], n, axis=0),
    )
    q = a[:, 240:272].reshape(-1, 4, 8)
    assert (
        (q >= 0).all()
        and (q.sum(2) <= 1.000001).all()
        and (a[:, 272:].sum(1) <= 1).all()
    )
    assert (
        np.isin(q[m[:, 11:15] == 1], [0, 1]).all() and np.isin(a[:, 272:], [0, 1]).all()
    )
    direct = (m[:, 10] == 1) & (m[:, 11] == 1)
    assert np.array_equal(q[direct, 0], a[direct, 272:])
    assert (a[m[:, 10] == 0, 272:] == 0).all() and (a[m[:, 10] == 0, 239] == 0).all()
    return a


def describe(a):
    b, n, _ = split(a)
    report = {
        "actions": len(a),
        "groups": len(b),
        "terminal": int(a[:, 235:239].sum()),
        "base": int((a[b, 231:234].sum(1) == 0).sum()),
        "selfplay": int((a[b, 231:234] == 6).any(1).sum()),
    }
    if np.all(a[:, 234] == 1):
        true = a[:, 272:] @ POINTS
        z = a[:, 240:272].reshape(-1, 4, 8) @ POINTS
        for label, y in [
            ("zero", np.zeros_like(true)),
            ("original", z[:, 0]),
            ("repeat_only", z[:, 1:].mean(1)),
            ("average", z.mean(1)),
        ]:
            e = y - true
            d = e - np.repeat(np.add.reduceat(e, b) / n, n)
            report[label] = float((np.add.reduceat(d * d, b) / n).mean())
    return report


def load(folder):
    plan = json.loads((folder / "plan.json").read_text())
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = []
    for k in range(plan["first"], plan["first"] + plan["count"], plan["batch"]):
        f = folder / f"{k}.raw"
        assert digest(f) == hashes[f.name]
        parts.append(read(f, k, plan["batch"]))
    return np.concatenate(parts)


if __name__ == "__main__":
    start = monotonic()
    b = ROOT / "bellman-bin"
    check(ROOT, start)
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("pilot", describe(read(b / "probe1.raw", 154650000, 128)))
    if len(sys.argv) == 1:
        first, count, tag = 154651000, 2048, "bellman-check"
    else:
        assert sys.argv[1:] == ["--train"]
        pilot = ROOT / "bellman-check"
        r = json.loads((pilot / "summary.json").read_text())
        assert r["average"] < r["zero"] and json.loads(
            (pilot / "plan.json").read_text()
        )["binary"] == digest(b / "collect")
        first, count, tag = FIRST, 65536, "bellman"
    folder = ROOT / tag
    generate(b / "collect", [], first, count, 64, folder, start, workers=8)
    a = load(folder)
    if tag == "bellman":
        cut = np.searchsorted(a[:, 224], HELD - 154650000)
        report = {
            "train": describe(a[:cut]),
            "held": describe(a[cut:]),
            "first_held": HELD,
        }
    else:
        report = describe(a)
    check(folder, start)
    report["seconds"] = monotonic() - start
    save(folder / "summary.json", report)
    print(report)

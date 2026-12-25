"""Audit passive, ordered pung availability. Never count a marker as a game payout."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, generate, save

ROOT = Path("build/b15")


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 1092)
    x = a[:, 12:876].reshape(-1, 27, 32)
    y = a[:, 876:].reshape(-1, 27, 8)
    m = a[:, :12]
    assert (
        np.isfinite(a).all()
        and np.array_equal(m, m.astype(int))
        and np.array_equal(y, y.astype(int))
    )
    wall = m[:, 0].astype(int) + 154160000
    assert (
        first <= wall.min() and wall.max() < first + count and np.all(np.diff(wall) > 0)
    )
    assert np.array_equal(wall % 4, m[:, 1])
    assert np.array_equal(x[:, :, 0] == 0, y[:, :, 0])
    assert (y[:, :, 1].sum(1) == 1).all() and np.array_equal(y[:, :, 0].sum(1), m[:, 6])
    assert np.array_equal(
        (np.cumsum(y[:, :, 0], axis=1) * y[:, :, 1]).sum(1), m[:, 5] + 1
    )
    assert (y[y[:, :, 0] == 0] == 0).all() and (y[:, :, 2] <= m[:, 7, None]).all()
    assert (y[:, :, 3] <= m[:, 8, None]).all() and np.isin(
        y[:, :, [0, 1, 4, 5, 6, 7]], [0, 1]
    ).all()
    assert np.array_equal(y[:, :, 4] + y[:, :, 5], y[:, :, 2] > 0) and np.all(
        y[:, :, 6] <= (y[:, :, 2] > 0)
    )
    assert np.array_equal(
        x[:, :, :5].argmax(2).sum(1) + 3 * m[:, 3], np.full(len(m), 14)
    )
    return a


def summary(a):
    y = a[:, 876:].reshape(-1, 27, 8)
    mask = y[:, :, 0] > 0
    old = y[:, :, 1] > 0
    win = y[:, :, 2] > 0
    any_win = win.any(1)
    all_win = (win | ~mask).all(1)
    return {
        "groups": len(a),
        "alternatives": int(mask.sum()),
        "any": int(any_win.sum()),
        "all": int(all_win.sum()),
        "changes": int((any_win & ~all_win).sum()),
        "original": int(win[old].sum()),
        "original_self": int(y[:, :, 4][old].sum()),
        "missed": int((any_win & ~win[old]).sum()),
        "current_waits": int(y[:, :, 6].sum()),
    }


def load(folder):
    plan = json.loads((folder / "plan.json").read_text())
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = []
    for k in range(plan["first"], plan["first"] + plan["count"], plan["batch"]):
        p = folder / f"{k}.raw"
        assert digest(p) == hashes[p.name]
        parts.append(read(p, k, plan["batch"]))
    return np.concatenate(parts)


if __name__ == "__main__":
    start = monotonic()
    b = ROOT / "pung-window-bin"
    check(ROOT, start)
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("pilot", summary(read(b / "probe1.raw", 154160000, 128)))
    if len(sys.argv) == 1:
        first, count, tag = 154161000, 8192, "pung-window-check"
    else:
        assert sys.argv[1:] == ["--train"]
        assert (
            json.loads((ROOT / "pung-window-check/summary.json").read_text())["changes"]
            >= 200
        )
        first, count, tag = 154180000, 131072, "pung-window"
    folder = ROOT / tag
    generate(b / "collect", [], first, count, 128, folder, start, workers=8)
    a = load(folder)
    if tag == "pung-window":
        i = np.searchsorted(a[:, 0], 142880)
        result = {
            "train": summary(a[:i]),
            "held": summary(a[i:]),
            "first_held": 154302880,
        }
    else:
        result = summary(a)
    result["seconds"] = monotonic() - start
    check(folder, start)
    save(folder / "summary.json", result)
    print(result)

"""Audit all matched transitions and validate against played-out alternative actions."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from collect import generate
from critic import POINTS, check, digest, forward, prob, save


def load_critic(folder):
    doc = json.loads((folder / "critic.json").read_text())
    params = [np.asarray(p, "f") for p in doc["parameters"]]
    assert digest(folder / "critic.bin") == doc["hash"]
    assert np.array_equal(
        np.fromfile(folder / "critic.bin", "f"),
        np.concatenate([x.ravel() for x in params]),
    )
    return params


def read(path, first, count, params):
    a = np.fromfile(path, "f").reshape(-1, 496)
    assert np.isfinite(a).all()
    m = a[:, 448:464].astype(int)
    assert np.array_equal(m, a[:, 448:464])
    offset, seat, step, i, j, n, k, l, left, complete, t, u = m[:, :12].T
    wall = offset + 153100000
    assert (
        np.all(np.diff(wall) >= 0)
        and first <= wall.min()
        and wall.max() < first + count
    )
    assert np.array_equal(seat, wall % 4) and np.all(
        (i != j) & (i >= 0) & (i < n) & (j >= 0) & (j < n)
    )
    assert np.array_equal(a[:, 192:200], np.eye(8)[k]) and np.array_equal(
        a[:, 416:424], np.eye(8)[l]
    )
    assert np.array_equal(a[:, 200], a[:, 424]) and np.allclose(left, 54 * a[:, 200])
    assert np.array_equal(complete, (wall < 153100000) | (wall >= 153138000))
    start = np.flatnonzero(step == 0)
    sizes = np.diff(np.r_[start, len(a)])
    assert start[0] == 0 and np.all(np.diff(wall[start]) > 0)
    assert np.array_equal(step, np.arange(len(a)) - np.repeat(start, sizes))
    assert np.array_equal(t, step + 1 == np.repeat(sizes, sizes))
    assert np.array_equal(a[:, 480:488], np.repeat(a[start, 480:488], sizes, axis=0))
    assert np.isin(a[:, 480:], [0, 1]).all() and np.all(a[complete == 0, 488:] == 0)
    assert np.all(a[:, 464:] >= 0) and np.all(
        a[:, 464:].reshape(-1, 8).sum(1) <= 1.00001
    )
    assert np.array_equal(a[t == 1, 464:472], a[t == 1, 480:488])
    ended = (complete == 1) & (u == 1)
    assert np.array_equal(a[ended, 472:480], a[ended, 488:])
    pos = np.flatnonzero(t == 0)
    pred = prob(forward(a[pos + 1, :224], params)[2])
    diff = abs(pred - a[pos, 464:472]).max()
    assert diff < 0.0001, diff
    return a, {
        "games": len(start),
        "rows": len(a),
        "terminal": [int(t.sum()), int(u.sum())],
        "max_error": float(diff),
    }


def stats(a):
    est = (a[:, 472:480] - a[:, 464:472]) @ POINTS
    actual = (a[:, 488:] - a[:, 480:488]) @ POINTS

    def one(g):
        return {
            "rows": int(g.sum()),
            "estimated": float(est[g].mean()),
            "observed": float(actual[g].mean()),
            "mse": float(np.square(est[g] - actual[g]).mean()),
            "zero": float(np.square(actual[g]).mean()),
        }

    return {
        "overall": one(np.ones(len(a), bool)),
        "alternative_predicted_better": one(est > 0.1),
        "discards": one((a[:, 454] == 1) & (a[:, 455] == 1)),
    }


def collect(binary):
    root = Path("build/b15")
    start = monotonic()
    source = root / "trajectories"
    params = load_critic(source)
    args = [str(source / "critic.bin")]
    probe = root / "td-bin/check.raw"
    subprocess.run(
        [binary, *args, "153090000", "128", probe],
        check=True,
        timeout=check(root, start),
    )
    _x, details = read(probe, 153090000, 128, params)
    print("pilot", details, flush=True)
    folder = root / "transitions"
    files = generate(binary, args, 153100000, 40000, 250, folder, start, workers=8)
    report = []
    held = []
    for i, path in enumerate(files):
        check(folder, start)
        a, r = read(path, 153100000 + i * 250, 250, params)
        report.append(r)
        if i >= 152:
            held.append(a)
    load_critic(source)
    save(
        folder / "groups.json",
        {
            "parts": report,
            "probe": digest(probe),
            "pilot": details,
            "critic": digest(source / "critic.bin"),
        },
    )
    info = stats(np.concatenate(held))
    save(folder / "held.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))

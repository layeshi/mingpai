"""Require exact agreement on the historical decision before joining extra inputs."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futures.collect import ROOT, check, digest, generate, load, read, save, split


def join(flat, a):
    b, n, _ = split(a)
    assert len(flat) == 864 * len(b) + 232 * len(a)
    assert np.isfinite(flat).all()
    starts = 864 * np.arange(len(b)) + 232 * b
    board = flat[starts[:, None] + np.arange(864)].reshape(-1, 27, 32)
    pos = np.repeat(starts + 864 - 232 * b, n) + 232 * np.arange(len(a))
    rows = flat[pos[:, None] + np.arange(232)]
    assert np.array_equal(rows[:, :231], a[:, :231])
    t = rows[:, 231].astype(int)
    assert np.array_equal(t, rows[:, 231]) and ((t >= 0) & (t < 27)).all()
    assert np.array_equal(t, np.rint(a[:, 214] * 26))
    assert (board[:, :, :5].sum(2) == 1).all() and (board[:, :, 5:10].sum(2) == 1).all()
    decision = np.repeat(np.arange(len(b)), n)
    chosen = board[decision, t]
    assert np.array_equal(chosen[:, :5].argmax(1), 4 * a[:, 216])
    assert np.array_equal(chosen[:, 5:10].argmax(1), 4 * a[:, 217])
    assert np.allclose(chosen[:, 22:27], a[:, 219:224] * [12, 12, 12, 12, 5])
    return board, t


def data(folder):
    meta = json.loads((folder / "plan.json").read_text())
    assert (meta["first"], meta["count"], meta["batch"]) == (154120000, 24576, 128)
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = []
    for seed in range(154120000, 154144576, 128):
        path = folder / f"{seed}.raw"
        assert hashes[path.name] == digest(path)
        parts.append(np.fromfile(path, "f"))
    a = load(ROOT / "futures-train")
    board, t = join(np.concatenate(parts), a)
    return a, board, t


if __name__ == "__main__":
    start = monotonic()
    folder = ROOT / "tiles"
    check(folder, start)
    probe = ROOT / "tiles-bin/probe.raw"
    board, t = join(
        np.fromfile(probe, "f"), read(ROOT / "futures-bin/probe1.raw", 154100000, 128)
    )
    print("probe", len(board), len(t))
    generate(
        ROOT / "tiles-bin/replay", [], 154120000, 24576, 128, folder, start, workers=8
    )
    a, board, t = data(folder)
    check(folder, start)
    result = {
        "groups": len(board),
        "actions": len(t),
        "sample_hash": digest(ROOT / "futures-train/samples.json"),
        "probe": digest(probe),
        "seconds": monotonic() - start,
    }
    save(folder / "join.json", result)
    print(result)

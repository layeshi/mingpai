"""Compare one observed opposing pung with a legal pass, without changing the evaluator."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, collect, digest, save


def read_turns(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 392)
    m = a[:, 320:328].astype(int)
    assert np.isfinite(a).all() and np.array_equal(m, a[:, 320:328])
    offset, seat, caller, t, left, packs, post, held = m.T
    w = offset + 153710000
    assert first <= w.min() and w.max() < first + n and np.all(np.diff(w) > 0)
    assert (
        np.array_equal(w % 4, seat)
        and np.isin(caller, [1, 2, 3]).all()
        and np.all(t % 3 != 1)
    )
    assert (
        np.all((left >= 1) & (left <= 53) & (packs <= 4))
        and np.isin(post, [0, 1]).all()
    )
    assert np.isin(held, [1, 2]).all() and (a[:, 193] == 1).all()
    assert np.allclose(a[:, 200] * 54, left)
    ctx = a[:, 224:320].reshape(-1, 3, 32)
    assert (ctx[:, :, 16:19] == np.eye(3)[None, :, :]).all()
    assert (ctx[:, :, 31] == 1).all()
    y = a[:, 328:].reshape(-1, 2, 32)
    assert (
        np.isin(y[:, :, [1, 2, 3, 5, 6, 7, 27]], [0, 1]).all()
        and (y[:, :, 2] <= y[:, :, 1]).all()
    )
    assert np.array_equal(y[:, :, 25] > 0, y[:, :, 27] > 0)
    return a


def report(a):
    which = a[:, 322]
    end = a[:, 328:].reshape(-1, 2, 32).astype("d")
    diff = end[:, 0] - end[:, 1]
    result = {}
    for j in (0, 1, 2, 3):
        g = which == j if j else np.ones(len(a), bool)
        d = diff[g][:, [24, 0, 1, 2, 3, 4, 5, 6, 7, 25, 26, 27, 28]]
        result[str(j)] = {
            "n": len(d),
            "mean": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
            "before_draw": end[g, :, 28].mean(0).tolist(),
        }
    return result


def run(binary):
    root = Path("build/b15")
    start = monotonic()
    probe = root / "table-bin/turns-replay.raw"
    subprocess.run(
        [binary, "153700000", "128", probe], timeout=check(root, start), check=True
    )
    assert digest(probe) == digest(root / "table-bin/turns.raw")
    print("pilot", len(read_turns(probe, 153700000, 128)), flush=True)
    out = root / "turn-effects"
    paths = collect(binary, 153710000, 4096, 64, out, start, workers=2)
    a = np.concatenate(
        [read_turns(p, 153710000 + i * 64, 64) for i, p in enumerate(paths)]
    )
    data = report(a)
    save(
        out / "comparison.json",
        {
            "probe": digest(probe),
            "groups": data,
            "columns": [
                "net",
                "plain",
                "win",
                "high",
                "loss",
                "cost",
                "self",
                "big_self",
                "opponent_self",
                "my_draws",
                "other_draws",
                "draw_again",
                "before_draw",
            ],
        },
    )
    for k, v in data.items():
        print(k, v["n"], np.round(v["mean"], 4), v["se"][0], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))

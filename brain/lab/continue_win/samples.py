"""One decision per wall with paired accept/pass and repeated continuations."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_balance import check, digest, generate, save

ROOT = Path("build/b15")


def trials(a):
    return a[:, 296:].reshape(-1, 4, 2, 9)


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 368)
    assert np.isfinite(a).all()
    m = a[:, 288:296].astype(int)
    assert np.array_equal(m, a[:, 288:296])
    wall, seat, actor, fan, left, op, tile, size = m.T
    wall = wall + 154340000
    assert (
        first <= wall.min() and wall.max() < first + count and (np.diff(wall) > 0).all()
    )
    assert (
        (seat != actor).all()
        and np.array_equal(seat, wall % 4)
        and np.isin(fan, [1, 6]).all()
    )
    assert (
        np.array_equal(fan == 6, a[:, 224])
        and np.allclose(left, 54 * a[:, 285])
        and (left > 0).all()
    )
    assert np.allclose(size, a[:, 287] * 6) and ((tile >= 0) & (tile < 27)).all()
    assert np.isin(op, [0, 2, 3, 4, 5, 6]).all()
    y = trials(a)
    assert np.array_equal(y, y.astype(int))
    assert np.isin(y[:, :, :, [1, 2, 3, 5, 6, 7]], [0, 1]).all()
    assert (y[:, :, :, 1] + y[:, :, :, 3] + y[:, :, :, 7] <= 1).all()
    assert np.array_equal(y[:, :, :, 2], y[:, :, :, 0] >= 6)
    assert np.array_equal(y[:, :, :, 3], y[:, :, :, 4] > 0)
    assert np.all(y[:, :, 0, :8] == y[:, :1, 0, :8])
    assert np.array_equal(y[:, 0, 0, 0], fan * y[:, 0, 0, 1])
    assert (y[:, :, 0, 5] == 0).all()
    return a


def describe(a):
    out = {"offered": len(a), "excluded": int((~np.isin(a[:, 293], [0, 6])).sum())}
    for k in [1, 6]:
        part = a[(a[:, 291] == k) & np.isin(a[:, 293], [0, 6])]
        y = trials(part).mean(1)
        old = part[:, 293] == 0
        d = y[:, 1] - y[:, 0]
        out[str(k)] = {
            "groups": len(part),
            "old_pass": int(old.sum()),
            "better": int((d[:, 0] > 0).sum()),
            "intercepted": int((y[:, 0, 1] == 0).sum()),
            "accept": y[:, 0].mean(0, dtype="d").tolist(),
            "pass": y[:, 1].mean(0, dtype="d").tolist(),
            "original": y[np.arange(len(y)), old.astype(int)]
            .mean(0, dtype="d")
            .tolist(),
            "net_se": float(d[:, 8].std(ddof=1) / np.sqrt(len(d))),
        }
    out["better"] = out["1"]["better"] + out["6"]["better"]
    return out


def load(folder):
    p = json.loads((folder / "plan.json").read_text())
    h = json.loads((folder / "samples.json").read_text())["hashes"]
    batches = []
    for k in range(p["first"], p["first"] + p["count"], p["batch"]):
        f = folder / f"{k}.raw"
        assert h[f.name] == digest(f)
        batches.append(read(f, k, p["batch"]))
    return np.concatenate(batches)


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = ROOT / "continue-bin"
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("pilot", read(b / "probe1.raw", 154340000, 128).shape)
    if len(sys.argv) == 1:
        first, count, tag = 154341000, 8192, "continue-win-check"
    else:
        assert sys.argv[1:] == ["--train"]
        assert (
            json.loads((ROOT / "continue-win-check/summary.json").read_text())["better"]
            >= 100
        )
        first, count, tag = 154360000, 98304, "continue-win"
    folder = ROOT / tag
    generate(b / "collect", [], first, count, 128, folder, start, workers=8)
    a = load(folder)
    if tag == "continue-win":
        i = np.searchsorted(a[:, 288], 110112)
        result = {
            "train": describe(a[:i]),
            "held": describe(a[i:]),
            "first_held": 154450112,
        }
    else:
        result = describe(a)
    check(folder, start)
    result["seconds"] = monotonic() - start
    save(folder / "summary.json", result)
    print(result)

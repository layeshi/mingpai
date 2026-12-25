"""Compare public hand estimates before looking at simulator-only labels."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import numpy as np
from check import DEST, ROOT, check, digest, save

BINARY = DEST / "evaluate"
SOURCE = DEST / "style.json"
FOLDER = ROOT / "inverse-new"
WEIGHT = FOLDER / "style.raw"
FIRST = 155241000
TOTAL = 8192
BATCH = 64
WORKERS = 6


def validate(path, first, n, tally):
    a = np.fromfile(path, "d").reshape(-1, 36)
    assert len(a) == 3 * tally[0] and np.isfinite(a).all() and sum(tally) == n
    assert np.all(a[:, 0] == np.repeat(a[::3, 0], 3))
    assert ((a[:, 0] >= first) & (a[:, 0] < first + n)).all() and (
        np.diff(a[::3, 0]) > 0
    ).all()
    assert np.array_equal(a[:, 1], a[:, 0] % 4)
    assert np.array_equal(a[:, 2], np.tile(np.arange(3), tally[0]))
    assert np.isin(a[:, 3], np.arange(6)).all()
    assert ((a[:, 3] > 0).reshape(-1, 3).sum(1) <= 1).all()
    assert (a[:, 5] >= 1).all() and (a[:, 6] >= a[:, 7]).all()
    assert ((a[:, 6:10] >= 0) & (a[:, 6:10] <= 1)).all()
    y = a[:, 12:].reshape(-1, 4, 6)
    assert np.all(y >= 0) and np.all(y[:, :, 1:5] <= 1)
    assert (y[:, :, 3] >= y[:, :, 4]).all()
    assert np.allclose(y[:, 0, 5], 32) and (y[:, :, 5] <= 32.00001).all()
    assert np.allclose(y[a[:, 9] == 0], y[a[:, 9] == 0, :1])
    assert np.allclose(y[a[:, 8] <= 0.8, 0], y[a[:, 8] <= 0.8, 2])
    assert np.allclose(y[a[:, 8] <= 0.5, 0], y[a[:, 8] <= 0.5, 3])
    return a


def compare(a):
    m = a[:, 12:].reshape(-1, 4, 6)
    d = m[:, 1:, :3] - m[:, :1, :3]
    _, group = np.unique(a[:, 0], return_inverse=True)
    mean = d.mean(0)
    g = np.zeros((group.max() + 1, 3, 3))
    np.add.at(g, group, d - mean)
    se = np.sqrt((g**2).sum(0) * len(g) / (len(g) - 1)) / len(a)
    return {
        "hands": len(a),
        "walls": len(g),
        "actual": a[:, 6:8].mean(0).tolist(),
        "mean": m.mean(0).tolist(),
        "delta": mean.tolist(),
        "se": se.tolist(),
    }


def run():
    start = monotonic()
    check(ROOT, start)
    FOLDER.mkdir()
    model = json.loads(SOURCE.read_text())
    assert model["advance"] == ["strict", "smooth"]
    w = np.array(model["coefficients"] + [model["offset"]], "d")
    assert len(w) == 145 and np.isfinite(w).all()
    w.tofile(WEIGHT)
    plan = {
        "first": FIRST,
        "count": TOTAL,
        "batch": BATCH,
        "workers": WORKERS,
        "style": digest(SOURCE),
        "weights": digest(WEIGHT),
        "binary": digest(BINARY),
        "seconds": 3600,
    }
    save(FOLDER / "plan.json", plan)

    def job(k, n=BATCH, tag=""):
        path = FOLDER / f"{k}{tag}.raw"
        assert not path.exists()
        data = subprocess.check_output(
            [BINARY, str(k), str(n), WEIGHT, path],
            text=True,
            timeout=check(FOLDER, start),
        ).split()
        assert len(data) == 5
        peak = float(data[4])
        tally = list(map(int, data[:4]))
        assert 0 < peak < 0.5
        a = validate(path, k, n, tally)
        return a, {
            "first": k,
            "count": n,
            "peak": peak,
            "tally": tally,
            "digest": digest(path),
        }

    one = job(155240000, 128, "a")
    two = job(155240000, 128, "b")
    assert one[1]["digest"] == two[1]["digest"] and np.array_equal(one[0], two[0])
    print("probe", one[1], two[1]["peak"])
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(job, range(FIRST, FIRST + TOTAL, BATCH)))
    a = np.concatenate([q for q, _ in results])
    assert np.all(np.diff(a[::3, 0]) > 0)
    assert plan["binary"] == digest(BINARY) and plan["weights"] == digest(WEIGHT)
    report = {
        "order": ["none", "always", "strict", "smooth"],
        "metrics": [
            "count_mse",
            "win_brier",
            "high_brier",
            "win_probability",
            "high_probability",
            "effective_samples",
        ],
        "probe": [one[1], two[1]],
        "all": compare(a),
        "base": compare(a[a[:, 3] == 0]),
        "other": compare(a[a[:, 3] > 0]),
        "late": compare(a[a[:, 4] <= 22]),
        "peak": max(q["peak"] for _, q in results),
        "counts": np.array([q["tally"] for _, q in results]).sum(0).tolist(),
        "seconds": monotonic() - start,
    }
    check(FOLDER, start)
    save(FOLDER / "samples.json", {"batches": [q for _, q in results]})
    save(FOLDER / "summary.json", report)
    for k in ("all", "base", "other", "late"):
        print(k, report[k]["hands"], np.round(report[k]["delta"], 8).tolist())
    print(report["peak"], report["counts"], report["seconds"])


if __name__ == "__main__":
    run()

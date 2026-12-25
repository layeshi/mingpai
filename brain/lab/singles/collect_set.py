"""Audit whole legal singleton sets and estimate within-table contrasts."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "continuation"))
from diagnose import check, collect, digest, save


def read(path, first, count):
    a = np.fromfile(path, "f").reshape(-1, 304)
    assert np.isfinite(a).all()
    meta = a[:, 256:272].astype(int)
    assert np.array_equal(meta, a[:, 256:272])
    w = meta[:, 0] + 154010000
    (
        seat,
        order,
        n,
        tile,
        original,
        groups,
        complete,
        packs,
        left,
        claimed,
        visible,
        eye,
        legal,
    ) = meta[:, 1:14].T
    assert (
        np.all(np.diff(w) >= 0)
        and first <= w.min()
        and w.max() < first + count
        and np.array_equal(w % 4, seat)
    )
    begin = np.flatnonzero(order == 0)
    length = n[begin]
    assert begin[0] == 0 and np.all(np.diff(w[begin]) > 0)
    assert np.array_equal(np.diff(np.r_[begin, len(a)]), length)
    assert np.array_equal(order, np.arange(len(a)) - np.repeat(begin, length))
    assert np.array_equal(w, np.repeat(w[begin], length))
    assert np.array_equal(n, np.repeat(length, length))
    assert np.all(
        (n >= 2)
        & (n <= legal)
        & (groups >= 3)
        & (groups >= complete)
        & (complete >= packs)
    )
    assert np.all((tile >= 0) & (tile < 27) & (visible >= 0) & (visible <= 3))
    assert np.all((order[1:] == 0) | (np.diff(tile) > 0))
    assert np.array_equal(eye, tile % 3 == 1)
    assert np.all(np.add.reduceat(original, begin) == 1)
    assert np.allclose(a[:, 200] * 54, left) and np.array_equal(claimed, a[:, 202])
    assert np.isin(a[:, [273, 274, 275, 277, 278, 279, 303]], [0, 1]).all()
    assert np.array_equal(a[:, 302] > 0, a[:, 273] > 0)
    assert np.array_equal(a[:, 302] == 6, a[:, 274] > 0)
    assert np.all((a[:, 298] <= n - 1) & (a[:, 299] <= a[:, 297]))
    assert np.array_equal(a[:, 298] > 0, a[:, 299] > 0)
    assert (a[:, 193] == 1).all()
    return a


def split(a):
    begin = np.flatnonzero(a[:, 258] == 0)
    n = a[begin, 259].astype(int)
    original = np.flatnonzero(a[:, 261] == 1)
    assert len(begin) == len(original) and np.all(
        (begin <= original) & (original < begin + n)
    )
    return begin, n, original


def argmax(scores, b, n):
    mask = scores == np.repeat(np.maximum.reduceat(scores, b), n)
    return np.minimum.reduceat(np.where(mask, np.arange(len(scores)), len(scores)), b)


def summary(a):
    b, n, old = split(a)
    y = a[:, [296, 272, 273, 274, 275, 276, 277, 278, 298, 300, 301]].astype("d")

    def estimate(delta):
        return {
            "mean": delta.mean(0).tolist(),
            "se": (delta.std(0, ddof=1) / np.sqrt(len(delta))).tolist(),
        }

    result = {
        "groups": len(b),
        "rows": len(a),
        "base": estimate(y[old]),
        "variation": int(
            (np.maximum.reduceat(y[:, 0], b) > np.minimum.reduceat(y[:, 0], b)).sum()
        ),
    }
    mean = np.add.reduceat(y, b, axis=0) / n[:, None]
    result["uniform"] = estimate(mean - y[old])
    for name, s in [
        ("mate", -a[:, 224]),
        ("triplet", -a[:, 225]),
        ("prior", a[:, 255]),
        ("defense", -a[:, 72] - 5 * a[:, 73]),
    ]:
        idx = argmax(s, b, n)
        result[name] = {"changed": int((idx != old).sum()), **estimate(y[idx] - y[old])}
    result["by_groups"] = {}
    for k in (3, 4, 5):
        m = np.minimum(5, a[b, 262]) == k
        if m.sum() > 1:
            result["by_groups"][str(k)] = {
                "n": int(m.sum()),
                "choices": int(n[m].sum()),
                "uniform": estimate((mean - y[old])[m]),
            }
    return result


def run(binary):
    root = Path("build/b15")
    start = monotonic()
    p = root / "singles-bin/repeat.raw"
    subprocess.run(
        [binary, "154000000", "128", p], timeout=check(root, start), check=True
    )
    assert digest(p) == digest(root / "singles-bin/check.raw")
    print("verified", len(read(p, 154000000, 128)), flush=True)
    out = root / "singles-probe"
    files = collect(binary, 154010000, 4096, 64, out, start, workers=2)
    a = np.concatenate([read(f, int(f.stem), 64) for f in files])
    report = summary(a)
    report["seconds"] = monotonic() - start
    report["probe"] = digest(p)
    report["columns"] = [
        "net",
        "plain",
        "win",
        "high",
        "deal",
        "cost",
        "self",
        "big_self",
        "retained_matches",
        "pung",
        "chow",
    ]
    save(out / "report.json", report)
    print(report["groups"], report["rows"], report["variation"])
    for name in ["base", "uniform", "mate", "triplet", "prior", "defense"]:
        r = report[name]
        print(name, r.get("changed"), np.round(r["mean"], 4), r["se"][0])


if __name__ == "__main__":
    run(Path(sys.argv[1]))

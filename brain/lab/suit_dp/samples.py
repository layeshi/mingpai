"""Check that short pure-suit routes improve both the proxy and actual payments."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pair_gate.samples import COLS, labels
from train_balance import check, digest, save

ROOT = Path("build/b15")
BINARY = ROOT / "suit-dp-bin/collect2"


def read(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 608)
    assert np.isfinite(a).all()
    m = a[:, 512:519].astype(int)
    assert np.array_equal(m, a[:, 512:519])
    wall = m[:, 0] + 155700000
    assert ((first <= wall) & (wall < first + n)).all() and (np.diff(wall) > 0).all()
    assert np.array_equal(m[:, 1], wall % 4)
    assert (
        np.isin(m[:, 2], [1, 2, 3]).all()
        and (m[:, 3] >= 1).all()
        and (m[:, 3] <= 3 + (m[:, 2] == 1)).all()
    )
    assert ((m[:, 4] > 0) & (m[:, 4] <= 12000)).all()
    assert np.allclose(a[:, 200] * 54, m[:, 5]) and np.array_equal(
        a[:, 208] * 4, m[:, 6]
    )
    assert (
        (a[:, 519] >= 0).all()
        and (a[:, 520] <= 3).all()
        and (a[:, 520] - a[:, 519] >= 0.004999).all()
    )
    assert np.array_equal(a[:, 449], m[:, 2] == 1)
    assert np.array_equal(a[:, 448], m[:, 2] == 2)
    assert np.array_equal(a[:, 450] + a[:, 451], m[:, 2] == 3)
    y, c = labels(a)
    assert np.array_equal(y[:, :, 3], y[:, :, 9]) and not y[:, :, 10:].any()
    assert np.array_equal(y[:, :, 3], y[:, :, 1] >= 6)
    assert np.array_equal(y[:, :, 4], y[:, :, 5] > 0)
    assert np.array_equal(y[:, :, 2], y[:, :, 1] > 0)
    z = a[:, -1] == 0
    assert np.array_equal(y[z, 1], y[z, 2]) and np.array_equal(c[z, 1], c[z, 2])
    return a


def summary(a):
    def part(b):
        y, _ = labels(b)
        d = y[:, 1:] - y[:, :1]
        return {
            "n": len(b),
            "totals": y.sum(0).tolist(),
            "delta": d.mean(0).tolist(),
            "se": (d.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
            "different": int((d[:, 0, 0] != 0).sum()),
            "later": int((b[:, -1] > 0).sum()),
            "proxy": b[:, 519:521].mean(0, dtype="d").tolist(),
        }

    groups = {
        "all": np.ones(len(a), bool),
        "discard": a[:, 514] == 1,
        "pass": a[:, 514] == 2,
        "call": a[:, 514] == 3,
    }
    return {
        "order": ["762", "once", "repeat"],
        "columns": COLS,
        "groups": {k: part(a[g]) for k, g in groups.items() if g.sum() > 1},
    }


if __name__ == "__main__":
    start = monotonic()
    check(ROOT, start)
    b = BINARY.parent
    assert digest(b / "probe1.raw") == digest(b / "probe2.raw")
    print("probe", len(read(b / "probe1.raw", 155700000, 128)))
    folder = ROOT / "suit-dp-check"
    folder.mkdir()
    first, n = 155701000, 8192
    info = {
        "first": first,
        "count": n,
        "workers": 8,
        "batch": 64,
        "seconds": 3600,
        "binary": digest(BINARY),
    }
    save(folder / "plan.json", info)

    def job(k):
        p = folder / f"{k}.raw"
        row = subprocess.check_output(
            [BINARY, str(k), "64", p], timeout=check(folder, start), text=True
        )
        searched, limited, peak = map(int, row.split())
        assert 0 <= limited <= searched and 0 < peak < 500000
        return read(p, k, 64), {
            "first": k,
            "digest": digest(p),
            "searched": searched,
            "limited": limited,
            "peak_us": peak,
        }

    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(job, range(first, first + n, 64)))
    assert digest(BINARY) == info["binary"]
    save(folder / "samples.json", {"shards": [row for _, row in data]})
    result = summary(np.concatenate([a for a, _ in data]))
    check(folder, start)
    r = result["groups"]["all"]
    result["expand"] = (
        r["n"] >= 250 and r["different"] >= 80 and any(row[3] > 0 for row in r["delta"])
    )
    result["seconds"] = monotonic() - start
    result["searched"] = sum(row["searched"] for _, row in data)
    result["limited"] = sum(row["limited"] for _, row in data)
    result["peak_us"] = max(row["peak_us"] for _, row in data)
    save(folder / "summary.json", result)
    print(r["n"], r["different"], result["expand"], result["seconds"])
    print(np.round(np.array(r["delta"])[:, :6], 6))

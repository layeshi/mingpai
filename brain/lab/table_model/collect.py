"""Audit per-table inputs and labels, keeping a complete wall split."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "continuation"))
from diagnose import check, collect, digest, save


def read(f, first, n):
    data = np.fromfile(f, "f").reshape(-1, 8 + 81 * 56)
    assert np.isfinite(data).all()
    m = data[:, :8].astype(int)
    assert np.array_equal(data[:, :8], m)
    w = m[:, 0] + 153600000
    assert w.min() >= first and w.max() < first + n and np.all(np.diff(w) > 0)
    assert np.array_equal(w % 4, m[:, 1])
    x = data[:, 8 : 8 + 81 * 48].reshape(-1, 3, 27, 48)
    y = data[:, 8 + 81 * 48 :].reshape(-1, 3, 27, 8)
    assert np.all(x[:, :, :, 46] == y[:, :, :, 0].sum(1, keepdims=True) + y[:, :, :, 7])
    assert np.all(y[:, :, :, 7] == y[:, 0:1, :, 7])
    assert np.array_equal(y[:, 0, :, 7].sum(1), m[:, 2] + 2)
    assert np.array_equal(x[:, :, :, :5].argmax(3), x[:, :, :, 46])
    assert np.array_equal(x[:, :, :, 5:10].argmax(3), x[:, :, :, 47])
    assert (x[:, :, :, 46] + x[:, :, :, 47] + 4 * x[:, :, :, 22] == 4).all()
    assert (y >= 0).all() and (y[:, :, :, 5].sum(2) <= 1.00001).all()
    assert np.isin(y[:, :, :, [1, 2, 3, 4, 6]], [0, 1]).all() and np.all(
        y[:, :, :, 2] <= y[:, :, :, 1]
    )
    assert (y[:, :, :, 3:5] == y[:, :, :, 1:3].max(2, keepdims=True)).all()
    return x, y, m


def run(binary):
    start = monotonic()
    root = Path("build/b15")
    p = root / "table-bin/repeat.raw"
    subprocess.run(
        [binary, "153590000", "128", p], timeout=check(root, start), check=True
    )
    assert digest(p) == digest(root / "table-bin/sample.raw")
    print("verified", read(p, 153590000, 128)[0].shape, flush=True)
    out = root / "joint-table"
    paths = collect(binary, 153600000, 96000, 250, out, start)
    parts = []
    for i, f in enumerate(paths):
        check(out, start)
        x, y, m = read(f, 153600000 + i * 250, 250)
        parts.append(
            {
                "count": len(m),
                "held": i >= 360,
                "waits": int(y[:, :, 0, 3].sum()),
                "hits": int((y[:, :, :, 1] * (x[:, :, :, 47] > 0)).sum()),
            }
        )
    save(
        out / "groups.json",
        {"parts": parts, "probe": digest(p), "seconds": monotonic() - start},
    )
    print("groups", sum(q["count"] for q in parts), monotonic() - start)


if __name__ == "__main__":
    run(Path(sys.argv[1]))

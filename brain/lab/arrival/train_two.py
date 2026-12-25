"""Counterfactual upper-hand improvements one turn before reaching a live wait."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "continuation"))
from diagnose import check, collect, digest, save
from learn import BIAS, LEVELS, regress


def read_pairs(path, first, n):
    a = np.fromfile(path, "f").reshape(-1, 328)
    assert np.isfinite(a).all()
    if not len(a):
        return a
    m = a[:, 256:264].astype(int)
    assert np.array_equal(m, a[:, 256:264])
    offset, s, i, j, size, left, packs, claimed = m.T
    wall = offset + 153530000
    assert first <= wall.min() and wall.max() < first + n and np.all(np.diff(wall) > 0)
    assert np.array_equal(wall % 4, s) and np.all(
        (i != j) & (i >= 0) & (j >= 0) & (i < size) & (j < size)
    )
    assert (
        np.all((left >= 4) & (left <= 53) & (packs >= 0) & (packs <= 4))
        and np.isin(claimed, [0, 1]).all()
    )
    assert np.allclose(a[:, 224:232], a[:, 216:224] - a[:, 104:112]) and np.all(
        a[:, 226] > 0.00199
    )
    y = a[:, 264:].reshape(-1, 32)
    assert np.isin(y[:, [1, 2, 3, 5, 6, 7]], [0, 1]).all() and np.all(
        y[:, 2] <= y[:, 1]
    )
    return a


def fit(a):
    a = a.astype("d")
    a[:, BIAS] = 1
    x = a[:, :256]
    delta = a[:, 296:] - a[:, 264:296]
    y = delta[:, :8]
    controls = delta[:, 8:24]
    held = a[:, 256] >= 45000
    fold = a[:, 256] // 9000
    pred = np.zeros((len(LEVELS), len(x), 8))
    for k in range(5):
        use = (fold != k) & ~held
        test = fold == k
        fits, _ = regress(x[use], y[use], controls[use])
        pred[:, test] = x[test] @ np.asarray(fits)
    err = np.square(pred[:, ~held] - y[~held]).mean(1)
    pick = err.argmin(0)
    oof = np.column_stack([pred[k, ~held, j] for j, k in enumerate(pick)])
    scale = ((oof * y[~held]).sum(0) / (oof**2).sum(0).clip(1.0e-10)).clip(0, 1)
    fits, c = regress(x[~held], y[~held], controls[~held])
    weights = np.column_stack([fits[k][:, j] for j, k in enumerate(pick)]) * scale
    p = x[held] @ weights
    actual = delta[held]

    def summary(g):
        return {
            "n": int(g.sum()),
            "full_sum": float(actual[g, 24].sum()),
            "change": actual[g, :8].sum(0).tolist(),
        }

    stats = {
        "total": summary(np.ones(len(actual), bool)),
        "net": summary(p[:, 0] > 0.05),
        "balance": summary(
            p[:, 0] + p[:, 1] + 3 * p[:, 2] - 4 * p[:, 3] - 0.4 * p[:, 4] > 0.05
        ),
        "zero_mse": np.square(actual[:, :8]).mean(0).tolist(),
        "mse": np.square(p - actual[:, :8]).mean(0).tolist(),
    }
    return {
        "train": int((~held).sum()),
        "held": stats,
        "index": pick.tolist(),
        "scale": scale.tolist(),
        "error": err.tolist(),
        "control": c.tolist(),
        "models": [{"weights": weights.T.tolist()}],
    }


def run(binary):
    start = monotonic()
    root = Path("build/b15")
    out = root / "prewait"
    probe = root / "continuation-bin/pairs-recheck.raw"
    subprocess.run(
        [binary, "153520000", "128", probe], timeout=check(root, start), check=True
    )
    assert digest(probe) == digest(root / "continuation-bin/pairs.raw")
    print("probe", len(read_pairs(probe, 153520000, 128)), flush=True)
    files = collect(binary, 153530000, 48000, 125, out, start)
    a = np.concatenate(
        [read_pairs(p, 153530000 + i * 125, 125) for i, p in enumerate(files)]
    )
    check(out, start)
    report = fit(a)
    report["probe"] = digest(probe)
    report["seconds"] = monotonic() - start
    lines = ["constexpr float csPrewait[1][8][256] = {", "{"]
    for row in report["models"][0]["weights"]:
        lines.append("{" + ",".join(f"{z:.8e}f" for z in row) + "},")
    lines.extend(["},", "};"])
    (out / "csPrewait.inc").write_text("\n".join(lines) + "\n")
    save(out / "csPrewait.json", report)
    print(report["train"], report["held"], report["seconds"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))

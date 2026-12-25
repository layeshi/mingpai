"""Least-squares temporal difference models using full Changsha decision histories."""

import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from train_balance import generate, save, digest, check


def history(path):
    a = np.fromfile(path, "f").reshape(-1, 265)
    if not len(a) or not np.isfinite(a).all() or a[-1, -1] != 0:
        raise ValueError(path)
    left = a[:, -1]
    if (
        (left < 0).any()
        or (left != np.rint(left)).any()
        or ((left[:-1] > 0) & (np.diff(left) != -1)).any()
    ):
        raise ValueError("non-contiguous steps")
    if (np.any(np.diff(a[:, 256:264], axis=0) != 0, axis=1) & (left[:-1] > 0)).any():
        raise ValueError("outcome changed within one game")
    return a


def read(folder):
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    for i, (name, h) in enumerate(sorted(files.items())):
        path = folder / name
        if digest(path) != h:
            raise ValueError(path)
        yield path, i >= len(files) - 16


def fit(folder, previous):
    begin = time.monotonic()
    paired = np.zeros((256, 264))
    hold = []
    for path, dev in read(previous):
        a = np.fromfile(path, "f").reshape(-1, 264)
        if dev:
            hold.append(a)
        else:
            paired += a[:, :256].T @ a
    hold = np.vstack(hold)
    gram = np.zeros((257, 257))
    equations = {k: np.zeros((257, 265)) for k in (1, 3, 0)}
    valid = []
    n = 0
    for path, dev in read(folder):
        check(folder, begin)
        a = history(path)
        if dev:
            valid.append(a)
            continue
        n += len(a)
        x = np.column_stack((a[:, :256], np.ones(len(a), "f")))
        y = a[:, 256:264]
        gram += x.T @ x
        for k, eq in equations.items():
            # Within the same hand the first k decisions contribute no
            # terminal reward. Crossing the last decision pays exactly once.
            if k:
                take = np.flatnonzero(a[:, -1] >= k)
                eq[:, :257] -= x[take].T @ x[take + k]
                end = a[:, -1] < k
                eq[:, 257:] += x[end].T @ y[end]
            else:
                eq[:, 257:] += x.T @ y
    valid = np.vstack(valid)
    tx = np.column_stack((valid[:, :256], np.ones(len(valid))))
    ty = valid[:, 256:264]
    prior = np.zeros((257, 8))
    for i in range(8):
        prior[19 + i, i] = 1
    prior[19, 0] = 0
    prior[0, 0] = 1
    scale = np.full(257, 0.22)
    scale[:4] = 0.45
    scale[4:11] = [2, 4, 0.65, 0.2, 0.45, 0.3, 0.3]
    scale[11:43] = 0.7
    scale[73:83] = np.tile([0.6, 1, 0.5, 2, 0.15], 2)
    scale[83:85] = [1.3, 3]
    scale[95:97] = [1.3, 3]
    scale[160:166] = 0.35
    scale[196:256] = np.tile([0.4, 0.4, 1, 2, 0.45, 1, 0.5, 0.2, 0.08, 0.08], 6)
    scale[-1] = 10
    models = []
    for k, alpha, ridge in [
        (1, 0.15, 125),
        (3, 0.5, 80),
        (0, 0.65, 55),
        (1, 2.0, 40),
        (3, 3.0, 75),
        (0, 5.0, 60),
    ]:
        eq = equations[k].copy()
        eq[:, :257] += gram
        eq[:256, :256] += alpha * paired[:, :256]
        eq[:256, 257:] += alpha * paired[:, 256:]
        a, b = eq[:, :257], eq[:, 257:]
        w = prior + np.linalg.solve(a + np.diag(ridge / scale**2), b - a @ prior)
        if not np.isfinite(w).all():
            raise ValueError("nonfinite solution")
        err = ((tx @ w - ty) ** 2).mean(0)
        contrast = ((hold[:, :256] @ w[:256] - hold[:, 256:]) ** 2).mean(0)
        print(k, alpha, ridge, err.round(5), contrast.round(5), flush=True)
        models.append(
            dict(
                steps=k,
                pair_weight=alpha,
                penalty=ridge,
                weights=w[:256].T.tolist(),
                intercept=w[-1].tolist(),
                dev_mse=err.tolist(),
                pair_dev_mse=contrast.tolist(),
            )
        )
    save(
        folder / "temporal.json",
        dict(train=n, held=len(ty), models=models, seconds=time.monotonic() - begin),
    )
    # All options at a decision share one intercept, which cancels in ranking.
    with (folder / "csTemporal.inc").open("w") as f:
        print("constexpr float csTemporal[6][8][256] = {", file=f)
        for item in models:
            print("{", file=f)
            for z in item["weights"]:
                print("{" + ",".join(f"{e:.8e}f" for e in z) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    out = Path("build/b15/temporal")
    if len(sys.argv) > 1:
        binary = Path(sys.argv[1])
        probe = out.parent / "temporal-check.raw"
        if probe.exists():
            raise FileExistsError(probe)
        subprocess.run([binary, "119900000", "64", probe], check=True, timeout=180)
        print("verified", history(probe).shape, flush=True)
        generate(binary, [], 120000000, 160000, 500, out, time.monotonic())
    fit(out, out.parent / "experts")

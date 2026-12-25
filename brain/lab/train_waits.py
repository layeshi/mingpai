"""Fit action preferences with immediate and next-turn legal wait information."""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from train_balance import check, digest, generate, save
from train_temporal import read


def collect(binary, root, start):
    path = root / "waits-probe.raw"
    if path.exists():
        raise FileExistsError(path)
    subprocess.run(
        [binary, "125900000", "128", path], check=True, timeout=check(root, start)
    )
    probe = np.fromfile(path, "f").reshape(-1, 152)
    if len(probe) < 50 or not np.isfinite(probe).all():
        raise ValueError("invalid wait probe")
    print("probe", probe.shape, flush=True)
    folder = root / "waits"
    generate(binary, [], 126000000, 96000, 500, folder, start)
    save(
        folder / "probe.json",
        {
            "first": 125900000,
            "walls": 128,
            "pairs": len(probe),
            "digest": digest(path),
            "columns": 152,
        },
    )


def fit(folder, start):
    batches = [[], []]
    for path, held in read(folder):
        check(folder, start)
        a = np.fromfile(path, "f").reshape(-1, 152)
        if not np.isfinite(a).all():
            raise ValueError(path)
        batches[int(held)].append(a)
    train, test = [np.vstack(g) for g in batches]
    controls = np.zeros((2, 8))
    for i in range(8):
        c = train[:, [136 + i, 144 + i]].astype("d")
        controls[:, i] = -np.linalg.solve(c.T @ c + np.eye(2), c.T @ train[:, 128 + i])

    def corrected(a):
        return a[:, 128:136] + a[:, 136:144] * controls[0] + a[:, 144:] * controls[1]

    y = corrected(train).astype("f")
    dev = corrected(test)
    prior = np.zeros(128)
    prior[:5] = [1, 0.55, 1.8, -2.2, -0.15]
    scale = np.full(128, 0.14)
    scale[:8] = [0.4, 0.65, 1.15, 1.9, 0.25, 0.48, 1.25, 0.3]
    scale[12:16] = [1.0, 3.0, 0.25, 0.12]
    scale[64:112] = np.tile(
        [1, 0.55, 2, 1, 0.45, 0.85, 0.09, 0.18, 0.16, 0.24, 0.45, 1], 4
    )
    scale[112:] = np.repeat([0.15, 0.8, 0.36, 0.15], 4)
    x = np.ascontiguousarray(train[:, :128])
    base = x @ prior.astype("f")
    x *= scale
    models = []
    gram = x.T @ x
    for objective in [
        [1, 0.6, 1.9, -2.7, -0.15],
        [1, 1.05, 3.1, -4.5, -0.28],
        [1, 1.4, 3.9, -6.0, -0.3],
    ]:
        utility = y[:, :5] @ np.asarray(objective, "f")
        for method in ["ridge", "direct"]:
            extra = {}
            if method == "ridge":
                coef = np.linalg.solve(gram + 95 * np.eye(128), x.T @ (utility - base))
            else:
                temp, reg = 0.060, 0.0020

                def loss(b, temp=temp, reg=reg, utility=utility):
                    check(folder, start)
                    p = 1 / (
                        1 + np.exp(np.clip(-(base + x @ b.astype("f")) / temp, -30, 30))
                    )
                    value = -(p @ utility) / len(x) + 0.5 * reg * (b @ b)
                    grad = reg * b - x.T @ (p * (1 - p) * utility) / (len(x) * temp)
                    return value, grad

                opt = minimize(
                    loss,
                    np.zeros(128),
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 65, "ftol": 1e-9},
                )
                coef = opt.x
                extra.update(iterations=opt.nit, reason=opt.message)
            w = prior + coef * scale
            if not np.isfinite(w).all():
                raise ValueError(method)
            switched = test[:, :128] @ w < 0
            raw = (-test[:, 128:136] * switched[:, None]).mean(0, dtype="d")
            adj = (-dev * switched[:, None]).mean(0)
            models.append(
                dict(
                    weights=w.tolist(),
                    method=method,
                    objective=objective,
                    raw=raw.tolist(),
                    adjusted=adj.tolist(),
                    changed=int(switched.sum()),
                    **extra,
                )
            )
            print(method, switched.mean(), raw[:5], adj[:5], flush=True)
    save(
        folder / "csWaits.json",
        {
            "train": len(train),
            "held": len(test),
            "controls": controls.tolist(),
            "variance": test[:, 128:136].var(0, dtype="d").tolist(),
            "adjusted_variance": dev.var(0).tolist(),
            "models": models,
            "seconds": time.monotonic() - start,
        },
    )
    with (folder / "csWaits.inc").open("w") as f:
        print("constexpr float csWaits[6][128] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{z:.8e}f" for z in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    root = Path("build/b15")
    start = time.monotonic()
    if len(sys.argv) > 1:
        collect(Path(sys.argv[1]), root, start)
    fit(root / "waits", start)

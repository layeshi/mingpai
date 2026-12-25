"""Estimate when the value of a larger Changsha hand justifies the additional risk."""

from pathlib import Path
from time import monotonic

import numpy as np
from fit_control import adjust, load
from scipy.optimize import minimize
from train_balance import check, save


def fit(root):
    folder = root / "pursuit"
    start = monotonic()
    train, dev = load(folder)
    assert (train[:, 22] == 1).all() and (dev[:, 22] == 1).all()
    beta = np.zeros((2, 8))
    for i in range(8):
        c = train[:, [264 + i, 272 + i]]
        beta[:, i] = -np.linalg.solve(c.T @ c + np.eye(2), c.T @ train[:, 256 + i])
    y = adjust(train, beta)
    z = adjust(dev, beta)
    scale = np.outer(
        [1, 0.62, 0.55, 0.5, 0.45, 0.4, 0.65, 0.55],
        [
            0.32,
            0.6,
            1.4,
            2.3,
            0.4,
            0.6,
            1.8,
            0.38,
            0.23,
            1.35,
            3,
            0.3,
            0.17,
            0.35,
            0.25,
            0.26,
            0.85,
            0.38,
            0.92,
            0.85,
            0.23,
            0.58,
            0.035,
            0.06,
            0.20,
            0.21,
            0.86,
            0.42,
            0.92,
            0.056,
            0.06,
            0.28,
        ],
    ).ravel()
    x = train[:, :256] * scale
    prior = np.zeros(256)
    prior[:8] = [1, 1.0, 2.75, -3.3, -0.25, 0.4, 1.0, -0.6]
    base = train[:, :256] @ prior
    models = []
    for w in [
        [1.0, 1.0, 2.4, -3.6, -0.20, 0.3, 0.9, -0.15],
        [1.0, 1.5, 3.5, -5.2, -0.30, 0.2, 1.3, -0.18],
        [1.0, 1.2, 4.8, -6.0, -0.38, 0.1, 1.8, -0.08],
    ]:
        utility = y @ w
        for method in ["ridge", "choice"]:
            details = {}
            if method == "ridge":
                coef = np.linalg.solve(
                    x.T @ x + 145 * np.eye(256), x.T @ (utility - base)
                )
            else:

                def loss(b, u=utility):
                    check(folder, start)
                    temp = 0.067
                    p = 1 / (1 + np.exp(np.clip(-(base + x @ b) / temp, -25, 25)))
                    gain = (p - 1) @ y / len(y)
                    sign = np.array([1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0])
                    floor = np.array([0.0, -0.002, 0.002, -0.0003, 0.0, 0.0, 0.0, 0.0])
                    strength = np.array(
                        [0.0, 530.0, 950.0, 1450.0, 90.0, 0.0, 0.0, 0.0]
                    )
                    gap = np.maximum(0, floor - sign * gain)
                    direction = u + y @ (sign * strength * gap)
                    value = (
                        -(p @ u) / len(y)
                        + 0.5 * strength @ (gap * gap)
                        + 0.002 * (b @ b)
                    )
                    grad = 0.004 * b - x.T @ (p * (1 - p) * direction) / (len(x) * temp)
                    return value, grad

                opt = minimize(
                    loss,
                    np.zeros(256),
                    method="L-BFGS-B",
                    jac=True,
                    options={"maxiter": 75, "ftol": 1e-9},
                )
                coef = opt.x
                details = {"reason": opt.message, "iterations": opt.nit}
            params = prior + coef * scale
            if not np.isfinite(params).all():
                raise ValueError("unstable score")
            switched = dev[:, :256] @ params < 0
            raw = -dev[:, 256:264] * switched[:, None]
            reduced = -z * switched[:, None]
            print(
                len(models),
                int(switched.sum()),
                raw.mean(0)[:5],
                reduced.mean(0)[:5],
                flush=True,
            )
            models.append(
                {
                    "method": method,
                    "weights": params.tolist(),
                    "objective": w,
                    "switches": int(switched.sum()),
                    "raw": raw.mean(0).tolist(),
                    "adjusted": reduced.mean(0).tolist(),
                    "se": (raw.std(0) / np.sqrt(len(dev))).tolist(),
                    **details,
                }
            )
    save(
        folder / "csPursuit.json",
        {
            "train": len(train),
            "hold": len(dev),
            "controls": beta.tolist(),
            "always_switch": (-dev[:, 256:264].mean(0)).tolist(),
            "seconds": monotonic() - start,
            "models": models,
        },
    )
    with (folder / "csPursuit.inc").open("w") as f:
        print("constexpr float csPursuit[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{a:.8e}f" for a in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path("build/b15"))

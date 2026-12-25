"""Sichuan policy correction with simultaneous constraints relative to the base action."""

from pathlib import Path
from time import monotonic

import numpy as np
from fit_context import SCALE, dataset
from scipy.optimize import minimize
from train_regional import save
from train_value import check


def fit(root):
    start = monotonic()
    out = root / "frontier"
    out.mkdir()
    train, hold = dataset(root, out, start, include_payments=True)
    print("train", len(train), "held", len(hold), flush=True)
    scale = np.outer([1, 0.65, 0.55, 0.72, 0.65, 0.85, 0.52, 0.42], SCALE).ravel()
    x = np.ascontiguousarray(train[:, :256])
    x *= scale
    prior = train[:, 256].copy()
    y = np.ascontiguousarray(train[:, 257:])
    signs = np.array([1, 1, 1, -1, -1, 1, 1, 1], "f")
    y *= signs
    models = []
    # Targets are per sampled decision. Full-game rates are evaluated separately.
    for defense, high, speed, rich in [
        (0.0002, 0.00030, 0.0000, 1.15),
        (0.00065, 0.00020, -0.00015, 0.90),
        (0.0011, 0.00015, -0.00010, 0.86),
    ]:
        limit = np.array([0.0, speed, high, defense, 0.0, 0.0, 0.0, 0.0])
        penalty = np.array([0.0, 1600, 2100, 4900, 270, 420, 45, 0])
        w = np.array([1.0, 0.52, rich, 3.15, 0.10, 0.18, 0.04, 0.0])
        theta = np.zeros(256)
        for temp, reg in [(0.075, 0.0025), (0.046, 0.00165)]:

            def sigmoid(a, temp=temp):
                return 1 / (1 + np.exp(np.clip(-a / temp, -28, 28)))

            prev = sigmoid(prior)

            def score(
                b,
                prev=prev,
                limit=limit,
                w=w,
                penalty=penalty,
                reg=reg,
                temp=temp,
                sigmoid=sigmoid,
            ):
                check(out, start)
                p = sigmoid(prior + x @ b.astype("f"))
                gain = (p - prev) @ y / len(y)
                gap = np.maximum(0, limit - gain)
                obj = -gain @ w + 0.5 * penalty @ (gap * gap) + 0.5 * reg * (b @ b)
                u = y @ (w + penalty * gap).astype("f")
                g = reg * b - (x.T @ (p * (1 - p) * u)) / (len(y) * temp)
                return obj, g

            opt = minimize(
                score,
                theta,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 60, "ftol": 1e-9, "gtol": 2e-7},
            )
            theta = opt.x
            coef = scale * theta
            if not np.isfinite(coef).all():
                raise ValueError("invalid parameters")

            def evaluate(data, coef=coef):
                switch = data[:, 256] + data[:, :256] @ coef.astype("f") < 0
                stats = -data[:, 257:][switch].sum(axis=0, dtype="d") / len(data)
                return {"changed": int(switch.sum()), "gains": stats.tolist()}

            dev = evaluate(hold)
            tr = evaluate(train)
            print(
                len(models),
                opt.nit,
                np.round(tr["gains"], 5),
                np.round(dev["gains"], 5),
                flush=True,
            )
            models.append(
                {
                    "weights": coef.tolist(),
                    "objective": w.tolist(),
                    "limit": limit.tolist(),
                    "temperature": temp,
                    "regularization": reg,
                    "train": tr,
                    "held": dev,
                    "iterations": opt.nit,
                    "reason": opt.message,
                }
            )
    save(
        out / "scFrontier.json",
        {
            "models": models,
            "train": len(train),
            "held": len(hold),
            "seconds": monotonic() - start,
        },
    )
    with (out / "scFrontier.inc").open("w") as f:
        print("constexpr float scFrontier[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{a:.8e}f" for a in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path("build/b15"))

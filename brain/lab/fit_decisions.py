"""Separate stand-or-win, call-or-pass and discard choices in the Sichuan policy."""

import json
from pathlib import Path
from time import monotonic

import numpy as np
from fit_context import SCALE, dataset
from scipy.optimize import minimize
from train_regional import ROOT, save
from train_value import check


def category(data):
    # A win offer involved HU. A regular call contrasts PENG with PASS.
    return np.where(abs(data[:, 20]) > 0.5, 2, np.where(abs(data[:, 19]) > 0.5, 1, 0))


def learn(train, hold, stage, reference, out, start):
    scale = np.outer([1, 0.68, 0.62, 0.70, 0.62, 0.82, 0.57, 0.46], SCALE).ravel()
    x = np.ascontiguousarray(train[:, :256])
    prior = train[:, 256] + x @ reference.astype("f")
    x *= scale
    y = np.ascontiguousarray(train[:, 257:])
    result = []
    for objective in [
        [1.0, 0.45, 1.0, -2.75, -0.15, 0.04, 0.0, 0.0],
        [1.0, 0.68, 1.6, -4.3, -0.15, 0.16, 0.12, 0.0],
        [1.0, 0.45, 1.3, -3.5, -0.10, 0.12, 0.17, 0.25],
    ]:
        utility = y @ np.array(objective, "f")
        theta = np.zeros(256)
        for temperature, regularizer in [(0.096, 0.004), (0.055, 0.0023)]:

            def score(b, t=temperature, r=regularizer, u=utility):
                check(out, start)
                a = prior + x @ b.astype("f")
                p = 1 / (1 + np.exp(np.clip(-a / t, -26, 26)))
                return -(p @ u) / len(p) + 0.5 * r * (b @ b), r * b - (
                    x.T @ (p * (1 - p) * u)
                ) / (len(p) * t)

            opt = minimize(
                score,
                theta,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 70, "ftol": 1.0e-9},
            )
            theta = opt.x
            coef = theta * scale
            if not np.isfinite(coef).all():
                raise ValueError(stage)

            def assess(d, c=coef):
                original = d[:, 256] + d[:, :256] @ reference.astype("f")
                changed = original + d[:, :256] @ c.astype("f")
                sign = (original < 0).astype("f") - (changed < 0).astype("f")
                change = d[:, 257:] * sign[:, None]
                return {
                    "changed": int(np.count_nonzero(sign)),
                    "gains": change.mean(0, dtype="d").tolist(),
                    "se": (change.std(0, dtype="d") / len(d) ** 0.5).tolist(),
                }

            assessment = assess(hold)
            print(
                stage,
                len(result),
                len(train),
                len(hold),
                np.round(assessment["gains"][:5], 5),
                flush=True,
            )
            result.append(
                {
                    "weights": coef.tolist(),
                    "objective": objective,
                    "temperature": temperature,
                    "regularization": regularizer,
                    "train": assess(train),
                    "held": assessment,
                    "iterations": opt.nit,
                    "reason": opt.message,
                }
            )
    return result


if __name__ == "__main__":
    start = monotonic()
    root = Path("build/b15")
    out = root / "decisions"
    out.mkdir()
    train, hold = dataset(root, out, start, include_payments=True)
    reference = np.array(
        json.loads((ROOT / "evidence/b15/frontier/scFrontier.json").read_text())[
            "models"
        ][1]["weights"]
    )
    g, h = category(train), category(hold)
    parts = [
        learn(train[g == j], hold[h == j], j, reference, out, start) for j in range(3)
    ]
    models = []
    for choices in zip(*parts, strict=True):
        models.append(
            {"weights": [row.pop("weights") for row in choices], "training": choices}
        )
    save(
        out / "scDecisions.json",
        {
            "models": models,
            "train": np.bincount(g).tolist(),
            "held": np.bincount(h).tolist(),
            "seconds": monotonic() - start,
        },
    )
    with (out / "scDecisions.inc").open("w") as f:
        print("constexpr float scDecisions[6][3][256] = {", file=f)
        for m in models:
            print("{", file=f)
            for row in m["weights"]:
                print("{" + ",".join(f"{a:.8e}f" for a in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)

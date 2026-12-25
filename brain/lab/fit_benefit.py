"""Optimize direct preferences using corrected training contrasts and raw held-out labels."""

import json
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.optimize import minimize
from fit_control import load, adjust
from train_regional import ROOT, save
from train_value import check


def fit(folder, out):
    start = monotonic()
    out.mkdir()
    train, dev = load(folder)
    teacher = json.loads((ROOT / "evidence/b15/experts/experts.json").read_text())[
        "models"
    ][0]["weights"]
    prior = (np.array([1, 0.55, 1.8, -2.2, -0.15, 0, 0, 0]) @ teacher).astype("f")
    controls = np.array(json.loads((folder / "control.json").read_text())["controls"])
    y = adjust(train, controls)[:, :5].astype("f")
    dy = adjust(dev, controls)[:, :5]
    x = np.ascontiguousarray(train[:, :256], dtype="f")
    base = x @ prior
    if np.min(base) < -1.0e-4:
        raise ValueError(f"teacher rank mismatch {base.min()}")
    scale = np.full(256, 0.07)
    scale[:4] = 0.2
    scale[4:11] = [1.4, 3, 0.3, 0.08, 0.35, 0.15, 0.18]
    scale[11:43] = np.tile([0.22, 0.36, 0.6, 0.7, 0.2, 0.28, 0.55, 0.16], 4)
    scale[66:70] = 0.24
    scale[73:83] = np.tile([0.22, 0.6, 0.22, 0.9, 0.14], 2)
    scale[83:85] = [0.83, 2.0]
    scale[95:97] = [0.7, 2.0]
    scale[132:160] = np.tile([0.5, 1.3, 0.045, 0.045, 0.16, 0.35, 0.14], 4)
    scale[160:166] = 0.25
    scale[196:] = np.tile(
        [0.18, 0.2, 0.55, 1.0, 0.32, 0.7, 0.25, 0.12, 0.037, 0.037], 6
    )
    x *= scale
    models = []
    for objective in [
        [1, 1.5, 2.8, -3.8, -0.15],
        [1, 1.75, 4.0, -5.8, -0.3],
        [1, 1.55, 3.2, -4.15, -0.15],
    ]:
        theta = np.zeros(256)
        for temp, reg in [(0.072, 0.003), (0.037, 0.0018)]:

            def sigmoid(v):
                return 1 / (1 + np.exp(np.clip(-v / temp, -25, 25)))

            old = sigmoid(base)

            def fun(b):
                check(out, start)
                p = sigmoid(base + x @ b.astype("f"))
                gain = (p - old) @ y / len(x)
                target = np.array([0.0, 0.0006, 0.00045, -0.0005, -0.0005])
                sign = np.array([1, 1, 1, -1, -1])
                gap = np.maximum(0, (target - gain) * sign)
                strength = np.array([0.0, 420.0, 1750.0, 1450.0, 110.0])
                score = (
                    -gain @ objective
                    + 0.5 * strength @ (gap * gap)
                    + 0.5 * reg * (b @ b)
                )
                utility = y @ (objective + strength * gap * sign).astype("f")
                grad = reg * b - x.T @ (p * (1 - p) * utility) / (len(x) * temp)
                return score, grad

            opt = minimize(
                fun,
                theta,
                method="L-BFGS-B",
                jac=True,
                options=dict(maxiter=70, ftol=1.0e-9),
            )
            theta = opt.x
            coef = prior + scale * theta
            if not np.isfinite(coef).all():
                raise ValueError("bad coefficients")
            switched = dev[:, :256] @ coef < 0
            raw = (-dev[:, 256:261] * switched[:, None]).mean(0)
            corrected = (-dy * switched[:, None]).mean(0)
            print(
                len(models),
                opt.nit,
                switched.mean(),
                raw.round(5),
                corrected.round(5),
                flush=True,
            )
            models.append(
                dict(
                    weights=coef.tolist(),
                    raw=raw.tolist(),
                    corrected=corrected.tolist(),
                    swaps=int(switched.sum()),
                    reason=opt.message,
                    objective=objective,
                    temperature=temp,
                    ridge=reg,
                )
            )
    save(
        out / "csBenefit.json",
        dict(
            models=models, train=len(train), dev=len(dev), seconds=monotonic() - start
        ),
    )
    with (out / "csBenefit.inc").open("w") as f:
        print("constexpr float csBenefit[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{z:.8e}f" for z in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path("build/b15/control"), Path("build/b15/benefit"))

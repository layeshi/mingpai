"""Prefer better opening choices under controlled changes in the downstream cost."""

import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from train_balance import check, digest, save


def fit(root):
    start = monotonic()
    folder = root / "gift"
    out = root / "opening-choice"
    out.mkdir()
    groups = [[], []]
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    for j, (name, h) in enumerate(sorted(files.items())):
        check(out, start)
        path = folder / name
        if digest(path) != h or name != f"{119000000 + 4000 * j}.raw":
            raise ValueError(path)
        row = np.fromfile(path, "f").reshape(4000, 528)
        if not np.isfinite(row).all():
            raise ValueError(path)
        x = row[:, :256] - row[:, 256:512]
        y = row[:, 512:520] - row[:, 520:]
        groups[int(j >= len(files) - 8)].append(np.column_stack((x, y)))
    train, hold = [np.vstack(g) for g in groups]
    del groups
    x = np.ascontiguousarray(train[:, :256])
    y = np.ascontiguousarray(train[:, 256:])
    prior = np.zeros(256)
    prior[176:180] = [1, 0.7, 1.6, -3.5]
    base = x @ prior.astype("f")
    if base.min() < -0.00001:
        raise ValueError("opening anchor")
    scale = np.full(256, 0.084)
    scale[96:104] = [0.42, 0.8, 1.25, 1.8, 0.65, 1.6, 0.72, 0.9]
    scale[176:184] = [0.25, 0.52, 0.85, 1.75, 0.45, 0.3, 0.4, 0.3]
    scale[184:211] = 0.032
    scale[211:] = np.tile([0.18, 0.14, 0.14, 0.08, 0.04], 9)
    x *= scale
    models = []
    for objective in [
        [1, 0.6, 1.0, -2.5, -0.3, 0.0, 0.0, 0.0],
        [1, 0.65, 1.7, -5.5, -0.42, 0.0, 0.0, 0.0],
        [1, 0.55, 1.5, -3.9, -0.25, -0.3, -0.6, -0.36],
    ]:
        utility = y @ np.asarray(objective, "f")
        theta = np.zeros(256)
        for t, r in [(0.125, 0.003), (0.065, 0.002)]:

            def loss(b, temp=t, reg=r, u=utility):
                check(out, start)
                p = 1 / (
                    1 + np.exp(np.clip(-(base + x @ b.astype("f")) / temp, -25, 25))
                )
                value = -(p @ u) / len(x) + 0.5 * reg * (b @ b)
                gradient = reg * b - x.T @ (p * (1 - p) * u) / (len(x) * temp)
                return value, gradient

            opt = minimize(
                loss,
                theta,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 50, "ftol": 1e-9},
            )
            theta = opt.x
            coef = theta * scale
            if not np.isfinite(coef).all():
                raise ValueError("invalid parameters")

            def report(data, c=coef):
                switched = data[:, :256] @ (prior + c).astype("f") < 0
                diffs = -data[:, 256:] * switched[:, None]
                return {
                    "changed": int(switched.sum()),
                    "gain": diffs.mean(0, dtype="d").tolist(),
                    "se": (
                        diffs.std(0, dtype="d", ddof=1) / np.sqrt(len(data))
                    ).tolist(),
                }

            tr, dev = report(train), report(hold)
            print(
                len(models),
                tr["changed"],
                dev["changed"],
                np.round(dev["gain"][:5], 5),
                np.round(dev["se"][:5], 5),
                flush=True,
            )
            models.append(
                {
                    "weights": coef.tolist(),
                    "objective": objective,
                    "training": tr,
                    "held": dev,
                    "temperature": t,
                    "regularization": r,
                    "iterations": opt.nit,
                    "reason": opt.message,
                }
            )
    save(
        out / "scOpeningChoice.json",
        {
            "models": models,
            "train": len(train),
            "hold": len(hold),
            "seconds": monotonic() - start,
        },
    )
    with (out / "scOpeningChoice.inc").open("w") as f:
        print("constexpr float scOpeningChoice[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{a:.8e}f" for a in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path("build/b15"))

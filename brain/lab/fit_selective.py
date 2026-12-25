"""Estimate context-dependent corrections to the original Changsha scoring policy."""

import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from train_balance import check, digest, save
from train_regional import ROOT

INDEX = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    27,
    28,
    29,
    30,
    31,
    59,
    73,
    74,
    88,
    89,
    160,
    161,
    165,
]


def transform(x, teacher):
    q = x @ teacher.T
    terms = np.column_stack((q, x[:, INDEX]))
    context = np.stack(
        [
            np.ones(len(x), "f"),
            x[:, 43],
            x[:, 59],
            x[:, 27],
            np.clip(4 * x[:, 28], 0, 1),
            np.clip(x[:, 4] * 8, 0, 1),
            x[:, 88],
            x[:, 89],
        ],
        axis=1,
    )
    return (context[:, :, None] * terms[:, None, :]).reshape(-1, 256)


def fit(root):
    start = monotonic()
    out = root / "selective"
    out.mkdir()
    src = root / "diverse-fit"
    teacher = np.array(
        json.loads((ROOT / "evidence/b15/experts/experts.json").read_text())["models"][
            0
        ]["weights"],
        "f",
    )
    groups = [[], []]
    files = json.loads((src / "samples.json").read_text())["hashes"]
    for j, (name, h) in enumerate(sorted(files.items())):
        check(out, start)
        path = src / name
        if digest(path) != h or name != f"{130000000 + 1000 * j}.raw":
            raise ValueError(name)
        a = np.fromfile(path, "f").reshape(-1, 528)
        x = transform(a[:, :256], teacher) - transform(a[:, 256:512], teacher)
        groups[j >= len(files) - 8].append(
            np.column_stack((x, a[:, 512:520] - a[:, 520:528]))
        )
        if j == 0:
            np.column_stack((a[:128, :256], transform(a[:128, :256], teacher))).tofile(
                out / "probe.raw"
            )
    tr, dev = [np.vstack(g) for g in groups]
    prior = np.zeros(256)
    prior[:5] = [1, 0.55, 1.8, -2.2, -0.15]
    scale = np.outer(
        [1, 0.48, 0.58, 0.50, 0.62, 0.72, 0.52, 0.52],
        [
            0.25,
            0.58,
            1.15,
            1.3,
            0.25,
            0.55,
            1.55,
            0.27,
            0.19,
            0.17,
            0.2,
            0.2,
            1.1,
            2.8,
            0.24,
            0.09,
            0.23,
            0.18,
            0.23,
            0.40,
            0.65,
            0.52,
            1.1,
            0.31,
            0.055,
            0.48,
            0.83,
            0.05,
            0.05,
            0.20,
            0.30,
            0.24,
        ],
    ).ravel()
    x = np.ascontiguousarray(tr[:, :256])
    base = x @ prior.astype("f")
    x *= scale
    y = np.ascontiguousarray(tr[:, 256:])
    before = dev[:, :256] @ prior
    models = []
    for w in [
        [1, 1.1, 2.3, -3.7, -0.14, 0.15, 0.7, -0.14],
        [1, 1.3, 3.9, -4.8, -0.26, 0.2, 1.1, -0.12],
        [1, 1.5, 4.5, -6.2, -0.35, 0.1, 1.25, -0.08],
    ]:
        theta = np.zeros(256)
        for temp, reg in [(0.082, 0.0027), (0.047, 0.00175)]:
            old = 1 / (1 + np.exp(np.clip(-base / temp, -24, 24)))

            def loss(b, t=temp, r=reg, goal=w, old=old):
                check(out, start)
                p = 1 / (1 + np.exp(np.clip(-(base + x @ b.astype("f")) / t, -24, 24)))
                gains = (p - old) @ y / len(p)
                sign = np.array([1, 1, 1, -1, -1, 1, 1, -1])
                weight = np.array([30, 570, 1300, 1275, 120, 0, 0, 0])
                target = np.array([0.0, 0.00035, 0.00035, 0.0006, 0.0006, 0, 0, 0])
                gap = np.maximum(0, target - sign * gains)
                val = -gains @ goal + 0.5 * (weight @ (gap * gap) + r * (b @ b))
                utility = y @ (goal + sign * weight * gap).astype("f")
                return val, r * b - x.T @ (p * (1 - p) * utility) / (len(p) * t)

            opt = minimize(
                loss,
                theta,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 65, "ftol": 1.0e-9},
            )
            theta = opt.x
            coef = theta * scale
            if not np.isfinite(coef).all():
                raise ValueError("bad parameters")
            after = before + dev[:, :256] @ coef
            change = ((before < 0).astype("f") - (after < 0).astype("f"))[
                :, None
            ] * dev[:, 256:]
            mean = change.mean(0, dtype="d")
            print(len(models), len(tr), len(dev), np.round(mean[:5], 5), flush=True)
            models.append(
                {
                    "weights": coef.tolist(),
                    "objective": w,
                    "temperature": temp,
                    "regularizer": reg,
                    "iterations": opt.nit,
                    "reason": opt.message,
                    "held": mean.tolist(),
                    "se": (change.std(0, dtype="d") / np.sqrt(len(dev))).tolist(),
                }
            )
    save(
        out / "csSelective.json",
        {
            "models": models,
            "train": len(tr),
            "hold": len(dev),
            "seconds": monotonic() - start,
            "columns": INDEX,
        },
    )
    with (out / "csSelective.inc").open("w") as f:
        print("constexpr float csSelective[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{z:.8e}f" for z in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path("build/b15"))

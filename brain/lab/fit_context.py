"""Fit context-dependent policy corrections on two disjoint training runs."""

import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from train_regional import digest, save
from train_value import check

COLUMNS = [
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
    37,
    47,
    48,
    106,
    107,
    110,
    129,
    130,
    132,
    134,
    135,
    188,
    189,
    190,
    191,
    192,
    198,
    199,
    203,
    204,
    205,
    206,
]
SCALE = [
    0.20,
    0.35,
    0.75,
    1.25,
    0.55,
    0.24,
    0.25,
    0.25,
    0.13,
    0.09,
    0.09,
    0.05,
    0.19,
    0.35,
    0.56,
    0.36,
    0.13,
    0.75,
    0.06,
    0.06,
    0.09,
    0.95,
    1.2,
    1.6,
    0.58,
    0.14,
    0.22,
    0.31,
    0.27,
    0.33,
    0.18,
    0.09,
]


def features(x):
    # All entries of a row concern one action, independent of its rivals.
    context = np.stack(
        [
            np.ones(len(x), "f"),
            x[:, 10] * 2 - 1,
            x[:, 47],
            x[:, 209],
            x[:, 211] * 1.5 - 1,
            x[:, 210],
            np.clip(3 * x[:, 107], 0, 1),
            np.clip(3 * x[:, 188], 0, 1),
        ],
        axis=1,
    )
    return (context[:, :, None] * x[:, None, COLUMNS]).reshape(-1, 256)


def dataset(root, out, start, include_payments=False):
    groups = [[], []]
    for name, width, first in [
        ("continued", 528, 121000000),
        ("chance", 552, 125000000),
    ]:
        p = root / name
        files = json.loads((p / "samples.json").read_text())["hashes"]
        if width == 552:
            beta = np.array(
                json.loads((p / "correction.json").read_text())["beta"], "f"
            )
        for k, (key, h) in enumerate(sorted(files.items())):
            check(out, start)
            if key != f"{first + 2000 * k}.raw" or digest(p / key) != h:
                raise ValueError(key)
            held = k >= len(files) - 8
            a = np.fromfile(p / key, "f").reshape(-1, width)
            left, right = a[:, :256], a[:, 256:512]
            prior = left[:, 9] - right[:, 9]
            if (prior < -1.0e-6).any() or not np.isfinite(a).all():
                raise ValueError(key)
            y = a[:, 512:520] - a[:, 520:528]
            if width == 552 and not held:
                y += (a[:, 528:].reshape(-1, 3, 8) * beta).sum(axis=1)
            x = features(left) - features(right)
            groups[int(held)].append(
                np.column_stack((x, prior, y if include_payments else y[:, :5]))
            )
            if k == 0 and name == "continued":
                np.column_stack((left[:128], features(left[:128]))).tofile(
                    out / "probe.raw"
                )
    return [np.vstack(g) for g in groups]


def fit(root):
    start = monotonic()
    out = root / "context"
    out.mkdir()
    train, hold = dataset(root, out, start)
    print("train", len(train), "held", len(hold), flush=True)
    scale = np.outer([1, 0.62, 0.46, 0.6, 0.6, 0.65, 0.44, 0.48], SCALE).ravel()
    x = np.ascontiguousarray(train[:, :256])
    x *= scale
    prior, y = train[:, 256], np.ascontiguousarray(train[:, 257:])
    gram = (x.T @ x).astype("d") / len(x)
    models = []
    for objective in [
        [1, 0.4, 1.0, -2.5, -0.15],
        [1, 0.6, 1.65, -4.0, -0.23],
        [1, 0.35, 1.3, -3.1, -0.15],
    ]:
        utility = y @ np.asarray(objective, "f")
        # Ridge with fixed base ranking. A separate soft selection objective
        # upweights close decisions without fitting their noisy score scale.
        for method in ["ridge", "gain"]:
            info = {}
            if method == "ridge":
                coef = np.linalg.solve(
                    gram + 0.0012 * np.eye(256), x.T @ (utility - prior) / len(x)
                )
            else:
                temp, reg = 0.070, 0.0024

                def fun(b, temp=temp, reg=reg, utility=utility):
                    check(out, start)
                    p = 1 / (
                        1
                        + np.exp(np.clip(-(prior + x @ b.astype("f")) / temp, -25, 25))
                    )
                    value = -(p @ utility) / len(p) + 0.5 * reg * (b @ b)
                    grad = reg * b - x.T @ (p * (1 - p) * utility) / (len(x) * temp)
                    return value, grad

                opt = minimize(
                    fun,
                    np.zeros(256),
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 48, "ftol": 1e-8},
                )
                coef = opt.x
                info.update(iterations=opt.nit, reason=opt.message)
            coef *= scale
            if not np.isfinite(coef).all():
                raise ValueError(method)
            switched = hold[:, 256] + hold[:, :256] @ coef < 0
            gains = (-hold[:, 257:] * switched[:, None]).mean(0, dtype="d")
            print(
                len(models), method, switched.mean(), gains.round(6), info, flush=True
            )
            models.append(
                dict(
                    weights=coef.tolist(),
                    method=method,
                    utility=objective,
                    replacements=int(switched.sum()),
                    held=gains.tolist(),
                    **info,
                )
            )
    save(
        out / "scContext.json",
        {
            "models": models,
            "train": len(train),
            "held": len(hold),
            "columns": COLUMNS,
            "seconds": monotonic() - start,
        },
    )
    with (out / "scContext.inc").open("w") as f:
        print("constexpr float scContext[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{a:.8e}f" for a in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path("build/b15"))

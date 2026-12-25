"""Optimize the correction to the Sichuan teacher with penalties for simultaneous shortfalls."""

import sys
from pathlib import Path
from time import monotonic

import numpy as np
from fit_preference import values
from scipy.optimize import minimize
from train_regional import save
from train_value import check


def paired(folder):
    import json
    from train_regional import digest

    train = []
    held = []
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    for i, (name, h) in enumerate(sorted(files.items())):
        path = folder / name
        if digest(path) != h:
            raise ValueError(path)
        dev = i >= len(files) - 8
        a = np.fromfile(path, "f").reshape(-1, 528)
        x = a[:, :256] - a[:, 256:512]
        if (x[:, 9] < -1.0e-6).any() or not np.isfinite(a).all():
            raise ValueError(path)
        y = a[:, 512:520] - a[:, 520:]
        (held if dev else train).append(np.column_stack((x, y)))
    return np.vstack(train), np.vstack(held)


def fit(folder, out, second=False, supplied=None, model_name=None):
    start = monotonic()
    out.mkdir()
    raw, test = (
        supplied
        if supplied is not None
        else (paired(folder) if second else values(folder, 256))
    )
    key = 9 if second else 8
    name = model_name or ("scSecond" if second else "scLimits")
    x = np.ascontiguousarray(raw[:, :256])
    y = np.ascontiguousarray(raw[:, 256:261])
    prior = x[:, key].copy()
    scale = np.full(256, 0.115, dtype="f")
    scale[:10] = [0.30, 0.44, 0.88, 1.9, 0.6, 0.3, 0.35, 0.25, 0, 0.18]
    scale[106:124] = 0.32
    scale[124:132] = [1.2, 1.8, 2.0, 1.0, 1.0, 0.15, 1.5, 0.13]
    scale[144:188] = 0.4
    scale[188:193] = [1.6, 2.0, 3.0, 1.25, 0.2]
    scale[193:212] = 0.36
    scale[212:] = np.tile(
        [0.3, 0.5, 0.8, 1.2, 0.65, 0.35, 0.3, 0.45, 0.14, 0.12, 0.32], 4
    )
    if second:
        scale[8], scale[9] = 0.25, 0.0
    x *= scale
    models = []

    def assess(diff, labels):
        return dict(
            rate=float((diff < 0).mean()),
            gains=(-(diff < 0).astype("f") @ labels / len(diff)).tolist(),
        )

    for i, (win, high, loss, cost) in enumerate(
        [
            (0.0, 0.00035, 0.0009, 0.0017),
            (-0.00035, 0.00075, 0.0013, 0.003),
            (-0.0005, 0.00125, 0.0016, 0.0035),
        ]
    ):
        bound = np.array([0.0, win, high, loss, cost])
        base = np.array([1.0, 0.4, 1.7, 3.8, 0.18])
        if second:
            base = np.array(
                [
                    [1, 0.4, 1.0, 2.6, 0.15],
                    [1, 0.65, 1.8, 4.2, 0.2],
                    [1, 0.5, 2.75, 3.6, 0.22],
                ][i]
            )
            bound *= 0.65
        signs = np.array([1, 1, 1, -1, -1], dtype="f")
        penalty = np.array([0, 500, 1800, 2100, 150])
        params = np.zeros(256)
        for temp, reg in [(0.080, 0.0014), (0.041, 0.00095)]:

            def p(z):
                return 1 / (1 + np.exp(np.clip(-z / temp, -25, 25)))

            prev = p(prior)

            def fun(theta):
                check(out, start)
                prob = p(prior + x @ theta.astype("f"))
                gain = (prob - prev) @ y / len(x) * signs
                gap = np.maximum(0, bound - gain)
                fval = (
                    -base @ gain
                    + 0.5 * penalty @ (gap * gap)
                    + 0.5 * reg * (theta @ theta)
                )
                direction = (signs * (base + gap * penalty)).astype("f")
                dv = prob * (1 - prob) * (y @ direction)
                grad = reg * theta - (x.T @ dv) / (len(x) * temp)
                return fval, grad

            result = minimize(
                fun,
                params,
                method="L-BFGS-B",
                jac=True,
                options=dict(maxiter=75, ftol=1.0e-8, gtol=1.0e-6),
            )
            params = result.x
            coef = params * scale
            coef[key] += 1
            if not np.isfinite(coef).all():
                raise ValueError("optimizer")
            train = assess(prior + x @ params.astype("f"), y)
            dev = assess(test[:, :256] @ coef, test[:, 256:261])
            print(
                i,
                temp,
                result.nit,
                np.round(train["gains"], 5),
                np.round(dev["gains"], 5),
                flush=True,
            )
            models.append(
                dict(
                    weights=coef.tolist(),
                    iteration=result.nit,
                    reason=result.message,
                    train=train,
                    hold=dev,
                    targets=bound.tolist(),
                    temperature=temp,
                    reg=reg,
                )
            )
    save(
        out / (name + ".json"),
        dict(models=models, train=len(x), hold=len(test), seconds=monotonic() - start),
    )
    with (out / (name + ".inc")).open("w") as f:
        print("constexpr float " + name + "[6][256] = {", file=f)
        for model in models:
            print("{" + ",".join(f"{x:.8e}f" for x in model["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]), "--continued" in sys.argv)

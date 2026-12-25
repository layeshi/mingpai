"""Optimize policy return on paired trajectories without fitting scores to individual hands."""

import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import minimize
from train_regional import save, digest
from train_value import check


def values(folder, width):
    samples = json.loads((folder / "samples.json").read_text())["hashes"]

    def read(p):
        if digest(p) != samples[p.name]:
            raise ValueError(p)
        return np.fromfile(p, "f").reshape(-1, width + 8)

    names = sorted(samples)
    return [
        np.concatenate([read(folder / name) for name in sub])
        for sub in (names[:-16], names[-16:])
    ]


def solve(root, out, rule):
    out.mkdir()
    start = time.monotonic()
    cs = rule == "cs"
    dim = 160 if cs else 256
    prior = 0 if cs else 8
    data, hold = values(root / ("roll" if cs else "policy"), dim)
    check(out, start)
    x = np.ascontiguousarray(data[:, :dim])
    y = data[:, dim:].copy()
    del data
    scale = np.full(dim, 0.12, dtype="f")
    if cs:
        scale[1:11] = [0.2, 0.26, 0.22, 2.0, 4.0, 0.6, 0.2, 0.4, 0.22, 0.25]
        scale[11:43] = np.tile([0.22, 0.5, 0.8, 0.8, 0.28, 0.4, 0.5, 0.25], 4)
        scale[66:69] = 0.5
        scale[73:83] = np.tile([0.35, 0.9, 0.3, 1.0, 0.12], 2)
        scale[83:85] = [1.2, 3.0]
        scale[95:97] = [1.2, 3.0]
        scale[132:] = np.tile([1.2, 2.2, 0.08, 0.08, 0.4, 0.7, 0.25], 4)
        objectives = [
            [1, 0.55, 1.0, -1.9, -0.1, 0, 0, 0],
            [1, 0.8, 2.5, -3.2, -0.15, 0, 0, 0],
            [1, 0.4, 4.0, -2.3, -0.1, 0, 0, 0],
        ]
        temp = 0.067
    else:
        scale[:8] = [0.28, 0.48, 0.85, 1.6, 0.48, 0.25, 0.25, 0.25]
        scale[106:124] = 0.36
        scale[124:132] = [1.0, 1.0, 2.0, 1.0, 1.0, 0.12, 1.5, 0.13]
        scale[144:188] = 0.45
        scale[188:193] = [1.5, 2.0, 3.0, 1.0, 0.2]
        scale[193:212] = 0.35
        scale[212:] = np.tile(
            [0.25, 0.45, 0.72, 1.3, 0.6, 0.3, 0.3, 0.5, 0.12, 0.12, 0.28], 4
        )
        objectives = [
            [1, 0.25, 0.8, -3.3, -0.05, 0, 0, 0],
            [1, 0.7, 1.8, -5.5, -0.15, 0, 0, 0],
            [1, 0.25, 3.5, -4.7, -0.1, 0, 0, 0],
        ]
        temp = 0.114
    scale[prior] = 0.0
    base = x[:, prior].copy()
    x *= scale
    models = []

    def assess(dx, dy, score):
        switches = (score < 0).astype("f")
        return dict(
            rate=float(switches.mean()), gains=(-dy.T @ switches / len(dx)).tolist()
        )

    for objective in objectives:
        reward = (y @ np.array(objective, "f")).copy()
        prev = np.zeros(dim)
        for temperature, penalty in [(temp, 0.0018), (temp * 0.53, 0.0012)]:

            def fun(params):
                check(out, start)
                z = (base + x @ params.astype("f")) / temperature
                p = 1 / (1 + np.exp(np.clip(-z, -25, 25)))
                val = (reward * (1 - p)).mean(dtype="d") + 0.5 * penalty * (
                    params @ params
                )
                grad = (
                    -(x.T @ (reward * p * (1 - p))) / (len(x) * temperature)
                    + penalty * params
                )
                return val, grad

            opt = minimize(
                fun,
                prev,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 42, "ftol": 1.0e-8, "gtol": 1.0e-6},
            )
            prev = opt.x
            w = scale * prev
            w[prior] += 1
            train = assess(x, y, base + x @ prev.astype("f"))
            valid = assess(hold, hold[:, dim:], hold[:, :dim] @ w)
            print(
                rule,
                len(models),
                round(time.monotonic() - start, 1),
                opt.message,
                round(valid["rate"], 4),
                np.round(valid["gains"][:5], 5),
                flush=True,
            )
            if not np.isfinite(w).all():
                raise ValueError("nonfinite")
            models.append(
                dict(
                    weights=w.tolist(),
                    objective=objective,
                    temperature=temperature,
                    penalty=penalty,
                    iterations=opt.nit,
                    reason=opt.message,
                    train=train,
                    hold=valid,
                )
            )
    name = rule + "Preference"
    save(
        out / (name + ".json"),
        dict(
            models=models,
            train=len(x),
            hold=len(hold),
            elapsed=time.monotonic() - start,
        ),
    )
    with (out / (name + ".inc")).open("w") as f:
        print("constexpr float " + name + f"[6][{dim}] = {{", file=f)
        for m in models:
            print("{" + ",".join(f"{v:.8e}f" for v in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    root = Path("build/b15")
    for rule in sys.argv[1:]:
        solve(root, root / ("preference-" + rule), rule)

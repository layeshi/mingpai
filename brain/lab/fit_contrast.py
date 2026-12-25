"""Use a shared network in both action orders so estimates change sign exactly."""

import json
import os
from pathlib import Path
from time import monotonic

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import itertools

import numpy as np
from fit_control import adjust, load
from train_balance import check, export, save


def reverse(x):
    y = x.copy()
    y[:, :112] *= -1
    return y


def predict(x, weights):
    w, b, u, c, v, d = [np.asarray(p, "f") for p in weights]

    def f(a):
        return np.maximum(np.maximum(a @ w + b, 0) @ u + c, 0) @ v + d

    return 0.5 * (f(x) - f(reverse(x)))


def measure(rows, weights, beta):
    x = rows[:, :256].astype("f")
    pred = predict(x, weights)
    if not np.isfinite(pred).all() or not np.allclose(
        pred, -predict(reverse(x), weights), atol=1e-6
    ):
        raise ValueError("non-antisymmetric output")
    corrected = adjust(rows, beta)
    raw = rows[:, 256:264]
    stats = []
    for policy in (
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1.2, 2.5, -4, -0.35, 0, 1.25, 0],
        [1, 2, 4, -5, -0.5, 0.5, 2, 0],
    ):
        switch = pred @ policy > 0
        gain = raw * switch[:, None]
        stats.append(
            {
                "weights": policy,
                "changed": int(switch.sum()),
                "raw": gain.mean(0).tolist(),
                "corrected": (corrected * switch[:, None]).mean(0).tolist(),
            }
        )
    return {
        "rows": len(rows),
        "always_change": raw.mean(0).tolist(),
        "metrics": stats,
        "zero_mse": np.mean(raw**2, axis=0).tolist(),
        "mse": np.mean((raw - pred) ** 2, axis=0).tolist(),
    }


def train(folder):
    now = monotonic()
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    if sorted(files) != [f"{147000000 + i * 1000}.raw" for i in range(160)]:
        raise ValueError("bad range")
    train, held = load(folder)
    for a in [train, held]:
        if (
            not np.isin(a[:, [232, 234, 235]], [0, 1]).all()
            or np.max(abs(a[:, [257, 258, 259, 261, 262, 263]])) > 1
        ):
            raise ValueError("profile mismatch")
    beta = np.empty((2, 8))
    for i in range(8):
        c = train[:, [264 + i, 272 + i]]
        beta[:, i] = -np.linalg.solve(c.T @ c + np.eye(2), c.T @ train[:, 256 + i])
    if abs(beta).max() > 3:
        raise ValueError("unstable controls")
    targets = adjust(train, beta)
    scale = targets.std(0).clip(0.1, None).astype("f")
    targets = (targets / scale).astype("f")
    x = train[:, :256].astype("f")
    mu = x.mean(0, dtype="d").astype("f")
    mu[:112] = 0
    sd = np.sqrt(((x - mu) ** 2).mean(0, dtype="d")).clip(0.02, None).astype("f")
    x = (x - mu) / sd
    seed = 41753
    rng = np.random.default_rng(seed)
    layers = [256, 80, 40, 8]
    params = []
    for a, b in itertools.pairwise(layers):
        params.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, v, d = params
    v *= 0.1
    m = [np.zeros_like(p) for p in params]
    r = [np.zeros_like(p) for p in params]
    step = 0
    epochs = 8
    history = []
    for ep in range(epochs):
        check(folder, now)
        order = rng.permutation(len(x))
        err = np.zeros(8)
        for start in range(0, len(x), 2048):
            ix = order[start : start + 2048]
            z = x[ix]
            full = np.vstack((z, reverse(z)))
            h = np.maximum(full @ w + b, 0)
            g = np.maximum(h @ u + c, 0)
            a = g @ v + d
            residual = 0.5 * (a[: len(ix)] - a[len(ix) :]) - targets[ix]
            err += np.sum(residual**2, axis=0, dtype="d")
            dy = np.vstack((residual, -residual)) * (0.5 / len(ix))
            dg = (dy @ v.T) * (g > 0)
            dh = (dg @ u.T) * (h > 0)
            grads = [full.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dy, dy.sum(0)]
            step += 1
            rate = (
                0.0018
                * (1 - 0.84 * ep / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            for p, ma, ms, grad in zip(params, m, r, grads, strict=True):
                ma *= 0.9
                ma += 0.1 * grad
                ms *= 0.999
                ms += 0.001 * grad**2
                p -= rate * ma / (np.sqrt(ms) + 1.0e-8)
        history.append((err / len(x)).tolist())
        print(ep, len(x), np.round(history[-1], 5), flush=True)
    weights = [
        p.tolist()
        for p in (w / sd[:, None], b - (mu / sd) @ w, u, c, v * scale, d * scale)
    ]
    record = {
        "layers": layers,
        "seed": seed,
        "epochs": epochs,
        "train_rows": len(x),
        "development_rows": len(held),
        "differences": 112,
        "controls": beta.tolist(),
        "weights": weights,
    }
    stats = measure(held, weights, beta)
    print(stats, flush=True)
    save(folder / "csContrast.json", record)
    export("csContrast", record, folder / "csContrast.inc")
    save(folder / "held.json", stats)
    save(folder / "history.json", history)
    save(folder / "done.json", {"seconds": monotonic() - now})


if __name__ == "__main__":
    train(Path("build/b15/contrast"))

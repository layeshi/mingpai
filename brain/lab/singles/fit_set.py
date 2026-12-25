"""Train an action-value model with equal weight per decision and within-set targets."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from collect_set import argmax, check, digest, read, save, split
from label import retained

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from critic import forward, prob, update
from fit_release import EVENTS, SCALE, unmap
from train_balance import export


def center(a, b, n):
    mean = np.add.reduceat(a, b, axis=0) / n[:, None]
    return a - np.repeat(mean, n, axis=0)


def corrected(a):
    b, n, _ = split(a)
    y = center(a[:, 272:280].astype("d"), b, n)
    control = center(a[:, 280:296].astype("d"), b, n)
    normalized = control / np.repeat(n, n)[:, None]
    w = np.linalg.solve(control.T @ normalized + np.eye(16) * 0.1, -normalized.T @ y)
    return (y + control @ w).astype("f"), w


def sigmoid(z):
    return 1 / (1 + np.exp(-z.clip(-35, 35)))


def gradient(z, t, y, aux, b, n):
    weights = 1 / (np.repeat(n, n)[:, None] * len(n))
    p = prob(z[:, :8])
    delta = center(p @ EVENTS.T - y, b, n)
    v = delta * (SCALE**2) @ EVENTS
    dz = np.empty_like(z)
    dz[:, :8] = p - t + 1.25 * p * (v - (p * v).sum(axis=1, keepdims=True))
    dz[:, 8:] = (sigmoid(z[:, 8:]) - aux) * np.array([0.45, 0.8])
    return (dz * weights).astype(z.dtype)


def sanity():
    rng = np.random.default_rng(45123)
    b = np.array([0, 2, 7])
    n = np.array([2, 5, 3])
    z = rng.normal(size=(10, 10))
    t = prob(rng.normal(size=(10, 8)))
    y = rng.normal(size=(10, 8))
    aux = rng.random(size=(10, 2))

    def cost(z):
        p = prob(z[:, :8])
        ce = -(t * np.log(p)).sum(1) - (1 - t.sum(1)) * np.log(1 - p.sum(1))
        diff = 0.625 * ((center(p @ EVENTS.T - y, b, n) * SCALE) ** 2).sum(1)
        binary = (np.logaddexp(0, z[:, 8:]) - aux * z[:, 8:]) @ np.array([0.45, 0.8])
        return ((ce + diff + binary) / np.repeat(n, n)).sum() / len(n)

    grad = gradient(z, t, y, aux, b, n)
    error = 0
    for k in range(z.size):
        step = np.zeros_like(z)
        step.flat[k] = 1.0e-5
        error = max(
            error, abs((cost(z + step) - cost(z - step)) / 2.0e-5 - grad.flat[k])
        )
    assert error < 1.0e-7
    return float(error)


def measure(a, params):
    b, n, old = split(a)
    z = forward(a[:, :256], params)[-1]
    assert np.isfinite(z).all()
    est = prob(z[:, :8]) @ EVENTS.T
    actual = a[:, 272:280]
    weight = np.repeat(1.0 / n, n)[:, None]
    delta = center(est - actual, b, n)
    info = {
        "groups": len(n),
        "mse": (delta**2 * weight).sum(0).tolist(),
        "retention_mse": ((sigmoid(z[:, 8:]) - retained(a)) ** 2 * weight)
        .sum(0)
        .tolist(),
    }
    for key in ("mse", "retention_mse"):
        info[key] = [v / len(n) for v in info[key]]
    r = est[:, 0] + est[:, 1] + 3 * est[:, 2] - 4 * est[:, 3] - 0.4 * est[:, 4]
    for label, score in [
        ("net", est[:, 0]),
        ("trade", r),
        ("anchored", r + 0.1 * a[:, 261]),
    ]:
        idx = argmax(score, b, n)
        gain = a[idx, 296] - a[old, 296]
        info[label] = {
            "switch": int((idx != old).sum()),
            "change": (actual[idx] - actual[old]).mean(0, dtype="d").tolist(),
            "full": float(gain.mean()),
            "se": float(gain.std(ddof=1) / np.sqrt(len(gain))),
        }
    return info


def samples(out):
    mapping = json.loads((out / "samples.json").read_text())["hashes"]
    pieces = []
    assert len(mapping) == 640
    for i in range(640):
        first = 154030000 + 64 * i
        p = out / f"{first}.raw"
        assert digest(p) == mapping[p.name]
        pieces.append(read(p, first, 64))
    return np.concatenate(pieces[:576]), np.concatenate(pieces[576:])


def fit(out, source, train, held, epochs=8):
    start = monotonic()
    error = sanity()
    params = [np.asarray(v, "f") for v in json.loads(source.read_text())["weights"]]
    assert params[0].shape == (224, 80)
    params[0] = np.pad(params[0], ((0, 32), (0, 0)))
    params[4] = np.pad(params[4], ((0, 0), (0, 2)))
    params[5] = np.r_[params[5], np.array([-2.0, -4.5], "f")]
    base = measure(held, params)
    x = train[:, :256].copy()
    old = prob(forward(x, params)[-1][:, :8])
    t = 0.8 * unmap(train[:, 272:280]) + 0.2 * old
    aux = retained(train).astype("f")
    y, coef = corrected(train)
    b, n, _ = split(train)
    mean = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").clip(0.015).astype("f")
    w, bias, u, c, v, d = params
    bias += mean @ w
    w *= sd[:, None]
    x -= mean
    x /= sd
    m = [np.zeros_like(p) for p in params]
    s = [np.zeros_like(p) for p in params]
    rng = np.random.default_rng(91764)
    report = []
    step = 0
    for ep in range(epochs):
        check(out, start)
        order = rng.permutation(len(n))
        for i in range(0, len(n), 256):
            j = order[i : i + 256]
            num = n[j]
            pos = np.cumsum(num) - num
            rows = np.arange(num.sum()) + np.repeat(b[j] - pos, num)
            inputs = x[rows]
            h, g, z = forward(inputs, params)
            dz = gradient(z, t[rows], y[rows], aux[rows], pos, num)
            step += 1
            rate = (
                0.0006
                * (1 - 0.9 * ep / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            update(params, m, s, inputs, h, g, dz, rate)
        ready = [w / sd[:, None], bias - (mean / sd) @ w, u, c, v, d]
        report.append(measure(held, ready))
        print(ep + 1, report[-1]["mse"][0], report[-1]["anchored"], flush=True)
    model = {
        "weights": [q.tolist() for q in ready],
        "layers": [256, 80, 40, 10],
        "train_rows": len(train),
        "training_groups": len(b),
        "seed": 91764,
        "teacher": digest(source),
        "epochs": epochs,
    }
    save(out / "csSingles.json", model)
    export("csSingles", model, out / "csSingles.inc")
    save(
        out / "fit.json",
        {
            "gradient_error": error,
            "control": coef.tolist(),
            "original": base,
            "history": report,
            "seconds": monotonic() - start,
        },
    )


if __name__ == "__main__":
    folder = Path("build/b15/singles-train")
    fit(folder, folder.parent / "transitions/csTransition.json", *samples(folder))

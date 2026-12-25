"""Train the call and its mandatory discard as one plan with nested, normalized weights."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import sys
from pathlib import Path
from time import monotonic

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "actor")]
from compound.samples import HELD, ROOT, check, digest, load, save, split
from fit_release import EVENTS, SCALE, export, forward, prob, unmap, update
from futures.fit_futures import SOURCE, choose, weights

SPECS = np.array(
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 2.8, -4, -0.4, 0, 1, 0],
        [1, 1.5, 5, -5, -0.6, 1, 2, 0],
    ],
    float,
)


def layout(a):
    v, b, n, m = split(a)
    start = v[b]
    count = np.add.reduceat(n, b)
    w = 1 / np.repeat(n * np.repeat(m, m), n)
    assert np.allclose(np.add.reduceat(w, start), 1)
    assert np.array_equal(
        np.add.reduceat(a[:, 265] * a[:, 266], start), np.ones(len(start))
    )
    return start, count, w[:, None]


def center(z, b, n, w):
    return z - np.repeat(np.add.reduceat(z * w, b, axis=0), n, axis=0)


def adjusted(a, b, n, w):
    y = center(a[:, 272:280], b, n, w)
    c = center(a[:, 280:296], b, n, w)
    coef = np.linalg.solve(c.T @ (c * w) + np.eye(16) * 0.5, -c.T @ (y * w))
    return y + c @ coef, coef


def grad(z, t, y, b, n, w):
    p = prob(z)
    d = center(p @ EVENTS.T - y, b, n, w)
    g = 1.25 * (d * SCALE**2) @ EVENTS
    return ((p - t + p * (g - (p * g).sum(1, keepdims=True))) * w / len(b)).astype(
        z.dtype
    )


def sanity():
    rng = np.random.default_rng(98272)
    z = rng.normal(size=(10, 8))
    t = prob(rng.normal(size=(10, 8)))
    y = rng.normal(size=(10, 8))
    b, n = np.array([0, 3]), np.array([3, 7])
    w = np.array([0.5, 0.25, 0.25, 1 / 3] + [1 / 6] * 2 + [1 / 12] * 4)[:, None]

    def cost(q):
        p = prob(q)
        ce = -(t * np.log(p)).sum(1) - (1 - t.sum(1)) * np.log(1 - p.sum(1))
        diff = center(p @ EVENTS.T - y, b, n, w) * SCALE
        return ((ce + 0.625 * (diff**2).sum(1)) * w[:, 0]).sum() / len(b)

    g = grad(z, t, y, b, n, w)
    err = 0.0
    for i in range(z.size):
        d = np.zeros_like(z)
        d.flat[i] = 1.0e-5
        err = max(err, abs(g.flat[i] - (cost(z + d) - cost(z - d)) / 2.0e-5))
    assert err < 1e-7
    return float(err)


def assess(a, params):
    b, n, w = layout(a)
    old = np.flatnonzero(a[:, 265] * a[:, 266])
    p = prob(forward(a[:, :256], params)[-1])
    est = p @ EVENTS.T
    err = center(est - a[:, 272:280], b, n, w)
    report = {
        "groups": len(b),
        "mse": ((w * err**2).sum(0) / len(b)).tolist(),
        "choices": [],
    }
    for spec in SPECS:
        score = est @ spec + 0.10 * a[:, 265] + 0.04 * a[:, 266]
        pick = choose(score, b, n)
        d = (
            a[pick][:, [269, 272, 273, 274, 275, 276, 277, 278]].astype("d")
            - a[old][:, [269, 272, 273, 274, 275, 276, 277, 278]]
        )
        report["choices"].append(
            {
                "switch": int((pick != old).sum()),
                "new_response": int((a[pick, 265] == 0).sum()),
                "new_discard": int((a[pick, 266] == 0).sum()),
                "means": d.mean(0).tolist(),
                "se": (d.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
            }
        )
    return report


def fit(folder, a, h, epochs=8):
    start = monotonic()
    check(folder, start)
    assert a[:, 256].max() < h[:, 256].min()
    error = sanity()
    b, n, w = layout(a)
    params = weights(SOURCE)
    params[0] = np.pad(params[0], ((0, 32), (0, 0)))
    x = a[:, :256].copy()
    target = 0.85 * unmap(a[:, 272:280]) + 0.15 * prob(forward(x, params)[-1])
    y, control = adjusted(a, b, n, w)
    report = {
        "base": assess(h, params),
        "history": [],
        "gradient_error": error,
        "specs": SPECS.tolist(),
    }
    mean = ((x * w).sum(0) / len(b)).astype("f")
    sd = np.sqrt((((x - mean) ** 2) * w).sum(0) / len(b)).clip(0.015).astype("f")
    p, q, u, c, v, d = params
    q += mean @ p
    p *= sd[:, None]
    x -= mean
    x /= sd
    ma = [np.zeros_like(t) for t in params]
    ms = [np.zeros_like(t) for t in params]
    rng = np.random.default_rng(155060)
    step = 0
    for ep in range(epochs):
        check(folder, start)
        order = rng.permutation(len(b))
        for k in range(0, len(b), 192):
            j = order[k : k + 192]
            num = n[j]
            pos = np.cumsum(num) - num
            ix = np.arange(num.sum()) + np.repeat(b[j] - pos, num)
            xx = x[ix]
            hidden, g, z = forward(xx, params)
            dz = grad(z, target[ix], y[ix], pos, num, w[ix])
            step += 1
            rate = (
                0.00065
                * (1 - 0.9 * ep / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            update(params, ma, ms, xx, hidden, g, dz, rate)
        ready = [p / sd[:, None], q - (mean / sd) @ p, u, c, v, d]
        r = assess(h, ready)
        report["history"].append(r)
        print(
            ep + 1,
            r["mse"][0],
            [round(opt["means"][0], 6) for opt in r["choices"]],
            flush=True,
        )
    model = {
        "weights": [t.tolist() for t in ready],
        "layers": [256, 80, 40, 8],
        "train_rows": len(a),
        "seed": 155060,
        "epochs": epochs,
        "teacher": digest(SOURCE),
        "decision_count": len(b),
        "control": control.tolist(),
    }
    report["advance"] = [
        i
        for i, item in enumerate(r["choices"])
        if item["means"][0] > 0 and item["means"][4] <= 0.002
    ]
    check(folder, start)
    report["seconds"] = monotonic() - start
    save(folder / "csCompound.json", model)
    export("csCompound", model, folder / "csCompound.inc")
    save(folder / "fit.json", report)
    print("advance", report["advance"])


if __name__ == "__main__":
    folder = ROOT / "compound"
    a = load(folder)
    cut = np.searchsorted(a[:, 256], HELD - 155050000)
    fit(folder, a[:cut], a[cut:])

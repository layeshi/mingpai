"""A controlled comparison of one and four full continuations per legal action."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB), str(LAB / "actor")]
from fit_release import EVENTS, SCALE, forward, prob, update
from futures.collect import ROOT, check, digest, load, save, split
from futures.train_samples import parts
from train_balance import export

EVIDENCE = Path("brain/evidence/b15")
SOURCE = EVIDENCE / "transitions/csTransition.json"
PRIOR = EVIDENCE / "actor-iterations/8/csActorRL8.json"


def weights(p):
    return [np.asarray(x, "f") for x in json.loads(p.read_text())["weights"]]


def center(z, b, n):
    return z - np.repeat(np.add.reduceat(z, b, axis=0) / n[:, None], n, axis=0)


def gradient(z, t, actual, b, n):
    p = prob(z)
    d = center((p - actual) @ EVENTS.T, b, n)
    g = 1.25 * (d * (SCALE**2)) @ EVENTS
    return (
        (p - t + p * (g - (p * g).sum(1, keepdims=True)))
        / (len(n) * np.repeat(n, n)[:, None])
    ).astype(z.dtype)


def finite_difference():
    rng = np.random.default_rng(643891)
    z = rng.normal(size=(9, 8))
    a = prob(rng.normal(size=(9, 8)))
    t = 0.85 * a + 0.15 * prob(rng.normal(size=(9, 8)))
    b, n = np.array([0, 2, 6]), np.array([2, 4, 3])

    def loss(v):
        p = prob(v)
        ce = -(t * np.log(p)).sum(1) - (1 - t.sum(1)) * np.log(1 - p.sum(1))
        d = center((p - a) @ EVENTS.T, b, n) * SCALE
        return ((ce + 0.625 * (d * d).sum(1)) / np.repeat(n, n)).sum() / len(b)

    expected = gradient(z, t, a, b, n)
    err = 0.0
    for i in range(z.size):
        h = np.zeros_like(z)
        h.flat[i] = 1.0e-5
        err = max(err, abs((loss(z + h) - loss(z - h)) / 2.0e-5 - expected.flat[i]))
    assert err < 1.0e-7
    return float(err)


def choose(score, b, n):
    top = np.repeat(np.maximum.reduceat(score, b), n)
    return np.minimum.reduceat(
        np.where(score == top, np.arange(len(score)), len(score)), b
    )


def assess(a, params):
    return assess_predictions(a, prob(forward(a[:, :224], params)[2]))


def assess_predictions(a, p):
    b, n, old = split(a)
    x = a[:, :224]
    prior = forward(x, weights(PRIOR))[2][:, 0]
    truth = a[:, 236:268].reshape(-1, 4, 8).mean(1) @ EVENTS.T
    estimate = p @ EVENTS.T
    err = center(estimate - truth, b, n)

    def averages(v):
        return (np.add.reduceat(v, b, axis=0) / n[:, None]).mean(0)

    full = a[:, 268:].mean(1)

    def selection(score):
        pick = choose(score, b, n)
        d = full[pick] - full[old]
        return {
            "switch": int((pick != old).sum()),
            "full_change": float(d.mean(dtype="d")),
            "se": float(d.std(ddof=1, dtype="d") / np.sqrt(len(d))),
            "changes": (truth[pick] - truth[old]).mean(0, dtype="d").tolist(),
        }

    ranking = estimate @ np.array([1, 1, 2.8, -4, -0.4, 0, 1, 0], "f")
    return {
        "groups": len(b),
        "mse": averages(err * err).tolist(),
        "zero_mse": averages(center(truth, b, n) ** 2).tolist(),
        "net": selection(estimate[:, 0]),
        "trade": selection(ranking),
        "anchored": selection(ranking + 0.04 * prior + 0.10 * a[:, 230]),
    }


def train_model(folder, train, held, k, start, epochs=8, prefix="csFuture"):
    params = weights(SOURCE)
    x = train[:, :224].copy()
    b, n, _ = split(train)
    y = train[:, 236:268].reshape(-1, 4, 8)[:, :k].mean(1)
    t = 0.85 * y + 0.15 * prob(forward(x, params)[2])
    mu = x.mean(axis=0, dtype="d").astype("f")
    sd = x.std(axis=0, dtype="d").clip(0.015).astype("f")
    w, bias, u, c, v, d = params
    bias += mu @ w
    w *= sd[:, None]
    x -= mu
    x /= sd
    ma = [np.zeros_like(q) for q in params]
    ms = [np.zeros_like(q) for q in params]
    rng = np.random.default_rng(349516)
    step = 0
    report = []
    for ep in range(epochs):
        check(folder, start)
        order = rng.permutation(len(b))
        for block in range(0, len(b), 256):
            j = order[block : block + 256]
            num = n[j]
            pos = np.cumsum(num) - num
            rows = np.arange(num.sum()) + np.repeat(b[j] - pos, num)
            inputs = x[rows]
            h, g, z = forward(inputs, params)
            dz = gradient(z, t[rows], y[rows], pos, num)
            step += 1
            rate = (
                0.00065
                * (1 - 0.90 * ep / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            update(params, ma, ms, inputs, h, g, dz, rate)
        ready = [w / sd[:, None], bias - (mu / sd) @ w, u, c, v, d]
        report.append(assess(held, ready))
        print(
            k,
            ep + 1,
            report[-1]["mse"][0],
            report[-1]["anchored"]["full_change"],
            flush=True,
        )
    name = prefix + ("One" if k == 1 else "Four")
    model = {
        "layers": [224, 80, 40, 8],
        "weights": [q.tolist() for q in ready],
        "teacher": digest(SOURCE),
        "epochs": epochs,
        "seed": 349516,
        "train_rows": len(x),
        "groups": len(b),
        "continuations": k,
    }
    save(folder / (name + ".json"), model)
    export(name, model, folder / (name + ".inc"))
    return report


def run(folder, train, held, epochs=8):
    start = monotonic()
    check(folder, start)
    assert train[:, 224].max() < held[:, 224].min()
    report = {
        "gradient_error": finite_difference(),
        "parent": assess(held, weights(SOURCE)),
        "source": digest(SOURCE),
        "prior": digest(PRIOR),
    }
    for k in (1, 4):
        report[str(k)] = train_model(folder, train, held, k, start, epochs)
    check(folder, start)
    report["seconds"] = monotonic() - start
    save(folder / "fit.json", report)


if __name__ == "__main__":
    folder = ROOT / "futures-train"
    run(folder, *parts(load(folder)))

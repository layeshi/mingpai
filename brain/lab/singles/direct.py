"""Compare conservative direct policy learning on complete, matched decision groups."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import json
from pathlib import Path
from time import monotonic

import numpy as np
from fit_set import (
    EVENTS,
    argmax,
    check,
    corrected,
    digest,
    forward,
    prob,
    samples,
    save,
    split,
)
from scipy.optimize import minimize

PREFS = np.array(
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 3, -4, -0.4, 0, 1, 0],
        [1, 1, 6, -5, -0.5, 0, 2, 0],
    ],
    float,
)
KL = 0.10
DECAY = 0.035


def features(a, params):
    z = prob(forward(a[:, :224], params)[-1]) @ EVENTS.T
    base = a[:, 261]
    # All inputs are present before the selected seat acts, including the original policy choice.
    prior = 0.55 * base + 0.45 * a[:, 255] + 1.7 * (z @ PREFS[1])
    self_draw = a[:, 232] + a[:, 234] + a[:, 236]
    other = a[:, 233] + a[:, 235] + a[:, 237]
    ratios = a[:, 240:255].reshape(-1, 3, 5)
    release = ratios[:, :, 3].sum(1)
    risk = ratios[:, :, 1].sum(1)
    big = ratios[:, :, 2].sum(1)
    fundamental = np.column_stack(
        [
            base,
            a[:, 255] / 3,
            z[:, 0] * 2,
            z[:, 1] * 6,
            z[:, 2] * 10,
            z[:, 3] * 10,
            z[:, 4] * 5,
            z[:, 6] * 20,
            a[:, 56] * 5,
            a[:, 57] * 8,
            a[:, 58] * 8,
            a[:, 59] * 12,
            a[:, 72] * 10,
            a[:, 73] * 25,
            a[:, 224] * 6,
            a[:, 225] * 10,
            self_draw * 6,
            other * 3,
            release * 10,
            risk * 10,
            big * 25,
            ratios[:, :, 4].sum(1) * 4,
            a[:, 268],
            a[:, 267] / 2,
        ]
    )
    advantage = fundamental[:, [1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19, 20, 21, 22]]
    group = np.column_stack(
        [
            fundamental,
            advantage * (a[:, 262, None] >= 4),
            advantage * a[:, 266, None],
            advantage * (a[:, 265, None] < 30),
        ]
    )
    return group.astype("d"), prior.astype("d")


def distribution(logits, b, n):
    w = np.exp(logits - np.repeat(np.maximum.reduceat(logits, b), n))
    return w / np.repeat(np.add.reduceat(w, b), n)


def loss(theta, x, prior, b, n, advantage):
    shift = x @ theta
    p = distribution(prior + shift, b, n)
    ref = distribution(prior, b, n)
    kl = np.log(p.clip(1e-100) / ref.clip(1e-100))
    cost = KL * kl - advantage
    avg = np.add.reduceat(p * cost, b)
    grad = p * (cost - np.repeat(avg, n)) / len(b)
    return avg.mean() + 0.5 * DECAY * (theta @ theta), x.T @ grad + DECAY * theta


def sanity():
    rng = np.random.default_rng(854)
    args = (
        rng.normal(size=(14, 10)),
        rng.normal(size=14),
        np.array([0, 3, 5, 10]),
        np.array([3, 2, 5, 4]),
        rng.normal(size=14),
    )
    w = rng.normal(size=10)
    g = loss(w, *args)[1]
    err = 0
    for i in range(len(w)):
        h = np.zeros_like(w)
        h[i] = 1.0e-5
        err = max(
            err, abs(g[i] - (loss(w + h, *args)[0] - loss(w - h, *args)[0]) / 2.0e-5)
        )
    assert err < 1.0e-7
    return float(err)


def scores(a, logits):
    b, n, orig = split(a)
    chosen = argmax(logits, b, n)
    cols = [296, 272, 273, 274, 275, 276, 277, 278]
    delta = a[chosen][:, cols].astype("d") - a[orig][:, cols]
    return {
        "groups": len(b),
        "changes": int((orig != chosen).sum()),
        "means": delta.mean(0).tolist(),
        "se": (delta.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
    }


def train(a, x, p):
    b, n, _ = split(a)
    adjusted, _ = corrected(a)
    # Keep the actual bird-adjusted settlement in the objective, with lower-variance controls.
    reward = adjusted.astype("d")
    reward[:, 0] = 1.05 * reward[:, 0] + 0.3 * a[:, 296]
    models = []
    for spec in PREFS:
        fit = minimize(
            loss,
            np.zeros(x.shape[1]),
            args=(x, p, b, n, reward @ spec),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 80, "gtol": 1e-5, "ftol": 1e-10},
        )
        assert fit.success and np.isfinite(fit.x).all(), fit.message
        models.append(fit.x)
    return np.stack(models, axis=1)


def fit(folder):
    start = monotonic()
    check(folder, start)
    err = sanity()
    root = folder.parent
    train_data, held = samples(root / "singles-train")
    source = root / "transitions/csTransition.json"
    params = [np.asarray(v, "f") for v in json.loads(source.read_text())["weights"]]
    x, p = features(train_data, params)
    xh, ph = features(held, params)
    wall = train_data[:, 256].astype(int) + 154010000
    assert wall.min() >= 154030000 and wall.max() < 154066864
    fold = (wall - 154030000) * 5 // 36864
    oof = np.empty((len(p), len(PREFS)))
    for i in range(5):
        check(folder, start)
        use = fold != i
        weights = train(train_data[use], x[use], p[use])
        oof[~use] = p[~use, None] + x[~use] @ weights
        print("fold", i + 1, monotonic() - start, flush=True)
    weights = train(train_data, x, p)
    logits = ph[:, None] + xh @ weights
    models = []
    for j in range(len(PREFS)):
        a = scores(train_data, oof[:, j])
        b = scores(held, logits[:, j])
        print(j, a["means"], b["means"], flush=True)
        models.append({"coefficients": weights[:, j].tolist(), "oof": a, "held": b})
    folder.mkdir()
    save(
        folder / "analysis.json",
        {
            "models": models,
            "teacher": digest(source),
            "input": digest(root / "singles-train/samples.json"),
            "names": [
                "net",
                "plain",
                "win",
                "high",
                "deal",
                "cost",
                "self",
                "high_self",
            ],
            "gradient_error": err,
            "kl": KL,
            "decay": DECAY,
            "base_oof": scores(train_data, p),
            "base_held": scores(held, ph),
            "preferences": PREFS.tolist(),
            "seconds": monotonic() - start,
        },
    )


if __name__ == "__main__":
    fit(Path("build/b15/direct-singles"))

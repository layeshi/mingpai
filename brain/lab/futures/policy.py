"""Fit a regularized shared policy directly on four-way branch returns."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
from time import monotonic

from fit_futures import (
    EVENTS,
    PRIOR,
    ROOT,
    SOURCE,
    check,
    choose,
    digest,
    forward,
    load,
    np,
    parts,
    prob,
    save,
    split,
    weights,
)
from scipy.optimize import minimize

PREFS = np.array(
    [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1.5, 4, -6, -0.6, 0, 1.5, 0],
        [1, 1.5, 8, -6, -0.6, 1.5, 3, 0],
    ]
)


def encode(a):
    x = a[:, :224]
    old = a[:, 230]
    prior = forward(x, weights(PRIOR))[2][:, 0]
    est = prob(forward(x, weights(SOURCE))[2]) @ EVENTS.T
    trade = est @ np.array([1, 1, 2.8, -4, -0.4, 0, 1, 0])
    ref = 0.6 * prior + 1.3 * trade + 0.75 * old
    features = np.column_stack(
        [
            old,
            prior / 3,
            est * np.array([1, 4, 8, 6, 3, 8, 16, 4]),
            a[:, 56:60] * [4, 7, 8, 14],
            a[:, 72:74] * [12, 25],
            a[:, 192:199],
            a[:, 80:85] * [1, 5, 4, 4, 1],
            a[:, 85:90] * [1, 5, 4, 4, 1],
            a[:, 94:96],
            a[:, 212:216],
        ]
    )
    features = np.clip(features, -8, 8)
    return np.column_stack([features, features * (a[:, 201, None] == 0)]), ref


def outcome(a):
    y = a[:, 236:268].reshape(-1, 4, 8).mean(1) @ EVENTS.T
    return np.column_stack([a[:, 268:].mean(1), y]).astype("d")


def loss(w, x, ref, b, n, value):
    shift = x @ w
    logits = ref + shift
    p = np.exp(logits - np.repeat(np.maximum.reduceat(logits, b), n))
    p /= np.repeat(np.add.reduceat(p, b), n)
    prior = np.exp(ref - np.repeat(np.maximum.reduceat(ref, b), n))
    prior /= np.repeat(np.add.reduceat(prior, b), n)
    cost = 0.20 * np.log(p.clip(1e-120) / prior.clip(1e-120)) - value
    avg = np.add.reduceat(p * cost, b)
    grad = p * (cost - np.repeat(avg, n)) / len(b)
    return avg.mean() + 0.04 * (w @ w), x.T @ grad + 0.08 * w


def sanity():
    rng = np.random.default_rng(3257)
    args = (
        rng.normal(size=(10, 8)),
        rng.normal(size=10),
        np.array([0, 3, 6]),
        np.array([3, 3, 4]),
        rng.normal(size=10),
    )
    w = rng.normal(size=8)
    g = loss(w, *args)[1]
    error = max(
        abs(g[i] - (loss(w + h, *args)[0] - loss(w - h, *args)[0]) / 2e-5)
        for i, h in enumerate(np.eye(8) * 1e-5)
    )
    assert error < 1e-7
    return float(error)


def fit(a, x, ref):
    b, n, _ = split(a)
    y = outcome(a)
    reward = y[:, 1:].copy()
    reward[:, 0] = 1.05 * y[:, 1] + 0.30 * y[:, 0]
    models = []
    for pref in PREFS:
        r = minimize(
            loss,
            np.zeros(x.shape[1]),
            args=(x, ref, b, n, reward @ pref),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 100, "gtol": 1e-5, "ftol": 1e-10},
        )
        assert r.success and np.isfinite(r.x).all(), r.message
        models.append(r.x)
    return np.stack(models, axis=1)


def assess(a, logits):
    b, n, old = split(a)
    pick = choose(logits, b, n)
    y = outcome(a)
    d = y[pick] - y[old]
    return {
        "groups": len(b),
        "changes": int((pick != old).sum()),
        "mean": d.mean(0).tolist(),
        "se": (d.std(0, ddof=1) / np.sqrt(len(b))).tolist(),
    }


if __name__ == "__main__":
    start = monotonic()
    folder = ROOT / "futures-policy"
    check(folder, start)
    error = sanity()
    a, h = parts(load(ROOT / "futures-train"))
    x, ref = encode(a)
    xh, refh = encode(h)
    fold = (a[:, 224].astype(int) - 20000) * 5 // 20480
    assert fold.min() == 0 and fold.max() == 4
    pred = np.empty((len(a), 3))
    for k in range(5):
        check(folder, start)
        mask = fold != k
        w = fit(a[mask], x[mask], ref[mask])
        pred[~mask] = ref[~mask, None] + x[~mask] @ w
        print("fold", k + 1, monotonic() - start)
    w = fit(a, x, ref)
    report = {
        "source": digest(SOURCE),
        "prior": digest(PRIOR),
        "gradient_error": error,
        "samples": digest(ROOT / "futures-train/samples.json"),
        "reference": [assess(a, ref), assess(h, refh)],
        "columns": [
            "net",
            "plain",
            "win",
            "high",
            "deal",
            "cost",
            "self",
            "high_self",
            "paid_self",
        ],
        "models": [],
    }
    for j in range(3):
        oof = assess(a, pred[:, j])
        held = assess(h, refh + xh @ w[:, j])
        print(j, oof["mean"], held["mean"])
        report["models"].append(
            {"oof": oof, "held": held, "coefficients": w[:, j].tolist()}
        )
    check(folder, start)
    report["seconds"] = monotonic() - start
    folder.mkdir()
    save(folder / "report.json", report)

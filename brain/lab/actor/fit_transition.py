"""Estimate legal-action values with a paired temporal-difference target."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import itertools
import json
from pathlib import Path
from time import monotonic

import numpy as np
from critic import POINTS, check, digest, forward, prob, save, update
from train_balance import export
from transitions import load_critic, read

# Linear combinations of disjoint events, all from the perspective of the acting player.
PROJECTION = np.array(
    [
        POINTS / 3,
        [1.4, 1.4, 1.4, 1.4, 0, 0, 0, 0],
        [0, 2, 0, 2, 0, 0, 0, 0],
        [0, 0, 0, 0, 2, 2, 0, 0],
        [0, 0, 0, 0, 0.4, 2.4, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 2, 0, 0, 0, 0],
    ],
    "f",
)


def load(folder):
    doc = json.loads((folder / "groups.json").read_text())
    source = folder.parent / "trajectories"
    assert digest(source / "critic.bin") == doc["critic"]
    params = load_critic(source)
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = doc["parts"]
    assert len(parts) == len(hashes) == 160
    a = np.empty((sum(p["rows"] for p in parts), 496), "f")
    pos = 0
    for i, p in enumerate(parts):
        first = 153100000 + 250 * i
        path = folder / f"{first}.raw"
        assert digest(path) == hashes[path.name]
        x, r = read(path, first, 250, params)
        assert p["rows"] == r["rows"] and p["games"] == r["games"]
        if i == 152:
            split = pos
        a[pos : pos + len(x)] = x
        pos += len(x)
    assert (a[:split, 457] == 0).all() and (a[split:, 457] == 1).all()
    return a[:split], a[split:]


def gradient(y, t):
    # Cross entropy for each branch, plus squared error of the within-pair differences.
    resid = y - t
    adj = 0.5 * ((resid[1::2] - resid[::2]) @ PROJECTION.T) @ PROJECTION
    q = np.empty_like(y)
    q[1::2] = adj
    q[::2] = -adj
    return (resid + y * (q - (q * y).sum(1, keepdims=True))) / len(y)


def sanity():
    rng = np.random.default_rng(21572)
    z = rng.normal(size=(6, 8))
    t = prob(rng.normal(size=(6, 8)))

    def objective(x):
        p = prob(x)
        zero = 1 - t.sum(1)
        ce = -(t * np.log(p)).sum() - (zero * np.log(1 - p.sum(1))).sum()
        r = p - t
        return (ce + 0.25 * np.square((r[1::2] - r[::2]) @ PROJECTION.T).sum()) / len(t)

    grad = gradient(prob(z), t)
    m = 0
    for row in range(6):
        for j in range(8):
            h = np.zeros_like(z)
            h[row, j] = 1.0e-5
            m = max(
                m, abs((objective(z + h) - objective(z - h)) / 2.0e-5 - grad[row, j])
            )
    assert m < 1.0e-7, m
    return float(m)


def assess(a, params):
    x = a[:, :448].reshape(-1, 224)
    p = prob(forward(x, params)[2]).reshape(-1, 2, 8)
    assert np.isfinite(p).all()
    delta = (p[:, 1] - p[:, 0]) @ POINTS
    final = (a[:, 488:] - a[:, 480:488]) @ POINTS
    td = (a[:, 472:480] - a[:, 464:472]) @ POINTS

    def subset(g):
        kept = g & (delta > 0.1)
        return {
            "rows": int(g.sum()),
            "predicted": float(delta[g].mean()),
            "actual": float(final[g].mean()),
            "zero_mse": float(np.square(final[g]).mean()),
            "mse": float(np.square(final[g] - delta[g]).mean()),
            "td_mse": float(np.square(td[g] - delta[g]).mean()),
            "changes": int(kept.sum()),
            "mean_selected": float(final[kept].mean()) if kept.any() else None,
            "total_per_decision": float(final[kept].sum() / g.sum()),
        }

    return {
        "all": subset(np.ones(len(a), bool)),
        "discards": subset((a[:, 454] == 1) & (a[:, 455] == 1)),
        "response": subset(a[:, 203] == 1),
    }


def fit(folder):
    start = monotonic()
    error = sanity()
    check(folder, start)
    train, held = load(folder)
    x = train[:, :448].reshape(-1, 224).copy()
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").clip(0.015, None).astype("f")
    x -= mu
    x /= sd
    x = x.reshape(-1, 448)
    dims = [224, 80, 40, 8]
    seed = 115327
    rng = np.random.default_rng(seed)
    params = []
    for a, b in itertools.pairwise(dims):
        params.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, v, d = params
    v *= 0.1
    base = train[:, 464:480].reshape(-1, 8).mean(0, dtype="d")
    d[:] = np.log(base / (1 - base.sum()))
    ma = [np.zeros_like(p) for p in params]
    ms = [np.zeros_like(p) for p in params]
    step = 0
    report = []
    n = 12
    for ep in range(n):
        check(folder, start)
        order = rng.permutation(len(train))
        for i in range(0, len(order), 1024):
            idx = order[i : i + 1024]
            z = x[idx].reshape(-1, 224)
            h, g, y = forward(z, params)
            dy = gradient(prob(y), train[idx, 464:480].reshape(-1, 8))
            step += 1
            rate = (
                0.0025
                * (1 - 0.93 * ep / n)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            update(params, ma, ms, z, h, g, dy, rate)
        ready = [w / sd[:, None], b - (mu / sd) @ w, u, c, v, d]
        report.append(assess(held, ready))
        print(ep + 1, report[-1]["discards"], monotonic() - start, flush=True)
    model = {
        "weights": [p.tolist() for p in ready],
        "layers": dims,
        "train_rows": 2 * len(train),
        "seed": seed,
        "epochs": n,
    }
    save(folder / "csTransition.json", model)
    export("csTransition", model, folder / "csTransition.inc")
    save(
        folder / "evaluation.json",
        {"gradient_error": error, "history": report, "seconds": monotonic() - start},
    )


if __name__ == "__main__":
    fit(Path("build/b15/transitions"))

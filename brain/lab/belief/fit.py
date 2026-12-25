"""Residual count prediction with exact public capacities and finite-population priors."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import itertools
import json
from math import comb
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, digest, read, save
from train_balance import export


def prior(data):
    n = np.rint(data[:, 261] * 4).astype(int)
    slots = np.rint(data[:, 258] * 13).astype(int)
    total = np.rint(slots / data[:, 259]).astype(int)
    if not np.all((total > slots) & (total <= 108)):
        raise ValueError("capacity mismatch")
    counts = np.array([[comb(i, k) for k in range(5)] for i in range(109)], dtype="d")
    q = np.arange(5)
    h = n[:, None] - q
    p = (
        counts[slots[:, None], q]
        * counts[(total - slots)[:, None], np.maximum(0, h)]
        * (h >= 0)
    )
    p = p / counts[total, n, None]
    assert np.allclose(p.sum(1), 1)
    return p


def soft(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def project(x, mean):
    # Row capacity is observed from the exposed melds; columns are the unseen tile counts.
    z = x.reshape(-1, 3, 27, 272)
    tiles = np.rint(4 * z[:, 0, :, 261]).astype("d")
    slots = np.rint(13 * z[:, :, 0, 258]).astype("d")
    wall = tiles.sum(1) - slots.sum(1)
    capacity = np.column_stack([slots, wall])
    stock = np.clip(z[:, :, :, 257].mean(1), 0.001, 1) * tiles
    a = np.concatenate((mean.reshape(-1, 3, 27), stock[:, None, :]), axis=1)
    a = np.maximum(a, 0.00001) * (tiles[:, None, :] > 0)
    for _ in range(48):
        a *= capacity[:, :, None] / np.maximum(1e-15, a.sum(2, keepdims=True))
        a *= tiles[:, None, :] / np.maximum(1e-15, a.sum(1, keepdims=True))
        if np.abs(a.sum(2) - capacity).max() < 1.0e-8:
            break
    return a, {
        "max_capacity_error": float(abs(a.sum(2) - capacity).max()),
        "max_copy_error": float(abs(a.sum(1) - tiles).max()),
    }


def evaluate(held, model):
    a = held.reshape(-1, 280)
    x = a[:, :272]
    y = a[:, 278].astype(int)
    p = prior(x)
    w, b, u, c, v, d = [np.asarray(q, "f") for q in model["weights"]]
    logits = np.maximum(np.maximum(x @ w + b, 0) @ u + c, 0) @ v + d
    p1 = soft(logits + np.log(p.clip(1e-40)))
    valid = x[:, 261] > 0
    ix = np.flatnonzero(valid)
    est = p1 @ np.arange(5)
    balanced, stats = project(x, est)
    stats.update(boards=len(held), rows=len(a), unknown=len(ix))

    def mse(pred):
        return float(np.mean(((pred - y)[valid]) ** 2))

    stats["nll"] = {
        k: float(-np.log(q[ix, y[ix]].clip(1e-30)).mean())
        for k, q in [("prior", p), ("learned", p1)]
    }
    stats["mse"] = {
        "prior": mse(p @ np.arange(5)),
        "old": mse(np.clip(3 * x[:, 256], 0, 4 * x[:, 261])),
        "learned": mse(est),
        "balanced": mse(balanced[:, :3].reshape(-1)),
    }
    wall = held[:, 0, :, 279]
    pre = (4 * held[:, 0, :, 261]) * (
        held[:, 0, 0, 277] / np.sum(4 * held[:, 0, :, 261], axis=1)
    )[:, None]
    stats["wall_mse"] = {
        "prior": float(((pre - wall) ** 2).mean()),
        "balanced": float(((balanced[:, 3] - wall) ** 2).mean()),
    }
    stats["passed"] = bool(
        stats["max_capacity_error"] < 1e-4
        and stats["max_copy_error"] < 1e-4
        and stats["nll"]["learned"] < stats["nll"]["prior"]
        and stats["mse"]["balanced"] < min(stats["mse"]["prior"], stats["mse"]["old"])
    )
    return stats


def run(folder):
    start = monotonic()
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    groups = json.loads((folder / "groups.json").read_text())["groups"]
    if len(groups) != 128 or len(files) != 128:
        raise ValueError("missing batch")
    n = sum(g["counts"][0] for g in groups)
    x = np.empty((n, 3, 27, 280), "f")
    pos = 0
    for i, (name, h) in enumerate(sorted(files.items())):
        check(folder, start)
        p = folder / name
        assert (
            name == f"{151000000 + 500 * i}.raw"
            and digest(p) == h
            and groups[i]["held"] == (i >= 120)
        )
        if i == 120:
            split = pos
        a, counts = read(p, 151000000 + 500 * i, 500)
        assert np.array_equal(counts, groups[i]["counts"])
        x[pos : pos + len(a)] = a
        pos += len(a)
    data = x[:split].reshape(-1, 280)
    held = x[split:]
    valid = np.flatnonzero(data[:, 261] > 0)
    y = data[:, 278].astype(int)
    logprior = np.log(prior(data).clip(1e-40)).astype("f")
    assert logprior[np.arange(len(data)), y].min() > -50
    mu = data[:200000, :272].mean(0, dtype="d").astype("f")
    sd = data[:200000, :272].std(0, dtype="d").clip(0.09, None).astype("f")
    seed = 85301
    rng = np.random.default_rng(seed)
    params = []
    layers = [272, 32, 16, 5]
    for m, n in itertools.pairwise(layers):
        params.extend(
            [(rng.normal(size=(m, n)) * np.sqrt(2 / m)).astype("f"), np.zeros(n, "f")]
        )
    w, b, u, c, v, d = params
    v *= 0.05
    ma = [np.zeros_like(q) for q in params]
    ms = [np.zeros_like(q) for q in params]
    history = []
    step = 0
    epochs = 6
    for ep in range(epochs):
        check(folder, start)
        order = rng.permutation(valid)
        loss = 0
        for i in range(0, len(order), 4096):
            idx = order[i : i + 4096]
            batch = (data[idx, :272] - mu) / sd
            h = np.maximum(batch @ w + b, 0)
            g = np.maximum(h @ u + c, 0)
            p = soft(g @ v + d + logprior[idx])
            rows = np.arange(len(idx))
            loss -= np.log(p[rows, y[idx]].clip(1.0e-20)).sum()
            p[rows, y[idx]] -= 1
            p /= len(idx)
            dg = (p @ v.T) * (g > 0)
            dh = (dg @ u.T) * (h > 0)
            gradients = [
                batch.T @ dh,
                dh.sum(0),
                h.T @ dg,
                dg.sum(0),
                g.T @ p,
                p.sum(0),
            ]
            step += 1
            rate = (
                0.0025
                * (1 - 0.88 * ep / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            for par, m, r, grad in zip(params, ma, ms, gradients, strict=True):
                m *= 0.9
                m += 0.1 * grad
                r *= 0.999
                r += 0.001 * grad * grad
                par -= rate * m / (np.sqrt(r) + 1.0e-8)
        history.append(float(loss / len(order)))
        print(ep, history[-1], flush=True)
    model = {
        "layers": layers,
        "train_rows": len(valid),
        "train_boards": split,
        "seed": seed,
        "history": history,
        "weights": [
            q.tolist() for q in (w / sd[:, None], b - (mu / sd) @ w, u, c, v, d)
        ],
    }
    stats = evaluate(held, model)
    print(stats, flush=True)
    save(folder / "csBelief.json", model)
    export("csBelief", model, folder / "csBelief.inc")
    save(folder / "held.json", stats)


if __name__ == "__main__":
    run(Path("build/b15/belief"))

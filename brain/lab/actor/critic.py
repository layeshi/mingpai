"""Frozen value of the next 762 decision, with no action search in the critic."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import itertools
import json
from pathlib import Path
from time import monotonic

import numpy as np
from fit_actor import forward
from trajectories import check, digest, read, save

POINTS = np.array([1, 6, 3, 18, -1, -6, -1, -6], "f")


def load(folder):
    report = json.loads((folder / "groups.json").read_text())["parts"]
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    assert len(report) == len(hashes) == 256
    rows = np.empty((sum(p["rows"] for p in report), 240), "f")
    offset = 0
    for i, p in enumerate(report):
        first = 153000000 + 250 * i
        path = folder / f"{first}.raw"
        assert digest(path) == hashes[path.name] and p["held"] == (i >= 240)
        a, n = read(path, first, 250)
        assert n == p["games"] and len(a) == p["rows"]
        if i == 240:
            split = offset
        rows[offset : offset + len(a)] = a
        offset += len(a)
    return rows[:split], rows[split:]


def prob(logit):
    pivot = logit.max(1, keepdims=True).clip(min=0)
    e = np.exp(logit - pivot)
    return e / (np.exp(-pivot) + e.sum(1, keepdims=True))


def quality(pred, y):
    neutral = 1 - y.sum(1)
    p = (pred * y).sum(1) + (1 - pred.sum(1)) * neutral
    return {
        "n": len(y),
        "logloss": float(-np.log(p.clip(1e-9)).mean()),
        "mse": float(np.square((pred - y) @ POINTS).mean()),
        "predicted": pred.mean(0, dtype="d").tolist(),
        "actual": y.mean(0, dtype="d").tolist(),
    }


def update(params, ma, ms, x, h, g, dy, rate):
    _w, _b, u, _c, v, _d = params
    dg = (dy @ v.T) * (g > 0)
    dh = (dg @ u.T) * (h > 0)
    grads = [x.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dy, dy.sum(0)]
    for p, m, s, grad in zip(params, ma, ms, grads, strict=True):
        m *= 0.9
        m += 0.1 * grad
        s *= 0.999
        s += 0.001 * grad * grad
        p -= rate * m / (np.sqrt(s) + 1.0e-8)


def build(folder):
    start = monotonic()
    check(folder, start)
    train, held = load(folder)
    train_x = train[:, :224].copy()
    mu = train_x.mean(0, dtype="d").astype("f")
    sd = train_x.std(0, dtype="d").clip(0.015, None).astype("f")
    train_x -= mu
    train_x /= sd
    dims = [224, 80, 40, 8]
    seed = 924614
    rng = np.random.default_rng(seed)
    params = []
    for a, b in itertools.pairwise(dims):
        params.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, v, d = params
    v *= 0.1
    base = train[:, 232:].mean(0)
    d[:] = np.log(base / (1 - base.sum()))
    ma = [np.zeros_like(p) for p in params]
    ms = [np.zeros_like(p) for p in params]
    step = 0
    report = []
    n = 12
    for ep in range(n):
        check(folder, start)
        order = rng.permutation(len(train))
        for i in range(0, len(order), 2048):
            idx = order[i : i + 2048]
            x = train_x[idx]
            h, g, y = forward(x, params)
            dy = (prob(y) - train[idx, 232:]) / len(idx)
            step += 1
            rate = (
                0.0025
                * (1 - 0.93 * ep / n)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            update(params, ma, ms, x, h, g, dy, rate)
        ready = [w / sd[:, None], b - (mu / sd) @ w, u, c, v, d]
        pred = prob(forward(held[:, :224], ready)[2])
        assert np.isfinite(pred).all()
        report.append(quality(pred, held[:, 232:]))
        print(
            ep + 1,
            report[-1]["logloss"],
            report[-1]["mse"],
            monotonic() - start,
            flush=True,
        )
    decision = held[:, 229] != 6
    raw = folder / "critic.bin"
    np.concatenate([p.ravel() for p in ready]).astype("f").tofile(raw)
    save(
        folder / "critic.json",
        {
            "parameters": [p.tolist() for p in ready],
            "shape": dims,
            "hash": digest(raw),
            "train": len(train),
            "seed": seed,
            "epochs": n,
        },
    )
    save(
        folder / "evaluation.json",
        {
            "fixed": quality(np.broadcast_to(base, pred.shape), held[:, 232:]),
            "history": report,
            "other_than_hu": quality(pred[decision], held[decision, 232:]),
            "seconds": monotonic() - start,
        },
    )


if __name__ == "__main__":
    build(Path("build/b15/trajectories"))

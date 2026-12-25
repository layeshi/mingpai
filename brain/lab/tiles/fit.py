"""Learn tile interactions as residuals to the frozen public-action predictor."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import sys
from pathlib import Path
from time import monotonic

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from futures.fit_futures import (
    SOURCE,
    assess_predictions,
    forward,
    gradient,
    prob,
    weights,
)
from join import ROOT, check, data, digest, save, split


def prepare(a, board, tile):
    b, n, _ = split(a)
    assert len(board) == len(b)
    z = forward(a[:, :224], weights(SOURCE))[2]
    side = np.column_stack(
        [
            a[:, 192:212],
            prob(z) * 3,
            a[:, 56:60] * [3, 6, 6, 10],
            a[:, 72:76] * [6, 18, 3, 3],
        ]
    ).astype("f")
    return a, b, n, board, tile, side, z


def local(board, tile, n, side, w):
    u, b, v, c, r, d = w
    s = np.repeat(np.arange(len(n)), n)
    h = np.maximum(board @ u + b, 0)
    suit = h.reshape(-1, 3, 9, 12).mean(2)
    x = np.zeros((len(s), 120), dtype=board.dtype)
    for i, k in enumerate(range(-2, 3)):
        t = tile + k
        valid = t // 9 == tile // 9
        x[valid, i * 12 : i * 12 + 12] = h[s[valid], t[valid]]
    x[:, 60:72] = suit[s, tile // 9]
    x[:, 72:84] = h.mean(1)[s]
    x[:, 84:] = side
    g = np.maximum(x @ v + c, 0)
    return g @ r + d, (board, tile, s, h, x, g)


def backward(cache, w, dz):
    board, tile, s, h, x, g = cache
    dg = (dz @ w[4].T) * (g > 0)
    dx = dg @ w[2].T
    dh = np.zeros_like(h)
    for i, k in enumerate(range(-2, 3)):
        t = tile + k
        valid = t // 9 == tile // 9
        np.add.at(dh, (s[valid], t[valid]), dx[valid, i * 12 : i * 12 + 12])
    dsuit = np.zeros((len(h), 3, 12), h.dtype)
    np.add.at(dsuit, (s, tile // 9), dx[:, 60:72])
    dh += np.repeat(dsuit / 9, 9, axis=1)
    dall = np.zeros((len(h), 12), h.dtype)
    np.add.at(dall, s, dx[:, 72:84])
    dh += dall[:, None, :] / 27
    dh *= h > 0
    dh = dh.reshape(-1, 12)
    return [
        board.reshape(-1, 32).T @ dh,
        dh.sum(0),
        x.T @ dg,
        dg.sum(0),
        g.T @ dz,
        dz.sum(0),
    ]


def init(rng, dtype):
    out = []
    for a, b in [(32, 12), (120, 32), (32, 8)]:
        out.extend(
            [
                (rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype(dtype),
                np.zeros(b, dtype=dtype),
            ]
        )
    return out


def test():
    rng = np.random.default_rng(420485)
    board = rng.normal(size=(3, 27, 32))
    t = np.array([0, 1, 8, 9, 10, 16, 17, 22, 26, 26])
    n = np.array([3, 4, 3])
    side = rng.normal(size=(10, 36))
    w = init(rng, "d")
    grad = rng.normal(size=(10, 8))
    _, cache = local(board, t, n, side, w)
    dw = backward(cache, w, grad)
    err = 0
    for j in range(6):
        for _ in range(8):
            q = rng.normal(size=w[j].shape)
            q /= np.linalg.norm(q)

            def cost(e, j=j, q=q):
                p = w.copy()
                p[j] = p[j] + e * q
                return (local(board, t, n, side, p)[0] * grad).sum()

            err = max(
                err, abs((cost(1.0e-6) - cost(-1.0e-6)) / 2.0e-6 - (q * dw[j]).sum())
            )
    assert err < 1e-6, err
    return float(err)


def fit(folder):
    start = monotonic()
    check(folder, start)
    error = test()
    a, board, tile = data(folder)
    cut = np.searchsorted(a[:, 224], 40480)
    ng = int((a[:cut, 229] == 0).sum())
    train, b, n, h, t, side, z = prepare(a[:cut], board[:ng], tile[:cut])
    held, _, hn, hh, ht, hs, hz = prepare(a[cut:], board[ng:], tile[cut:])
    assert len(b) == 17932 and len(hn) == 3559
    y = train[:, 236:268].reshape(-1, 4, 8).mean(1)
    target = 0.85 * y + 0.15 * prob(z)
    rng = np.random.default_rng(154972)
    w = init(rng, "f")
    w[4].fill(0)
    ma = [np.zeros_like(a) for a in w]
    ms = [np.zeros_like(a) for a in w]
    report = {
        "gradient_error": error,
        "base": assess_predictions(held, prob(hz)),
        "history": [],
    }
    step = 0
    for ep in range(8):
        check(folder, start)
        order = rng.permutation(len(n))
        for k in range(0, len(n), 256):
            j = order[k : k + 256]
            num = n[j]
            pos = np.cumsum(num) - num
            idx = np.arange(num.sum()) + np.repeat(b[j] - pos, num)
            d, cache = local(h[j], t[idx], num, side[idx], w)
            dz = gradient(z[idx] + d, target[idx], y[idx], pos, num)
            step += 1
            rate = (
                0.0015
                * (1 - 0.90 * ep / 8)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            for p, m, v, g in zip(w, ma, ms, backward(cache, w, dz), strict=True):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= rate * m / (np.sqrt(v) + 1.0e-8)
        d, _ = local(hh, ht, hn, hs, w)
        row = assess_predictions(held, prob(hz + d))
        report["history"].append(row)
        print(ep + 1, row["mse"][0], row["anchored"]["full_change"], flush=True)
    report["seconds"] = monotonic() - start
    report["advance"] = bool(
        row["mse"][0] < report["base"]["mse"][0] or row["anchored"]["full_change"] > 0
    )
    check(folder, start)
    save(
        folder / "tile-residual.json",
        {
            "parameters": [p.tolist() for p in w],
            "seed": 154972,
            "teacher": digest(SOURCE),
            "input": digest(folder / "samples.json"),
            "epochs": 8,
        },
    )
    save(folder / "fit.json", report)
    print("advance", report["advance"])


if __name__ == "__main__":
    fit(ROOT / "tiles")

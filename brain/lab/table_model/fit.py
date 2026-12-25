"""Learn joint tile allocation, opponent wait probabilities and conditional releases."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import json
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, digest, read, save

SHIFT = (-2, -1, 1, 2)


def gather(h):
    # Four neighbours without crossing suit boundaries, then three pooled summaries.
    a = np.zeros((*h.shape[:-1], 80), dtype=h.dtype)
    a[..., :24] = h
    core = h[..., :8]
    src = core.reshape(-1, 9, 8)
    buf = a.reshape(-1, 9, 80)
    for j, k in enumerate(SHIFT):
        dest = slice(max(0, -k), min(9, 9 - k))
        orig = slice(max(0, k), min(9, 9 + k))
        buf[:, dest, 24 + j * 8 : 32 + j * 8] = src[:, orig]
    buf[:, :, 56:64] = src.mean(1, keepdims=True)
    a[..., 64:72] = core.mean(2, keepdims=True)
    a[..., 72:80] = core.mean(1, keepdims=True)
    return a


def scatter(g):
    dest = g[..., :24].copy()
    buf = g.reshape(-1, 9, 80)
    grad = np.zeros((*buf.shape[:2], 8), dtype=g.dtype)
    for j, k in enumerate(SHIFT):
        v = slice(max(0, -k), min(9, 9 - k))
        u = slice(max(0, k), min(9, 9 + k))
        grad[:, u] += buf[:, v, 24 + j * 8 : 32 + j * 8]
    grad += buf[:, :, 56:64].mean(1, keepdims=True)
    dest[..., :8] += grad.reshape(*g.shape[:-1], 8)
    dest[..., :8] += g[..., 64:72].mean(2, keepdims=True)
    dest[..., :8] += g[..., 72:80].mean(1, keepdims=True)
    return dest


def affinity(z, dim):
    pivot = z.max(dim, keepdims=True).clip(0)
    w = np.exp(z - pivot)
    return w / (np.exp(-pivot) + w.sum(dim, keepdims=True))


def prior(x):
    base = np.zeros((*x.shape[:-1], 8), dtype=x.dtype)
    n = x[..., 46]
    base[..., 0] = np.log(x[..., 44].clip(0.015) / (x[..., 45] * n).clip(0.015))
    p = x[..., 40:44].clip(1.0e-6, 1 - 1.0e-6)
    base[..., 1:5] = np.log(p / (1 - p))
    base[..., 5] = np.log(24 * x[..., 39].clip(0.0003))
    base[..., 6] = -2.5
    base[..., 7] = 1
    return base


def activate(z):
    pred = 1 / (1 + np.exp(-z.clip(-35, 35)))
    pred[..., 0] = affinity(z[..., 0], 1)
    pred[..., 5] = affinity(z[..., 5], 2)
    return pred


def forward(x, params):
    w, b, u, c, v, d = params
    h = np.maximum(0, x.reshape(-1, 48) @ w + b)
    a = gather(h.reshape(-1, 3, 27, 24)).reshape(-1, 80)
    g = np.maximum(0, a @ u + c)
    return h, a, g, (g @ v + d).reshape(-1, 3, 27, 8)


def backward(x, h, a, g, params, dz):
    _, _, u, _, v, _ = params
    dy = dz.reshape(-1, 8)
    dg = (dy @ v.T) * (g > 0)
    dh = scatter((dg @ u.T).reshape(-1, 3, 27, 80)).reshape(-1, 24) * (h > 0)
    return [
        x.reshape(-1, 48).T @ dh,
        dh.sum(0),
        a.T @ dg,
        dg.sum(0),
        g.T @ dy,
        dy.sum(0),
    ]


def targets(y):
    result = y.copy()
    result[..., 7] = y[..., 7] > 0
    return result


def gradient(pred, y, n):
    dy = pred - targets(y)
    dy[..., 0] = pred[..., 0] * n - y[..., 0]
    return (dy * np.array([1, 5, 7, 0.4, 0.8, 8, 0.55, 0.12], pred.dtype)) / (
        len(pred) * 81
    )


def check_grad():
    rng = np.random.default_rng(82201)
    h = rng.normal(size=(3, 3, 27, 24))
    a = gather(h)
    g = rng.normal(size=a.shape)
    err = abs((a * g).sum() - (scatter(g) * h).sum())
    assert err < 1.0e-8
    return float(err)


def metrics(x, y, p):
    def bce(a, b):
        b = b.astype("d").clip(1e-8, 1 - 1e-8)
        return float(-(a * np.log(b) + (1 - a) * np.log1p(-b)).mean())

    def mse(a, b):
        return float(np.square(a - b).mean(dtype="d"))

    s = x[..., 47] > 0
    n = x[..., 46]
    count = p[..., 0] * n
    stock = n[:, 0] - count.sum(1)
    give = x[..., 39]
    release = y[..., 5]
    return {
        "n": len(x),
        "discard_targets": int(s.sum()),
        "hits": int(y[..., 1][s].sum()),
        "old_hit": bce(y[..., 1][s], x[..., 40][s]),
        "hit": bce(y[..., 1][s], p[..., 1][s]),
        "old_big": bce(y[..., 2][s], x[..., 41][s]),
        "big": bce(y[..., 2][s], p[..., 2][s]),
        "old_ready": bce(y[..., 3], x[..., 42]),
        "ready": bce(y[..., 3], p[..., 3]),
        "old_hold": mse(y[..., 0], x[..., 44].clip(0, n)),
        "hold": mse(y[..., 0], count),
        "old_stock": mse(
            y[:, 0, :, 7], (x[..., 45].mean(1) * n[:, 0]).clip(0, n[:, 0])
        ),
        "stock": mse(y[:, 0, :, 7], stock),
        "old_release": mse(release, give),
        "release": mse(release, p[..., 5]),
        "max_copies_error": float(abs(stock + count.sum(1) - n[:, 0]).max()),
        "predicted_hit": float(p[..., 1][s].mean()),
        "actual_hit": float(y[..., 1][s].mean()),
    }


def load(folder):
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    groups = json.loads((folder / "groups.json").read_text())["parts"]
    assert len(hashes) == len(groups) == 384
    size = sum(q["count"] for q in groups)
    x = np.empty((size, 3, 27, 48), "f")
    y = np.empty((size, 3, 27, 8), "f")
    pos = 0
    for i, q in enumerate(groups):
        first = 153600000 + i * 250
        f = folder / f"{first}.raw"
        assert digest(f) == hashes[f.name] and q["held"] == (i >= 360)
        u, t, m = read(f, first, 250)
        assert len(m) == q["count"]
        if i == 360:
            split = pos
        x[pos : pos + len(m)] = u
        y[pos : pos + len(m)] = t
        pos += len(m)
    assert pos == len(x)
    return x[:split], y[:split], x[split:], y[split:]


def fit(folder):
    start = monotonic()
    check(folder, start)
    err = check_grad()
    x, y, test, ty = load(folder)
    print("observations", len(x), len(test), "gather error", err, flush=True)
    mu = x.reshape(-1, 48).mean(0, dtype="d").astype("f")
    sd = x.reshape(-1, 48).std(0, dtype="d").clip(0.015).astype("f")
    base = prior(x)
    held = prior(test)
    n = x[..., 46].copy()
    x -= mu
    x /= sd
    seed = 519325
    rng = np.random.default_rng(seed)
    params = []
    for i, j in [(48, 24), (80, 24), (24, 8)]:
        params.extend(
            [(rng.normal(size=(i, j)) * np.sqrt(2 / i)).astype("f"), np.zeros(j, "f")]
        )
    w, b, u, c, v, d = params
    v *= 0.06
    ma = [np.zeros_like(q) for q in params]
    ms = [np.zeros_like(q) for q in params]
    step = 0
    report = []
    for ep in range(8):
        check(folder, start)
        order = rng.permutation(len(x))
        for first in range(0, len(x), 128):
            idx = order[first : first + 128]
            rows = x[idx]
            h, a, g, z = forward(rows, params)
            p = activate(z + base[idx])
            grads = backward(rows, h, a, g, params, gradient(p, y[idx], n[idx]))
            step += 1
            rate = 0.003 * (1 - 0.115 * ep) * np.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            for par, m, s, grad in zip(params, ma, ms, grads, strict=True):
                m *= 0.9
                m += 0.1 * grad
                s *= 0.999
                s += 0.001 * grad * grad
                par -= rate * m / (np.sqrt(s) + 1e-8)
        ready = [w / sd[:, None], b - (mu / sd) @ w, u, c, v, d]
        pred = activate(forward(test, ready)[-1] + held)
        assert np.isfinite(pred).all()
        info = metrics(test, ty, pred)
        report.append(info)
        print(ep + 1, info, monotonic() - start, flush=True)
    model = {
        "parameters": [p.tolist() for p in ready],
        "seed": seed,
        "train": len(x),
        "epochs": 8,
        "gather_error": err,
    }
    save(folder / "csTable.json", model)
    save(
        folder / "evaluation.json", {"history": report, "seconds": monotonic() - start}
    )
    values = np.concatenate([p.ravel() for p in ready])
    with (folder / "csTable.inc").open("w") as out:
        print("constexpr float csTable[] = {", file=out)
        for i in range(0, len(values), 8):
            print(
                "    " + ", ".join(f"{q:.8e}f" for q in values[i : i + 8]) + ",",
                file=out,
            )
        print("};", file=out)


if __name__ == "__main__":
    fit(Path("build/b15/joint-table"))

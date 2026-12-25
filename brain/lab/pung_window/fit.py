"""A shared representation of singles, pairs and triples before discarding."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
from time import monotonic

import numpy as np
from samples import ROOT, check, digest, load, save

IMPORTANCE = np.array([1, 0.6, 2, 0.5, 0.8, 0.4], "f")


def inputs(a):
    x = a[:, 12:876].reshape(-1, 27, 32)
    labels = a[:, 876:].reshape(-1, 27, 8)
    counts = np.argmax(x[:, :, :5], 2)
    strata = np.stack([counts == 1, counts == 2, counts >= 3], axis=1).astype("f")
    scales = strata / np.array([6, 4, 3], "f")[None, :, None]
    valid = counts > 0
    b, t = np.where(valid)
    n = valid.sum(1)
    ns = counts.reshape(-1, 3, 9)
    ctx = np.column_stack(
        [
            a[b, 2] / 54,
            a[b, 3] / 4,
            a[b, 4],
            n[b] / 14,
            (counts == 2).sum(1)[b] / 6,
            (counts >= 3).sum(1)[b] / 4,
            ns.sum(2)[b, t // 9] / 14,
            (ns >= 2).sum(2)[b, t // 9] / 5,
        ]
    ).astype("f")
    win = labels[:, :, 2] > 0
    targets = np.stack(
        [
            win,
            labels[:, :, 4],
            win.any(1)[:, None] & ~win,
            labels[:, :, 7],
            win & (labels[:, :, 3] <= 3),
            labels[:, :, 6],
        ],
        axis=2,
    )[b, t].astype("f")
    return x, b, t, scales, ctx, targets, 1 / n[b].astype("f")


def forward(batch, w):
    x, b, t, scales, ctx, _, _ = batch
    p, q, u, v, r, d = w
    h = np.maximum(0, x @ p + q)
    pooled = (scales @ h).reshape(len(x), 36)
    rows = np.column_stack([x[b, t], h[b, t], pooled[b], ctx])
    g = np.maximum(0, rows @ u + v)
    logits = g @ r + d
    return 1 / (1 + np.exp(-np.clip(logits, -40, 40))), (h, rows, g)


def backward(batch, w, cache, grad):
    x, b, t, scales, _, _, _ = batch
    h, rows, g = cache
    dg = (grad @ w[4].T) * (g > 0)
    dr = dg @ w[2].T
    pool = np.add.reduceat(
        dr[:, 44:80], np.flatnonzero(np.r_[True, b[1:] != b[:-1]]), axis=0
    )
    dh = scales.transpose(0, 2, 1) @ pool.reshape(-1, 3, 12)
    dh[b, t] += dr[:, 32:44]
    dh *= h > 0
    dh = dh.reshape(-1, 12)
    return [
        x.reshape(-1, 32).T @ dh,
        dh.sum(0),
        rows.T @ dg,
        dg.sum(0),
        g.T @ grad,
        grad.sum(0),
    ]


def init(rng, dtype):
    w = []
    for i, j in [(32, 12), (88, 32), (32, 6)]:
        w.extend(
            [
                (rng.normal(size=(i, j)) * np.sqrt(2 / i)).astype(dtype),
                np.zeros(j, dtype),
            ]
        )
    return w


def test(a):
    rng = np.random.default_rng(47299)
    batch = tuple(z.astype("d") if z.dtype.kind == "f" else z for z in inputs(a[:6]))
    w = init(rng, "d")
    p, cache = forward(batch, w)
    actual = batch[-2]
    weight = IMPORTANCE * batch[-1][:, None] / 6
    grads = backward(batch, w, cache, weight * (p - actual))

    def cost(par):
        y, _ = forward(batch, par)
        return -np.sum(weight * (actual * np.log(y) + (1 - actual) * np.log(1 - y)))

    worst = 0
    for j in range(len(w)):
        for _ in range(6):
            u = rng.normal(size=w[j].shape)
            u /= np.linalg.norm(u)
            lo = w.copy()
            hi = w.copy()
            lo[j] = w[j] - 1e-6 * u
            hi[j] = w[j] + 1e-6 * u
            worst = max(worst, abs(np.sum(grads[j] * u) - (cost(hi) - cost(lo)) / 2e-6))
    assert worst < 1e-6, worst
    return float(worst)


def measure(a, batch, w):
    p, _ = forward(batch, w)
    x, b, t, _, _, y, weight = batch
    pos = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    old = pos + a[:, 5].astype(int)
    assert np.all(a[:, 876:].reshape(-1, 27, 8)[np.arange(len(a)), t[old], 1] == 1)

    def scores(idx):
        delta = y[idx] - y[old]
        return {
            "changed": int((idx != old).sum()),
            "totals": y[idx].sum(0).tolist(),
            "delta": delta.mean(0, dtype="d").tolist(),
            "se": (delta.std(0, dtype="d", ddof=1) / np.sqrt(len(a))).tolist(),
        }

    def select(singles):
        cost = p[:, 2].copy()
        if singles:
            ok = x[b, t, 1].astype(bool)
            cost[~(ok & ok[old][b])] = 2
        selected = np.minimum.reduceat(
            np.where(
                cost == np.minimum.reduceat(cost, pos)[b], np.arange(len(t)), len(t)
            ),
            pos,
        )
        selected[cost[old] == cost[selected]] = old[cost[old] == cost[selected]]
        return scores(selected)

    def mean(v):
        return (v * weight[:, None]).sum(0, dtype="d") / len(a)

    return {
        "mse": mean((p - y) ** 2).tolist(),
        "reference_mse": mean((y - mean(y)) ** 2).tolist(),
        "predicted": mean(p).tolist(),
        "actual": mean(y).tolist(),
        "original": scores(old),
        "all": select(False),
        "singles": select(True),
    }


def fit(folder):
    start = monotonic()
    check(folder, start)
    a = load(folder)
    i = np.searchsorted(a[:, 0], 142880)
    train, held = a[:i], a[i:]
    error = test(train)
    h = inputs(held)
    rng = np.random.default_rng(531486)
    w = init(rng, "f")
    w[4] *= 0.1
    w[5][:] = [-1.3, -3, -3, 0, -2, -4]
    ma = [np.zeros_like(p) for p in w]
    ms = [np.zeros_like(p) for p in w]
    history = []
    step = 0
    for ep in range(10):
        check(folder, start)
        ix = rng.permutation(len(train))
        for j in range(0, len(train), 512):
            batch = inputs(train[ix[j : j + 512]])
            y, cache = forward(batch, w)
            dz = (y - batch[-2]) * IMPORTANCE * batch[-1][:, None] / len(batch[0])
            step += 1
            rate = (
                0.003
                * (1 - 0.88 * ep / 10)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            for p, m, s, g in zip(
                w, ma, ms, backward(batch, w, cache, dz), strict=True
            ):
                m *= 0.9
                m += 0.1 * g
                s *= 0.999
                s += 0.001 * g * g
                p -= rate * m / (np.sqrt(s) + 1.0e-8)
        r = measure(held, h, w)
        print(
            ep + 1,
            r["mse"][2],
            *[r[k]["totals"][0] for k in ("original", "all", "singles")],
            flush=True,
        )
        history.append(r)
    check(folder, start)
    save(
        folder / "fit.json",
        {
            "gradient_error": error,
            "seconds": monotonic() - start,
            "history": history,
            "advance": max(r["all"]["delta"][0], r["singles"]["delta"][0]) > 0,
        },
    )
    save(
        folder / "model.json",
        {
            "parameters": [p.tolist() for p in w],
            "seed": 531486,
            "source": digest(folder / "samples.json"),
            "epochs": 10,
        },
    )


if __name__ == "__main__":
    fit(ROOT / "pung-window")

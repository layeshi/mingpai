"""Classify mutually exclusive Changsha payout outcomes before bird bonuses."""

from pathlib import Path
import time
import sys
from train_temporal import read, history
from train_balance import export, save, check, np

PAY = np.asarray([0, 1, 6, 3, 18, -1, -6, -1, -6], dtype="f")


def label(a):
    net, win, high, deal, cost, selfdraw, bigself, opp = a[:, 256:264].T
    index = (
        win * (1 + high + 2 * selfdraw)
        + deal * (5 + (cost >= 6))
        + opp * (7 + (net <= -6))
    ).astype("i")
    if not np.array_equal(net, PAY[index]) or not np.array_equal(
        high * selfdraw, bigself
    ):
        raise ValueError("inconsistent payout")
    return index


def fit(src, out):
    out.mkdir()
    start = time.monotonic()
    files = list(read(src))
    n = sum(p.stat().st_size for p, _ in files) // (265 * 4)
    x = np.empty((n, 256), "f")
    y = np.empty(n, "i")
    i = 0
    split = None
    for path, dev in files:
        check(out, start)
        if dev and split is None:
            split = i
        a = history(path)
        x[i : i + len(a)] = a[:, :256]
        y[i : i + len(a)] = label(a)
        i += len(a)
    assert i == n and split == 1909643 and n - split == 100342
    mu = x[:split].mean(0, dtype="d").astype("f")
    sd = x[:150000].std(0, dtype="d").clip(0.035, None).astype("f")
    x -= mu
    x /= sd
    seed = 198
    rng = np.random.default_rng(seed)
    layers = [256, 80, 40, 9]
    params = []
    for a, b in zip(layers, layers[1:]):
        params.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, r, d = params
    d[:] = np.log(np.bincount(y[:split]) / split)
    r *= 0.14
    m = [np.zeros_like(a) for a in params]
    v = [np.zeros_like(a) for a in params]
    idx = np.arange(n - split)

    def forward(inputs):
        h = inputs @ w + b
        np.maximum(h, 0, out=h)
        g = h @ u + c
        np.maximum(g, 0, out=g)
        z = g @ r + d
        z -= z.max(axis=1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(axis=1, keepdims=True)
        return h, g, z

    bs = 3072
    step = 0
    best = np.inf
    metrics = []
    for epoch in range(16):
        check(out, start)
        ids = rng.permutation(split)
        for j in range(0, split - bs + 1, bs):
            indices = ids[j : j + bs]
            inputs = x[indices]
            h, g, dz = forward(inputs)
            dz[idx[:bs], y[indices]] -= 1
            dz /= bs
            dg = (dz @ r.T) * (g > 0)
            dh = (dg @ u.T) * (h > 0)
            grads = [inputs.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dz, dz.sum(0)]
            step += 1
            lr = (
                0.002
                * (1 - 0.95 * epoch / 16)
                * (1 - 0.999**step) ** 0.5
                / (1 - 0.9**step)
            )
            for z, p, q, grad in zip(params, m, v, grads):
                p *= 0.9
                p += 0.1 * grad
                q *= 0.999
                q += 0.001 * grad**2
                z -= lr * p / (np.sqrt(q) + 1.0e-8)
        pred = forward(x[split:])[-1]
        probs = pred[idx, y[split:]]
        loss = float(-np.log(np.maximum(1.0e-15, probs)).mean(dtype="d"))
        mse = float(np.mean((pred @ PAY - PAY[y[split:]]) ** 2))
        print(epoch, loss, mse, round(time.monotonic() - start, 1), flush=True)
        metrics.append(
            dict(
                epoch=epoch,
                loss=loss,
                mse=mse,
                means=pred.mean(axis=0, dtype="d").tolist(),
            )
        )
        save(out / "history.json", metrics)
        if loss < best:
            best = loss
            fitted = [w / sd[:, None], b - (mu / sd) @ w, u, c, r, d]
            model = dict(
                epoch=epoch,
                layers=layers,
                weights=[p.tolist() for p in fitted],
                train=split,
                dev=n - split,
                counts=np.bincount(y[split:]).tolist(),
                seed=seed,
            )
            save(out / "csResults.json", model)
            export("csResults", model, out / "csResults.inc")
    save(out / "done.json", dict(seconds=time.monotonic() - start))


if __name__ == "__main__":
    fit(Path(sys.argv[1]), Path(sys.argv[2]))

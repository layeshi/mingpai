"""Fit a shared utility network to two continuations for each decision.
The difference term removes the common score offset and reduces wall variance.
"""

import itertools
import json
import sys

from train_balance import Path, check, digest, export, np, save, time


def fit(folder, rule, width, seed, epochs, hidden=(80, 40)):
    start = time.monotonic()
    info = json.loads((folder / "samples.json").read_text())

    def load(name):
        path = folder / name
        if digest(path) != info["hashes"][name]:
            raise ValueError(name)
        a = np.fromfile(path, "f").reshape(-1, 2 * width + 16)
        if not np.isfinite(a).all():
            raise ValueError(name)
        return a

    files = sorted(info["hashes"])
    dataset = np.concatenate([load(p) for p in files[:-8]])
    valid = np.concatenate([load(p) for p in files[-8:]])
    rng = np.random.default_rng(seed)
    print("pairs", len(dataset), len(valid), flush=True)
    dims = [width, *hidden, 8]
    params = []
    for a, b in itertools.pairwise(dims):
        params.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, r, d = params
    r *= 0.2
    x = dataset[:100000, : width * 2].reshape(-1, width)
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").clip(0.055, None).astype("f")
    scale = np.array([4, 1, 1, 1, 2, 2, 4, 1], dtype="f")
    d[:] = dataset[:100000, width * 2 :].reshape(-1, 8).mean(0) / scale
    m = [np.zeros_like(a) for a in params]
    v = [np.zeros_like(a) for a in params]

    def forward(rows):
        x = (rows[:, : width * 2].reshape(-1, width) - mu) / sd
        h = x @ w + b
        np.maximum(h, 0, out=h)
        g = h @ u + c
        np.maximum(g, 0, out=g)
        pred = g @ r + d
        dy = pred - rows[:, width * 2 :].reshape(-1, 8) / scale
        return x, h, g, dy

    bs = 1536
    step = 0
    history = []
    best = float("inf")
    for epoch in range(epochs):
        check(folder, start)
        order = rng.permutation(len(dataset))
        for i in range(0, len(order) - bs + 1, bs):
            row = dataset[order[i : i + bs]]
            x, h, g, dy = forward(row)
            e = dy[::2] - dy[1::2]
            dy *= 0.26
            dy[::2] += e
            dy[1::2] -= e
            dy /= bs
            dg = (dy @ r.T) * (g > 0)
            dh = (dg @ u.T) * (h > 0)
            grads = [x.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dy, dy.sum(0)]
            step += 1
            rate = (
                0.002
                * (1 - 0.94 * epoch / epochs)
                * (1 - 0.999**step) ** 0.5
                / (1 - 0.9**step)
            )
            for p, m1, m2, grad in zip(params, m, v, grads):
                m1 *= 0.9
                m1 += 0.1 * grad
                m2 *= 0.999
                m2 += 0.001 * grad**2
                p -= rate * m1 / (np.sqrt(m2) + 1e-8)
        dy = forward(valid)[-1]
        err = (((dy[::2] - dy[1::2]) * scale) ** 2).mean(0, dtype="d")
        loss = err[0] + 10 * err[1] + 8 * err[2] + 12 * err[3]
        history.append(
            {
                "epoch": epoch,
                "err": err.tolist(),
                "loss": loss,
                "elapsed": time.monotonic() - start,
            }
        )
        print(epoch, round(history[-1]["elapsed"], 1), err.round(5), flush=True)
        if epoch == 0 or loss < best:
            best = loss
            # Fold normalization into affine parameters for C++ inference.
            fitted = [w / sd[:, None], b - (mu / sd) @ w, u, c, r * scale, d * scale]
            model = {
                "layers": dims,
                "weights": [a.tolist() for a in fitted],
                "epoch": epoch,
                "train": len(dataset),
                "dev": len(valid),
                "seed": seed,
            }
            name = rule + "Dual"
            save(folder / (name + ".json"), model)
            export(name, model, folder / (name + ".inc"))
        save(folder / "history.json", history)
    save(folder / "done.json", {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    fit(Path(sys.argv[1]), "sc", 178, 155, 17)

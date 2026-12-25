"""Larger risk network with whitening and task-specific loss. Same development walls as History."""

import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np
from train_balance import check, digest, export, save


def fit(folder, rule, out):
    start = time.monotonic()
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    out.mkdir(exist_ok=False, parents=True)
    files = sorted(hashes)

    def read(names):
        a = np.empty((sum((folder / n).stat().st_size for n in names) // 800, 200), "f")
        i = 0
        for name in names:
            path = folder / name
            if digest(path) != hashes[name]:
                raise ValueError(name)
            z = np.fromfile(path, "f").reshape(-1, 200)
            a[i : i + len(z)] = z
            i += len(z)
        return a

    data, dev = read(files[:-2]), read(files[-2:])
    optimize(data, dev, rule, out, start)
    save(
        out / "done.json",
        {
            "seconds": time.monotonic() - start,
            "samples": digest(folder / "samples.json"),
        },
    )


def optimize(data, dev, rule, out, start):
    width = data.shape[1] - 8
    dims = [width, 80, 40, 8]
    seed = 172 if rule == "supply" else 166 + (rule == "sc")
    if rule.endswith("Joint"):
        seed = 201 + rule.startswith("sc")
    if rule == "scRetain":
        seed = 2462
    if rule == "csHorizon":
        seed = 2467
    if rule in ("csTrace", "csTraceAdjust"):
        seed = 20761
    rng = np.random.default_rng(seed)
    params = []
    for a, b in itertools.pairwise(dims):
        params.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, v, d = params
    mu = data[:200000, :width].mean(0, dtype="d").astype("f")
    sd = data[:200000, :width].std(0, dtype="d").clip(0.15, None).astype("f")
    d[:] = data[:, width:].mean(0, dtype="d")
    means = d[:6].clip(0.0001, 0.99)
    d[:6] = np.log(means / (1 - means))
    if rule == "csTraceAdjust":
        d[:2] = 0
    v *= 0.25
    m = [np.zeros_like(p) for p in params]
    r = [np.zeros_like(p) for p in params]

    def forward(rows):
        x = (rows[:, :width] - mu) / sd
        h = x @ w + b
        np.maximum(h, 0, out=h)
        g = h @ u + c
        np.maximum(g, 0, out=g)
        y = g @ v + d
        if rule == "csTraceAdjust":
            prior = rows[:, :2].clip(1.0e-7, 1 - 1.0e-7)
            y[:, :2] += np.log(prior / (1 - prior))
        y[:, :6] = 1 / (1 + np.exp(-y[:, :6].clip(-30, 30)))
        return x, h, g, y

    bs = 4096
    weights = np.array([5, 3, 2, 2, 1, 0.5, 0.6, 0.2], dtype="f")
    if rule == "supply":
        weights = np.array([1, 1, 1, 1, 1, 1, 1, 1], dtype="f")
    if rule == "scRetain":
        weights = np.array([1, 1, 2, 1, 1, 0.5, 2, 0.6], dtype="f")
    if rule == "csHorizon":
        weights = np.array([1, 2.5, 1.4, 4, 1.3, 1, 1, 2], dtype="f")
    if rule in ("csTrace", "csTraceAdjust"):
        weights = np.array([7, 7, 1, 1, 4, 4, 0.8, 0.6], dtype="f")
    history = []
    step = 0
    best = float("inf")
    fixed_epochs = {"scRetain": 20, "csHorizon": 16, "csTrace": 16, "csTraceAdjust": 4}
    epochs = fixed_epochs.get(rule, 12)
    for ep in range(epochs):
        check(out, start)
        order = rng.permutation(len(data))
        for i in range(0, len(order) - bs + 1, bs):
            row = data[order[i : i + bs]]
            x, h, g, y = forward(row)
            dz = (y - row[:, width:]) * (weights / bs)
            if rule in ("csTrace", "csTraceAdjust"):
                # The last two event heads are conditional on a live winning shape.
                dz[:, 4:6] *= row[:, width + 2 : width + 4]
            dg = (dz @ v.T) * (g > 0)
            dh = (dg @ u.T) * (h > 0)
            grads = [x.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dz, dz.sum(0)]
            step += 1
            rate = (
                0.0025
                * (1 - 0.91 * ep / epochs)
                * (1 - 0.999**step) ** 0.5
                / (1 - 0.9**step)
            )
            for p, m1, m2, grad in zip(params, m, r, grads):
                m1 *= 0.9
                m1 += 0.1 * grad
                m2 *= 0.999
                m2 += 0.001 * grad**2
                p -= rate * m1 / (np.sqrt(m2) + 1e-8)
        pred = forward(dev)[3]
        if rule in ("csTrace", "csTraceAdjust"):
            pred[:, 4:6] *= pred[:, 2:4]
        err = ((pred - dev[:, width:]) ** 2).mean(0, dtype="d")
        loss = err[0] + err[1] + 0.3 * err[2] + 0.2 * err[3]
        if rule == "supply":
            loss = err[0] + err[1] + err[2] + err[3]
        history.append(
            {
                "epoch": ep,
                "mse": err.tolist(),
                "loss": loss,
                "elapsed": time.monotonic() - start,
            }
        )
        print(rule, ep, np.round(err, 7), round(history[-1]["elapsed"], 1), flush=True)
        should_save = ep == epochs - 1 if rule in fixed_epochs else loss < best
        if should_save:
            best = loss
            model = {
                "train_rows": len(data),
                "development_rows": len(dev),
                "layers": dims,
                "epoch": ep,
                "seed": seed,
                "weights": [
                    p.tolist() for p in (w / sd[:, None], b - (mu / sd) @ w, u, c, v, d)
                ],
            }
            name = "csSupply" if rule == "supply" else rule + "Threat"
            if rule.endswith("Joint") or rule in fixed_epochs:
                name = rule
            save(out / (name + ".json"), model)
            export(name, model, out / (name + ".inc"))
        save(out / "history.json", history)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for rule in ("sc", "cs"):
        fit(root / (rule + "-history"), rule, root / (rule + "-threat"))

"""Learn mutually exclusive access to each potential winning tile."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import itertools
import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from collect_arrival import check, digest, read, save

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from critic import forward, prob, update
from train_balance import export


def data(folder):
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = json.loads((folder / "groups.json").read_text())["parts"]
    assert len(parts) == len(hashes) == 384
    a = np.empty((27 * sum(x["groups"] for x in parts), 225), "f")
    j = 0
    for i, item in enumerate(parts):
        first = 153400000 + i * 250
        f = folder / f"{first}.raw"
        assert digest(f) == hashes[f.name] and item["held"] == (i >= 360)
        r = read(f, first, 250).reshape(-1, 232)
        if i == 360:
            split = j
        assert len(r) == 27 * item["groups"]
        a[j : j + len(r), :224] = r[:, :224]
        a[j : j + len(r), 224] = r[:, 228]
        j += len(r)
    assert j == len(a)
    return a[:split], a[split:]


def strata(x):
    return (
        np.rint(x[:, 213] * 4).astype(int)
        + 5 * np.minimum(8, (x[:, 223] * 9).astype(int))
        + 45 * np.digitize(x[:, 200], [0.005, 0.02, 0.06, 0.15])
    )


def measure(x, p):
    y = np.eye(9, dtype="f")[x[:, 224].astype(int)]
    q = np.column_stack([1 - p.sum(1), p])
    assert np.isfinite(q).all() and q.min() > -1.0e-5

    def summarize(z):
        draw = z[:, 1] + z[:, 3] + z[:, 5]
        claim = z[:, 2] + z[:, 4] + z[:, 6]
        return np.column_stack((draw, claim, 3 * draw + claim))

    pred, actual = summarize(q), summarize(y)
    return {
        "n": len(x),
        "nll": float(-np.log((q * y).sum(1).clip(1.0e-9)).mean()),
        "mse": np.square(pred - actual).mean(0, dtype="d").tolist(),
        "predicted": pred.mean(0, dtype="d").tolist(),
        "actual": actual.mean(0, dtype="d").tolist(),
    }


def run(folder):
    start = monotonic()
    check(folder, start)
    a, dev = data(folder)
    freq = np.full((225, 9), 0.25)
    np.add.at(freq, (strata(a), a[:, 224].astype(int)), 1)
    freq /= freq.sum(1, keepdims=True)
    baseline = measure(dev, freq[strata(dev), 1:])
    print("frequency", baseline, flush=True)
    mu = a[:, :224].mean(0, dtype="d").astype("f")
    sd = a[:, :224].std(0, dtype="d").clip(0.012).astype("f")
    a[:, :224] -= mu
    a[:, :224] /= sd
    seed = 20191213
    layers = [224, 80, 40, 8]
    rng = np.random.default_rng(seed)
    params = []
    for k, n in itertools.pairwise(layers):
        params.extend(
            [(rng.normal(size=(k, n)) * np.sqrt(2 / k)).astype("f"), np.zeros(n, "f")]
        )
    w, b, u, c, v, d = params
    v *= 0.1
    mass = np.bincount(a[:, 224].astype(int), minlength=9)
    assert mass.min() > 0
    d[:] = np.log(mass[1:] / mass[0])
    ma = [np.zeros_like(p) for p in params]
    ms = [np.zeros_like(p) for p in params]
    step = 0
    epochs = 10
    report = []
    labels = np.eye(9, dtype="f")[:, 1:]
    for ep in range(epochs):
        check(folder, start)
        order = rng.permutation(len(a))
        for i in range(0, len(a), 2048):
            row = a[order[i : i + 2048]]
            x = row[:, :224]
            h, g, y = forward(x, params)
            dy = (prob(y) - labels[row[:, 224].astype(int)]) / len(row)
            step += 1
            rate = (
                0.002
                * (1 - 0.95 * ep / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            update(params, ma, ms, x, h, g, dy, rate)
        ready = [w / sd[:, None], b - (mu / sd) @ w, u, c, v, d]
        p = prob(forward(dev[:, :224], ready)[2])
        score = measure(dev, p)
        report.append(score)
        print(ep + 1, score["nll"], score["mse"], monotonic() - start, flush=True)
    model = {
        "layers": layers,
        "weights": [p.tolist() for p in ready],
        "train_rows": len(a),
        "seed": seed,
        "epochs": epochs,
    }
    save(folder / "csArrival.json", model)
    export("csArrival", model, folder / "csArrival.inc")
    save(
        folder / "held.json",
        {"baseline": baseline, "history": report, "seconds": monotonic() - start},
    )


if __name__ == "__main__":
    run(Path("build/b15/arrival"))

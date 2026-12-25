"""Shared legal-action softmax and value predictions, trained on complete decision groups."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import itertools
import json
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, digest, read, save
from train_balance import export


def load(folder):
    manifest = json.loads((folder / "samples.json").read_text())["hashes"]
    assert len(manifest) == 96
    info = json.loads((folder / "groups.json").read_text())["parts"]
    rows = np.empty((sum(p["rows"] for p in info), 240), "f")
    pos = 0
    for i, (name, h) in enumerate(sorted(manifest.items())):
        first = 148000000 + 250 * i
        assert (
            name == f"{first}.raw"
            and digest(folder / name) == h
            and info[i]["held"] == (i >= 88)
        )
        a, g = read(folder / name, first, 250)
        assert len(a) == info[i]["rows"] and len(g) == info[i]["decisions"]
        rows[pos : pos + len(a)] = a
        pos += len(a)
        if i == 87:
            split = pos
    return rows[:split], rows[split:]


def expand(first, length):
    begin = np.cumsum(length) - length
    return begin, np.arange(int(length.sum())) + np.repeat(first - begin, length)


def softmax(scores, begin, length):
    e = np.exp(scores - np.repeat(np.maximum.reduceat(scores, begin), length))
    return e / np.repeat(np.add.reduceat(e, begin), length)


def forward(x, params):
    w, b, u, c, v, d = params
    h = np.maximum(0, x @ w + b)
    g = np.maximum(0, h @ u + c)
    return h, g, g @ v + d


def evaluate(dev, params):
    begin = np.where(dev[:, 228] == 0)[0]
    length = dev[begin, 227].astype(int)
    target = np.where(dev[:, 230] == 1)[0]
    out = forward(dev[:, :224], params)[2]
    assert np.isfinite(out).all()
    p = softmax(out[:, 0], begin, length)
    picks = np.minimum.reduceat(
        np.where(
            p == np.repeat(np.maximum.reduceat(p, begin), length),
            np.arange(len(p)),
            len(p),
        ),
        begin,
    )
    ok = picks == target
    report = {
        "decisions": len(begin),
        "rows": len(dev),
        "accuracy": float(ok.mean()),
        "nll": float(-np.log(p[target].clip(1.0e-12)).mean()),
        "group": {},
    }
    for key, col, types in [("action", 229, range(8)), ("teacher", 226, range(2, 6))]:
        for i in types:
            m = dev[target, col] == i
            report["group"][key + str(i)] = {
                "count": int(m.sum()),
                "correct": int(ok[m].sum()),
            }
    return report


def run(folder):
    start = monotonic()
    train, dev = load(folder)
    begin = np.where(train[:, 228] == 0)[0]
    length = train[begin, 227].astype(int)
    chosen = np.where(train[:, 230] == 1)[0]
    assert np.array_equal(np.add.reduceat(train[:, 230], begin), np.ones(len(begin)))
    weight = np.where(np.maximum.reduceat(train[:, 229], begin) >= 6, 3.0, 1.0).astype(
        "f"
    )
    seed = 50791
    rng = np.random.default_rng(seed)
    layers = [224, 80, 40, 8]
    mu = train[:, :224].mean(0, dtype="d").astype("f")
    sd = train[:, :224].std(0, dtype="d").clip(0.012, None).astype("f")
    train[:, :224] -= mu
    train[:, :224] /= sd
    params = []
    for a, b in itertools.pairwise(layers):
        params.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, v, d = params
    v *= 0.2
    ma = [np.zeros_like(p) for p in params]
    ms = [np.zeros_like(p) for p in params]
    step = 0
    history = []
    epochs = 14
    for ep in range(epochs):
        check(folder, start)
        order = rng.permutation(len(begin))
        loss = 0
        for first in range(0, len(order), 768):
            idx = order[first : first + 768]
            sizes = length[idx]
            groups, rows = expand(begin[idx], sizes)
            actions = chosen[idx]
            selected = groups + actions - begin[idx]
            x = train[rows, :224]
            h, g, y = forward(x, params)
            p = softmax(y[:, 0], groups, sizes)
            loss -= np.log(p[selected].clip(1.0e-12)).sum()
            p[selected] -= 1
            dy = np.zeros_like(y)
            dy[:, 0] = p * np.repeat(weight[idx], sizes)
            actual = train[actions, 232:239].copy()
            actual[:, [0, 4]] /= 6
            pred = y[selected, 1:].copy()
            for k in (1, 2, 3, 5, 6):
                pred[:, k] = 1 / (1 + np.exp(-pred[:, k].clip(-30, 30)))
            dy[selected, 1:] = (pred - actual) * np.array(
                [0.16, 0.1, 0.12, 0.1, 0.2, 0.07, 0.12], "f"
            )
            dy /= len(idx)
            dg = (dy @ v.T) * (g > 0)
            dh = (dg @ u.T) * (h > 0)
            grads = [x.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dy, dy.sum(0)]
            step += 1
            rate = (
                0.002
                * (1 - 0.9 * ep / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            for par, m, r, grad in zip(params, ma, ms, grads, strict=True):
                m *= 0.9
                m += 0.1 * grad
                r *= 0.999
                r += 0.001 * grad * grad
                par -= rate * m / (np.sqrt(r) + 1e-8)
        history.append(float(loss / len(order)))
        print(ep, history[-1], monotonic() - start, flush=True)
    ready = [w / sd[:, None], b - (mu / sd) @ w, u, c, v, d]
    stats = evaluate(dev, ready)
    model = {
        "weights": [q.tolist() for q in ready],
        "layers": layers,
        "train_rows": len(train),
        "decisions": len(begin),
        "epochs": epochs,
        "seed": seed,
    }
    save(folder / "csActor.json", model)
    export("csActor", model, folder / "csActor.inc")
    save(folder / "normalization.json", {"mean": mu.tolist(), "std": sd.tolist()})
    save(folder / "history.json", history)
    save(folder / "held.json", stats)
    save(folder / "done.json", {"seconds": monotonic() - start})
    print(stats, flush=True)


if __name__ == "__main__":
    run(Path("build/b15/actor-il"))

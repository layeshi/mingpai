"""Train a shared action-value network on paired, fully settled cs-v2 branches."""

import argparse
import itertools
import json
import os
import sys
from pathlib import Path
from time import monotonic

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import numpy as np
from evaluate import ROOT, check, digest, save
from samples import BATCH, FIRST, HELD, WALLS, read
from train_balance import export

sys.path.insert(0, str(ROOT / "lab/actor"))
from critic import forward, prob, update

SEED, EPOCHS, LAYERS = 281226, 16, [256, 80, 40, 8]
# Six mutually exclusive events plus an implicit neutral outcome. The last
# two outputs correct approximate payouts to actual unmultiplied ledger entries.
# Columns: ron, big ron, self, big self, deal-in, paid self, net error, cost error.
# Rows follow sampled::Outcome. The score labels include stacked wins and
# multiple payees. No amount is used to infer the type of a win.
PROJECT = np.array(
    [
        [1.5, 6.75, 7.5, 20, -2.4, -3, 6, 0],
        [1, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 2.4, 0, 0, 6],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
    ],
    "f",
)
SCALE = np.array([0.20, 1.2, 2.0, 1.8, 0.35, 1.0, 1.7, 0.5], "f")


def unpack(y):
    net, win, big, loss, cost, draw, high_draw, paid = y.T
    t = np.column_stack(
        [
            win - draw - big + high_draw,
            big - high_draw,
            draw - high_draw,
            high_draw,
            loss,
            paid,
            net * 0,
            cost * 0,
        ]
    )
    t[:, 6:] = (y - t @ PROJECT.T)[:, [0, 4]] / 6
    if not np.allclose(t @ PROJECT.T, y, atol=2e-6):
        raise ValueError("event and payment projection")
    return t


def decode(z):
    p = z.copy()
    p[:, :6] = prob(z[:, :6])
    return p


def gradient(p, target):
    e = p - target
    # Add a loss on the predicted difference between two actions on the
    # same wall and seat. Keep complete pairs in every minibatch.
    g = ((e[1::2] - e[::2]) @ PROJECT.T * SCALE**2) @ PROJECT
    correction = np.empty_like(e)
    correction[1::2], correction[::2] = g, -g
    q = p[:, :6]
    c = correction[:, :6]
    e[:, :6] += q * (c - (c * q).sum(1, keepdims=True))
    e[:, 6:] += correction[:, 6:]
    return e / len(p)


def objective(p, t):
    q, y = p[:, :6], t[:, :6]
    loss = -(np.log(q.clip(1e-25)) * y).sum()
    loss -= (np.log((1 - q.sum(1)).clip(1e-25)) * (1 - y.sum(1))).sum()
    e = p - t
    pair = (e[1::2] - e[::2]) @ PROJECT.T
    return float(
        (loss + 0.5 * ((e[:, 6:] ** 2).sum() + ((pair * SCALE) ** 2).sum())) / len(p)
    )


def check_gradient():
    rng = np.random.default_rng(8543)
    z = rng.normal(size=(8, 8))
    t = decode(rng.normal(size=z.shape))
    g = gradient(decode(z), t)
    err = 0.0
    for i in range(z.size):
        h = np.zeros_like(z)
        h.flat[i] = 1.0e-5
        diff = (objective(decode(z + h), t) - objective(decode(z - h), t)) / 2.0e-5
        err = max(err, abs(diff - g.flat[i]))
    if err > 1.0e-7:
        raise ValueError(f"gradient error {err}")
    return float(err)


def assess(held, params):
    x = held[:, :512].reshape(-1, 256)
    y = held[:, 528:].reshape(-1, 8)
    p = decode(forward(x, params)[2].astype("d"))
    pred = p @ PROJECT.T
    delta = pred[1::2] - pred[::2]
    actual = y[1::2] - y[::2]
    chosen = delta[:, 0] > 0.25
    return {
        "loss": objective(p, unpack(y)),
        "net_mse": float(np.square(pred[:, 0] - y[:, 0]).mean()),
        "pair_mse": np.square(delta - actual).mean(0).tolist(),
        "fixed_pair_mse": np.square(actual).mean(0, dtype="d").tolist(),
        "switched": int(chosen.sum()),
        "delta_sums": actual[chosen].sum(0).tolist(),
        "full_net_delta_sum": int((held[chosen, 523] - held[chosen, 522]).sum()),
    }


def dataset(folder):
    plan = json.loads((folder / "plan.json").read_text())
    groups = json.loads((folder / "checked.json").read_text())["groups"]
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    if not (
        plan["versions"]["cs"] == "cs-v2"
        and plan["first"] == FIRST
        and plan["count"] == WALLS
        and plan["batch"] == BATCH
        and len(groups) == len(hashes) == WALLS // BATCH
    ):
        raise ValueError("wrong sample plan")
    a = np.empty((sum(g["pairs"] for g in groups), 544), "f")
    pos = split = 0
    for i, g in enumerate(groups):
        first = FIRST + BATCH * i
        path = folder / f"{first}.raw"
        held = first >= FIRST + WALLS - HELD
        if (
            g["first"] != first
            or held != g["held"]
            or digest(path) != hashes[path.name]
        ):
            raise ValueError(path)
        part = read(path, first, BATCH)
        if len(part) != g["pairs"]:
            raise ValueError(path)
        a[pos : pos + len(part)] = part
        pos += len(part)
        if not held:
            split = pos
    if not (
        0 < split < len(a)
        and a[:split, 512].max() < WALLS - HELD <= a[split:, 512].min()
    ):
        raise ValueError("overlapping splits")
    return a[:split], a[split:]


def fit(train, held, out, epochs):
    start = monotonic()
    out.mkdir(parents=True, exist_ok=False)
    info = {
        "rule": "cs-v2",
        "layers": LAYERS,
        "epochs": epochs,
        "seed": SEED,
        "train_pairs": len(train),
        "held_pairs": len(held),
        "gradient_error": check_gradient(),
        "inputs": 256,
        "trainer": digest(Path(__file__)),
        "numpy": np.__version__,
    }
    save(out / "plan.json", info)
    x = train[:, :512].reshape(-1, 256).copy()
    target = unpack(train[:, 528:].reshape(-1, 8)).reshape(-1, 16)
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").clip(0.02, None).astype("f")
    x -= mu
    x /= sd
    x = x.reshape(-1, 512)
    rng = np.random.default_rng(SEED)
    params = []
    for a, b in itertools.pairwise(LAYERS):
        params.extend(
            [(rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, v, d = params
    v *= 0.06
    means = target.reshape(-1, 8).mean(0, dtype="d")
    d[:6] = np.log(means[:6] / (1 - means[:6].sum()))
    d[6:] = means[6:]
    ma, ms = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        check(out, start)
        order = rng.permutation(len(train))
        for i in range(0, len(order), 1024):
            idx = order[i : i + 1024]
            batch = x[idx].reshape(-1, 256)
            h, g, z = forward(batch, params)
            dy = gradient(decode(z), target[idx].reshape(-1, 8))
            step += 1
            rate = (
                0.0022
                * (1 - 0.95 * (epoch - 1) / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            update(params, ma, ms, batch, h, g, dy, rate)
        ready = [w / sd[:, None], b - (mu / sd) @ w, u, c, v, d]
        r = assess(held, ready)
        history.append(r)
        print(
            epoch,
            r["loss"],
            r["pair_mse"][0],
            r["switched"],
            r["delta_sums"][0],
            round(monotonic() - start, 2),
            flush=True,
        )
        if r["loss"] < best:
            best = r["loss"]
            selected = epoch
            frozen = [p.copy() for p in ready]
    model = {"layers": LAYERS, "weights": [p.tolist() for p in frozen]}
    export("csGold", model, out / "csGold.inc")
    # Keep a small held-out prediction fixture for the C++ round trip.
    z = held[:512, :512].reshape(-1, 256)
    np.column_stack([z, forward(z, frozen)[2]]).astype("f").tofile(out / "parity.raw")
    save(
        out / "fit.json",
        dict(
            **info,
            selected=selected,
            history=history,
            model=digest(out / "csGold.inc"),
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    root = parser.parse_args().build
    fit(*dataset(root / "pairs"), root / "network", EPOCHS)

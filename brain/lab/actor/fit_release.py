"""Fine-tune the same action value network with raw or draw-adjusted paired outcomes."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import json
from pathlib import Path
from time import monotonic

import numpy as np
from critic import POINTS, check, digest, forward, prob, save, update
from releases import read
from train_balance import export

# Map disjoint event probabilities to the eight measured outcomes.
EVENTS = np.asarray(
    [
        POINTS,
        [1, 1, 1, 1, 0, 0, 0, 0],
        [0, 1, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 6, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 1],
    ],
    "f",
)
SCALE = np.array([0.25, 1.5, 2.5, 2, 0.4, 1, 2, 0.5], "f")


def unmap(outcomes, paid_big=None):
    net, win, big, deal, cost, self_draw, high_draw, paid = outcomes.T
    legacy = paid_big is None
    if legacy:
        paid_big = (cost == 6) | (net == -6)
    result = np.column_stack(
        (
            win - self_draw - big + high_draw,
            big - high_draw,
            self_draw - high_draw,
            high_draw,
            deal * (1 - paid_big),
            deal * paid_big,
            paid * (1 - paid_big),
            paid * paid_big,
        )
    )
    assert np.isin(result, [0, 1]).all() and (result.sum(1) <= 1).all()
    if legacy:
        assert np.array_equal(result @ EVENTS.T, outcomes)
    return result


def gradient(p, target, diff):
    pred = (p[1::2] - p[::2]) @ EVENTS.T
    d = (pred - diff) * SCALE**2 @ EVENTS
    adj = np.empty_like(p)
    adj[1::2] = d
    adj[::2] = -d
    return (p - target + p * (adj - (p * adj).sum(1, keepdims=True))) / len(p)


def verify():
    rng = np.random.default_rng(316257)
    z = rng.normal(size=(8, 8))
    target = prob(rng.normal(size=z.shape))
    diff = rng.normal(size=(4, 8))

    def obj(z):
        p = prob(z)
        ce = (
            -(target * np.log(p)).sum()
            - ((1 - target.sum(1)) * np.log(1 - p.sum(1))).sum()
        )
        return (
            ce + 0.5 * np.square(((p[1::2] - p[::2]) @ EVENTS.T - diff) * SCALE).sum()
        ) / len(p)

    g = gradient(prob(z), target, diff)
    err = 0
    for j in range(z.size):
        delta = np.zeros_like(z)
        delta.flat[j] = 1.0e-5
        err = max(err, abs(g.flat[j] - (obj(z + delta) - obj(z - delta)) / 2.0e-5))
    assert err < 1.0e-7
    return float(err)


def load(folder):
    manifest = json.loads((folder / "samples.json").read_text())["hashes"]
    report = json.loads((folder / "report.json").read_text())
    assert len(manifest) == len(report["parts"]) == 256
    chunks = []
    for i, item in enumerate(report["parts"]):
        first = 153200000 + 250 * i
        f = folder / f"{first}.raw"
        assert digest(f) == manifest[f.name] and item["held"] == (i >= 240)
        a, n = read(f, first, 250)
        assert len(a) == item["rows"] and n == item["checked"]
        chunks.append(a)
    split = sum(len(c) for c in chunks[:240])
    assert split == report["train"]
    a = np.concatenate(chunks)
    coef = np.array(report["analysis"]["ready"]["coef"], "f")
    return a[:split], a[split:], coef


def assess(held, params):
    p = prob(forward(held[:, :448].reshape(-1, 224), params)[2])
    pred = (p[1::2] - p[::2]) @ EVENTS.T
    actual = held[:, 472:480] - held[:, 464:472]
    select = pred[:, 0] > 0.1
    return {
        "mse": np.square(pred - actual).mean(0, dtype="d").tolist(),
        "fixed_zero": np.square(actual).mean(0, dtype="d").tolist(),
        "switches": int(select.sum()),
        "net_change": float((actual[:, 0] * select).mean()),
        "sum": actual[select].sum(0).tolist(),
    }


def run(folder):
    start = monotonic()
    check(folder, start)
    err = verify()
    train, held, coef = load(folder)
    source = folder.parent / "transitions/csTransition.json"
    initial = [np.asarray(x, "f") for x in json.loads(source.read_text())["weights"]]
    x = train[:, :448].reshape(-1, 224).copy()
    old = prob(forward(x, initial)[2])
    version = train[:, 459]
    assert np.all(version == 0) or np.all(version == 2)
    paid_big = train[:, 457:459].reshape(-1) if version[0] == 2 else None
    truth = unmap(train[:, 464:480].reshape(-1, 8), paid_big)
    target = (0.7 * truth + 0.3 * old).reshape(-1, 16)
    mu = x.mean(0, dtype="d").astype("f")
    sd = x.std(0, dtype="d").clip(0.015, None).astype("f")
    x -= mu
    x /= sd
    x = x.reshape(-1, 448)
    report = {
        "source": digest(source),
        "gradient_error": err,
        "original": assess(held, initial),
        "held": len(held),
    }
    for name, adjust in (("csReleaseRaw", False), ("csRelease", True)):
        params = [p.copy() for p in initial]
        w, b, u, c, v, d = params
        b += mu @ w
        w *= sd[:, None]
        ma = [np.zeros_like(p) for p in params]
        ms = [np.zeros_like(p) for p in params]
        delta = train[:, 472:480] - train[:, 464:472]
        if adjust:
            delta += train[:, 480:] @ coef
        rng = np.random.default_rng(530143)
        step = 0
        report[name] = []
        for ep in range(6):
            check(folder, start)
            order = rng.permutation(len(train))
            for i in range(0, len(order), 1024):
                idx = order[i : i + 1024]
                z = x[idx].reshape(-1, 224)
                h, g, y = forward(z, params)
                dy = gradient(prob(y), target[idx].reshape(-1, 8), delta[idx])
                step += 1
                rate = (
                    0.0005
                    * (1 - 0.15 * ep)
                    * np.sqrt(1 - 0.999**step)
                    / (1 - 0.9**step)
                )
                update(params, ma, ms, z, h, g, dy, rate)
            ready = [w / sd[:, None], b - (mu / sd) @ w, u, c, v, d]
            stats = assess(held, ready)
            report[name].append(stats)
            print(
                name,
                ep + 1,
                stats["mse"][0],
                stats["switches"],
                stats["net_change"],
                flush=True,
            )
        model = {
            "layers": [224, 80, 40, 8],
            "weights": [p.tolist() for p in ready],
            "seed": 530143,
            "train_rows": 2 * len(train),
            "epochs": 6,
        }
        export(name, model, folder / f"{name}.inc")
        save(folder / f"{name}.json", model)
    report["seconds"] = monotonic() - start
    save(folder / "comparison-fit.json", report)


if __name__ == "__main__":
    run(Path("build/b15/release"))

"""A clipped on-policy update on complete games. The policy sees only observation features."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from fit_actor import check, digest, expand, export, forward, save, softmax
from rollout import read_rollout, weights


def load(folder):
    manifest = json.loads((folder / "samples.json").read_text())["hashes"]
    plan = json.loads((folder / "plan.json").read_text())
    doc = json.loads((folder / "rollout.json").read_text())
    source = Path(doc["source"])
    assert digest(source) == doc["policy_hash"]
    info = doc["parts"]
    assert len(manifest) == len(info) == plan["count"] // 250
    paired = doc.get("paired", False)
    rows = np.empty((sum(p["rows"] for p in info), 252 if paired else 244), "f")
    pos = 0
    for i, (name, h) in enumerate(sorted(manifest.items())):
        first = plan["first"] + i * 250
        assert name == f"{first}.raw" and digest(folder / name) == h
        a, g = read_rollout(folder / name, first, 250, paired)
        assert len(a) == info[i]["rows"] and len(g) == info[i]["decisions"]
        assert info[i]["held"] == (i >= len(info) - 8)
        if i == len(info) - 8:
            split = pos
        rows[pos : pos + len(a)] = a
        pos += len(a)
    return rows[:split], rows[split:], source


def baseline(train, params, begin, utility=None):
    est = []
    for i in range(0, len(train), 65536):
        y = forward(train[i : i + 65536, :224], params)[-1]
        for k in (2, 3, 4, 6, 7):
            y[:, k] = 1 / (1 + np.exp(-y[:, k].clip(-30, 30)))
        if utility is not None:
            # The critic predicts pre-bird score and cost in units of six.
            y[:, 1] *= 6
            y[:, 5] *= 6
            y[:, 0] = 1.5 * y[:, 1]
            est.append(y @ utility)
            continue
        est.append(
            1.5 * 6 * y[:, 1]
            + 1.5 * y[:, 2]
            + 2.8 * y[:, 3]
            - 4.2 * y[:, 4]
            - 0.45 * 6 * y[:, 5]
        )
    return np.add.reduceat(np.concatenate(est) * train[:, 232], begin)


def validate(a, params):
    start = np.flatnonzero(a[:, 228] == 0)
    sizes = a[start, 227].astype(int)
    old = a[:, 232].clip(1e-12)
    p = softmax(forward(a[:, :224], params)[2][:, 0], start, sizes).clip(1e-12)
    if not np.isfinite(p).all():
        raise ValueError("invalid policy")
    shift = np.add.reduceat(old * np.log(old / p), start)
    change = np.maximum.reduceat(p, start) - np.maximum.reduceat(
        np.where(old == np.repeat(np.maximum.reduceat(old, start), sizes), p, 0), start
    )
    return {
        "groups": len(start),
        "divergence": float(shift.mean()),
        "changed_top": float((change > 1e-6).mean()),
        "per_opponent_group": [
            float(shift[a[start, 226] == i].mean()) for i in range(3)
        ],
    }


def improve(folder, name, seed, *, utility=None):
    start = monotonic()
    a, dev, source = load(folder)
    params = weights(source)
    initial = validate(dev, params)
    assert abs(initial["divergence"]) < 1e-5
    begin = np.flatnonzero(a[:, 228] == 0)
    sizes = a[begin, 227].astype(int)
    chosen = np.flatnonzero(a[:, 230] == 1)
    paired = a.shape[1] == 252
    if utility is not None:
        utility = np.asarray(utility, "f")
        if utility.shape != (8,) or not np.isfinite(utility).all():
            raise ValueError("expected eight reward weights")
    if paired:
        alternate = np.flatnonzero(a[:, 235] == 1)
        reward_weights = np.array([0.3, 1.05, 1.35, 5.5, -5, -0.6, 0, 0], "f")
        if utility is not None:
            reward_weights = utility
        advantage = (a[chosen, 236:244] - a[chosen, 244:252]) @ reward_weights
        if json.loads((folder / "rollout.json").read_text()).get("distinct", False):
            prob = a[:, 232].astype("d")
            other = 1 - prob[chosen] / np.add.reduceat(prob, begin)
            advantage *= np.maximum(other, 0.20)
        if np.any(advantage[alternate == chosen] != 0):
            raise ValueError("identical action changed reward")
        advantage /= max(0.01, np.sqrt(np.mean(advantage**2)))
    else:
        full, plain, win, high, loss, cost, _, _ = a[chosen, 236:244].T
        reward = (
            0.3 * full
            + 1.05 * plain
            + 1.5 * win
            + 2.8 * high
            - 4.2 * loss
            - 0.45 * cost
        )
        if utility is not None:
            reward = a[chosen, 236:244] @ utility
        advantage = reward - baseline(a, params, begin, utility)
        advantage = (advantage - advantage.mean()) / max(0.01, advantage.std())
    stats = json.loads((folder.parent / "actor-il/normalization.json").read_text())
    mu, sd = [np.asarray(stats[k], "f") for k in ("mean", "std")]
    w, b, u, c, v, d = params
    b += mu @ w
    w *= sd[:, None]
    a[:, :224] -= mu
    a[:, :224] /= sd
    m = [np.zeros_like(p) for p in params]
    r = [np.zeros_like(p) for p in params]
    rng = np.random.default_rng(seed)
    epochs = 3
    step = 0
    report = []
    for ep in range(epochs):
        check(folder, start)
        order = rng.permutation(len(begin))
        clipped = 0
        for offset in range(0, len(order), 768):
            idx = order[offset : offset + 768]
            n = sizes[idx]
            groups, rows = expand(begin[idx], n)
            select = chosen[idx]
            local = groups + select - begin[idx]
            x = a[rows, :224]
            h, g, y = forward(x, params)
            p = softmax(y[:, 0], groups, n)
            adv = advantage[idx]
            ratio = p[local] / a[select, 232].clip(1e-12)
            use = np.where(adv > 0, ratio <= 1.15, ratio >= 0.85)
            clipped += int((~use).sum())
            coeff = ratio * adv * use * (0.5 if paired else 1.0)
            dy = np.zeros_like(y)
            dy[:, 0] = 0.22 * (p - a[rows, 232]) + p * np.repeat(coeff, n)
            dy[local, 0] -= coeff
            if paired:
                # Both choices are independent draws from the frozen policy at the same state.
                other = alternate[idx]
                alt_local = groups + other - begin[idx]
                alt_ratio = p[alt_local] / a[other, 232].clip(1e-12)
                reverse_use = np.where(adv < 0, alt_ratio <= 1.15, alt_ratio >= 0.85)
                rev = -0.5 * alt_ratio * adv * reverse_use
                dy[:, 0] += p * np.repeat(rev, n)
                dy[alt_local, 0] -= rev
            # Update the auxiliary heads from the same complete settlements.
            truth = a[select, 237:244].copy()
            truth[:, [0, 4]] /= 6
            q = y[local, 1:].copy()
            for k in (1, 2, 3, 5, 6):
                q[:, k] = 1 / (1 + np.exp(-q[:, k].clip(-30, 30)))
            dy[local, 1:] = 0.025 * (q - truth)
            dy /= len(idx)
            dg = (dy @ v.T) * (g > 0)
            dh = (dg @ u.T) * (h > 0)
            grads = [x.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dy, dy.sum(0)]
            step += 1
            rate = (
                0.00020
                * (1 - 0.65 * ep / epochs)
                * np.sqrt(1 - 0.999**step)
                / (1 - 0.9**step)
            )
            for par, ma, ms, grad in zip(params, m, r, grads, strict=True):
                ma *= 0.9
                ma += 0.1 * grad
                ms *= 0.999
                ms += 0.001 * grad * grad
                par -= rate * ma / (np.sqrt(ms) + 1e-8)
        ready = [w / sd[:, None], b - (mu / sd) @ w, u, c, v, d]
        drift = validate(dev, ready)
        report.append({"epoch": ep, "clipped": clipped / len(begin), "held": drift})
        print(report[-1], flush=True)
    model = {
        "layers": [224, 80, 40, 8],
        "weights": [q.tolist() for q in ready],
        "train_rows": len(a),
        "decisions": len(begin),
        "source": digest(source),
        "epoch_count": epochs,
        "paired": paired,
        "seed": seed,
    }
    if utility is not None:
        model["utility"] = utility.tolist()
    save(folder / (name + ".json"), model)
    export(name, model, folder / (name + ".inc"))
    save(
        folder / "update.json",
        {"before": initial, "history": report, "seconds": monotonic() - start},
    )


if __name__ == "__main__":
    improve(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))

"""Distinguish opponent styles using public inputs only. Evaluate candidate ranks."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import subprocess
from time import monotonic

import numpy as np
from check import DEST, ROOT, check, digest, save
from scipy.optimize import minimize
from scipy.special import expit, logsumexp


def data(start):
    folder = ROOT / "belief"
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    out = DEST / "profile-data"
    out.mkdir()
    parts = []
    for k in range(151000000, 151064000, 500):
        f = folder / f"{k}.raw"
        assert digest(f) == hashes[f.name]
        p = out / f.name
        subprocess.run(
            [DEST / "profile", str(k), f, p], timeout=check(DEST, start), check=True
        )
        a = np.fromfile(p, "f").reshape(-1, 148)
        assert np.isfinite(a).all() and np.array_equal(
            a[:, 145], np.tile(np.arange(3), len(a) // 3)
        )
        assert np.isin(a[:, 146], range(6)).all()
        parts.append(a)
    full = np.concatenate(parts)
    return full[full[:, 147] >= 0].astype("d")


def fit(a):
    x = a[:, :144]
    y = (a[:, 146] == 0).astype(float)
    center = x.mean(0)
    std = x.std(0).clip(0.02)
    z = np.column_stack([(x - center) / std, np.ones(len(x))])
    weight = np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))

    def value(w):
        u = z @ w
        return (
            weight @ (np.logaddexp(0, u) - y * u) + 5 * (w[:-1] @ w[:-1]),
            z.T @ (weight * (expit(u) - y)) + 10 * np.r_[w[:-1], 0],
        )

    result = minimize(
        value,
        np.zeros(z.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 800, "ftol": 1.0e-11},
    )
    assert result.success, result.message
    w = result.x[:-1] / std
    b = result.x[-1] - center @ w
    assert np.allclose(x @ w + b, z @ result.x)
    return w, b


def report(a, w, b):
    held = np.concatenate(
        [np.loadtxt(DEST / f"{k}.txt") for k in range(151060000, 151064000, 500)]
    )
    held = held[held[:, 3] >= 0]
    assert np.array_equal(a[:, 144] + 151000000, held[:, 0])
    assert np.array_equal(a[:, 145], held[:, 1]) and np.array_equal(
        a[:, 146] != 0, held[:, 2]
    )
    assert np.array_equal(a[:, 147], held[:, 3])
    p = expit(a[:, :144] @ w + b)
    q = held[:, 5:].reshape(-1, 17, 2)
    levels = {
        "none": np.zeros_like(p),
        "always": np.full_like(p, np.log(9)),
        "strict": (p > 0.8) * np.log(9),
        "smooth": np.maximum(0, 2 * p - 1) * np.log(3),
    }
    out = {}
    for tag, mask in [
        ("base", a[:, 146] == 0),
        ("others", a[:, 146] != 0),
        ("all", np.ones(len(a), bool)),
    ]:
        target = {"n": int(mask.sum()), "mean_style": float(p[mask].mean())}
        for name, bonus in levels.items():
            t = (q[:, :, 0] + bonus[:, None] * q[:, :, 1])[mask]
            loss = logsumexp(t, axis=1) - t[:, 0]
            top = t == t.max(1)[:, None]
            if name == "none":
                ref = loss
            change = loss - ref
            _, idx = np.unique(a[mask, 144], return_inverse=True)
            cluster = np.bincount(idx, weights=change - change.mean())
            se = (
                np.linalg.norm(cluster)
                / len(change)
                * np.sqrt(len(cluster) / (len(cluster) - 1))
            )
            target[name] = {
                "loss": float(loss.mean()),
                "top": float((top[:, 0] / top.sum(1)).mean()),
                "used": float((bonus[mask] > 0).mean()),
                "delta": float(change.mean()),
                "se": float(se),
            }
            print(
                tag,
                name,
                round(target[name]["used"], 4),
                round(target[name]["delta"], 6),
                round(target[name]["top"], 6),
            )
        out[tag] = target
    out["advance"] = [
        k
        for k in ["strict", "smooth"]
        if out["base"][k]["delta"] < 0 and out["others"][k]["delta"] <= 0.04
    ]
    print(out["advance"])
    return out


if __name__ == "__main__":
    start = monotonic()
    train = data(start)
    ix = np.searchsorted(train[:, 144], 60000)
    w, b = fit(train[:ix])
    result = report(train[ix:], w, b)
    result.update(
        {
            "train": int(ix),
            "coefficients": w.tolist(),
            "offset": b,
            "seconds": monotonic() - start,
            "exe": digest(DEST / "profile"),
            "manifest": digest(ROOT / "belief/samples.json"),
        }
    )
    check(DEST, start)
    save(DEST / "style.json", result)

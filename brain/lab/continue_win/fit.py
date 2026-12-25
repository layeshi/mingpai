"""Estimate pass-minus-accept outcomes and cross-fit conservative choices."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
from time import monotonic

import numpy as np
from samples import ROOT, check, digest, load, save, trials

PENALTIES = np.array([30, 100, 300, 1000, 3000, 10000, 30000.0])
SPECS = np.array(
    [
        [1.05, 0, 0, 0, 0, 0, 0, 0, 0.30],
        [1.05, 1.5, 4, -6, -0.6, 0, 0, 0, 0.30],
        [1.05, 3, 8, -10, -1, 0, 0, 0, 0.30],
    ]
)


def inputs(a):
    x = a[:, :288].astype("d")
    raw = trials(a).astype("d").mean(1)
    return x, raw[:, 1] - raw[:, 0], a[:, 293] == 0


def ridge(x, y):
    mu = x.mean(0)
    sd = x.std(0).clip(0.01)
    x = (x - mu) / sd
    center = y.mean(0)
    eigen, v = np.linalg.eigh(x.T @ x)
    cross = v.T @ (x.T @ (y - center))
    coeff = (
        v[None] @ (cross[None] / (eigen[None, :, None] + PENALTIES[:, None, None]))
    ) / sd[None, :, None]
    intercept = center - mu @ coeff
    return coeff, intercept


def evaluate(pred, actual, passed):
    result = []
    for spec in SPECS:
        choice = (pred @ spec) > 0
        d = actual * (choice.astype(int) - passed.astype(int))[:, None]
        result.append(
            {
                "pass": int(choice.sum()),
                "switch": int((choice != passed).sum()),
                "means": d.mean(0).tolist(),
                "se": (d.std(0, ddof=1) / np.sqrt(len(d))).tolist(),
            }
        )
    return {
        "n": len(passed),
        "old_pass": int(passed.sum()),
        "options": result,
        "mse": np.square(pred - actual).mean(0).tolist(),
        "always_accept": (-actual * passed[:, None]).mean(0).tolist(),
        "always_pass": (actual * (~passed)[:, None]).mean(0).tolist(),
    }


def train_model(a, h):
    x, y, old = inputs(a)
    xh, yh, oh = inputs(h)
    k = (a[:, 288].astype(int) - 20000) * 5 // 90112
    assert k.min() == 0 and k.max() == 4
    oof = np.full((len(PENALTIES), len(a), 9), np.nan)
    mean = np.zeros_like(y)
    for j in range(5):
        mask = k != j
        w, b = ridge(x[mask], y[mask])
        oof[:, ~mask] = x[~mask] @ w + b[:, None, :]
        mean[~mask] = y[mask].mean(0)
    assert np.isfinite(oof).all()
    loss = np.square(oof - y[None]).mean(1)
    ids = loss.argmin(0)
    idx = np.arange(9)
    pred = oof[ids, :, idx].T
    centered = pred - mean
    shrink = ((centered * (y - mean)).sum(0) / (centered**2).sum(0).clip(1.0e-10)).clip(
        0, 1
    )
    pred = mean + centered * shrink
    w, b = ridge(x, y)
    coef = w[ids, :, idx].T * shrink
    offset = y.mean(0) + (b[ids, idx] - y.mean(0)) * shrink
    ph = xh @ coef + offset
    assert np.isfinite(ph).all()
    params = np.vstack([coef, offset]).T
    report = {
        "penalty": PENALTIES[ids].tolist(),
        "shrinkage": shrink.tolist(),
        "baseline_mse": np.square(yh - y.mean(0)).mean(0).tolist(),
        "oof": evaluate(pred, y, old),
        "held": evaluate(ph, yh, oh),
    }
    return params, report, pred, ph


def fit(folder):
    start = monotonic()
    check(folder, start)
    a = load(folder)
    a = a[np.isin(a[:, 293], [0, 6])]
    train = a[a[:, 288] < 110112]
    held = a[a[:, 288] >= 110112]
    assert train[:, 288].min() >= 20000 and held[:, 288].max() < 118304
    pred = np.zeros((len(train), 9))
    ph = np.zeros((len(held), 9))
    report = {
        "columns": [
            "plain",
            "win",
            "high",
            "deal",
            "cost",
            "self",
            "high_self",
            "paid_self",
            "net",
        ],
        "specs": SPECS.tolist(),
    }
    params = []
    for k in (1, 6):
        check(folder, start)
        t = train[:, 291] == k
        h = held[:, 291] == k
        w, r, p, q = train_model(train[t], held[h])
        pred[t] = p
        ph[h] = q
        params.append(w.tolist())
        report[str(k)] = r
    report["oof"] = evaluate(pred, *inputs(train)[1:])
    report["held"] = evaluate(ph, *inputs(held)[1:])
    report["advance"] = []
    for i, (x, y) in enumerate(
        zip(report["oof"]["options"], report["held"]["options"], strict=True)
    ):
        print(i, x["means"][-1], y["means"][-1], y["se"][-1], flush=True)
        if x["means"][-1] > 0 and y["means"][-1] > 0:
            report["advance"].append(i)
    check(folder, start)
    report["seconds"] = monotonic() - start
    save(
        folder / "model.json",
        {"parameters": params, "source": digest(folder / "samples.json")},
    )
    save(folder / "fit.json", report)
    print("advance", report["advance"])


if __name__ == "__main__":
    fit(ROOT / "continue-win")

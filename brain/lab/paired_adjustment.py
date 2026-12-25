"""Fit payoff changes with training-only draw controls, shrinkage and held-out checks."""

import numpy as np

ALPHA = np.array([30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0])


def regress(x, y, c, weights=None):
    if weights is not None:
        assert weights.shape == (len(x),) and (weights > 0).all()
        row = weights[:, None]
        control = np.linalg.solve(c.T @ (row * c) + np.eye(16) * 0.5, -c.T @ (row * y))
        z = y + c @ control
        mean = np.average(x, axis=0, weights=weights)
        sd = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights)).clip(0.01)
        inputs = (x - mean) / sd
        center = np.average(z, axis=0, weights=weights)
        eig, rot = np.linalg.eigh(inputs.T @ (inputs * row))
        cross = rot.T @ (inputs.T @ ((z - center) * row))
        w = (
            rot[None] @ (cross[None] / (eig[None, :, None] + ALPHA[:, None, None]))
        ) / sd[None, :, None]
        return w, center - mean @ w, control
    control = np.linalg.solve(c.T @ c + np.eye(16) * 0.5, -c.T @ y)
    z = y + c @ control
    mean = x.mean(0)
    sd = x.std(0).clip(0.01)
    inputs = (x - mean) / sd
    eig, rot = np.linalg.eigh(inputs.T @ inputs)
    w = (
        rot[None]
        @ (
            (rot.T @ (inputs.T @ (z - z.mean(0))))[None]
            / (eig[None, :, None] + ALPHA[:, None, None])
        )
    ) / sd[None, :, None]
    bias = z.mean(0) - mean @ w
    return w, bias, control


def crossfit(x, y, c, fold, x_held, actual, weights=None, held_weights=None):
    assert fold.min() == 0 and fold.max() == 4
    p = np.full((len(ALPHA), len(y), y.shape[1]), np.nan)
    mu = np.zeros_like(y)
    for k in range(5):
        train = fold != k
        wt = None if weights is None else weights[train]
        w, b, _ = regress(x[train], y[train], c[train], wt)
        p[:, ~train] = x[~train] @ w + b[:, None, :]
        mu[~train] = np.average(y[train], axis=0, weights=wt)
    assert np.isfinite(p).all()
    ids = np.average(np.square(p - y[None]), axis=1, weights=weights).argmin(0)
    cols = np.arange(y.shape[1])
    shift = p[ids, :, cols].T - mu
    row = 1 if weights is None else weights[:, None]
    scale = (
        (row * shift * (y - mu)).sum(0) / (row * shift**2).sum(0).clip(1e-10)
    ).clip(0, 1)
    oof = mu + scale * shift
    w, b, u = regress(x, y, c, weights)
    coeff = w[ids, :, cols].T * scale
    base = np.average(y, axis=0, weights=weights)
    offset = base + (b[ids, cols] - base) * scale
    pred = x_held @ coeff + offset
    return (
        oof,
        pred,
        {
            "weights": np.vstack([coeff, offset]).T.tolist(),
            "controls": u.tolist(),
            "alpha": ALPHA[ids].tolist(),
            "scale": scale.tolist(),
            "held_mse": np.average(
                np.square(actual - pred), axis=0, weights=held_weights
            ).tolist(),
            "held_mse_zero": np.average(
                np.square(actual), axis=0, weights=held_weights
            ).tolist(),
        },
    )

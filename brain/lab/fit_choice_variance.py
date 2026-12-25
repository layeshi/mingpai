"""Cross-fit uncertainty weights for matched Changsha choice differences."""

import json
import os
import time
from pathlib import Path

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
from train_balance import check, digest, np, save
from train_temporal import read

OBJECTIVE = np.asarray([1, 0.85, 1.65, -3, -0.25, 0, 1.2, 0])
MODES = [(False, 0, 0.075), (False, 0.5, 0.075), (True, 1, 0.035)]


def load_data(folder):
    rows = []
    ids = []
    files = []
    for index, (file, held) in enumerate(read(folder)):
        if file.name != f"{135000000 + index * 1000}.raw" or held != (index >= 112):
            raise ValueError("wrong wall split")
        z = np.fromfile(file, "f").reshape(-1, 280)
        if not np.isfinite(z).all() or not np.isin(z[:, 224], [0, 1]).all():
            raise ValueError(file)
        rows.append(z)
        ids.append(np.full(len(z), -1 if held else index % 4))
        files.append(file.name)
    if len(files) != 128:
        raise ValueError("incomplete")
    return np.vstack(rows).astype("d"), np.concatenate(ids)


def corrected(z, beta=None):
    target = z[:, 256:264]
    c = z[:, 264:].reshape(-1, 2, 8)
    if beta is None:
        beta = np.zeros((2, 8))
        for i in range(8):
            q = c[:, :, i]
            beta[:, i] = -np.linalg.solve(q.T @ q + np.eye(2), q.T @ target[:, i])
    return target + (c * beta).sum(1), beta


def solve(x, y, weights, intercept, penalty):
    if intercept:
        mu = np.average(x, axis=0, weights=weights)
        offset = np.average(y, axis=0, weights=weights)
    else:
        mu = np.zeros(x.shape[1])
        offset = np.zeros(y.shape[1])
    z = x - mu
    # Column 224 is reserved for the bias after export.
    z[:, 224] = 0
    sd = np.sqrt(np.average(z * z, axis=0, weights=weights)).clip(0.03, None)
    z /= sd
    weighted = z.T * weights
    coeff = np.linalg.solve(
        weighted @ z + np.eye(z.shape[1]) * (penalty * weights.sum()),
        weighted @ (y - offset),
    )
    coeff /= sd[:, None]
    coeff[224] = 0
    coeff[224] = offset - mu @ coeff
    return coeff


def uncertainty(train, folds):
    # Fit residual scale on the other three batches of walls, never on the
    # outcomes of the wall whose importance we are predicting.
    x = train[:, :256].copy()
    x[:, 224] = 1
    z = np.column_stack(
        [np.abs(x[:, :96]), np.abs(x[:, 96:128]), np.abs(x[:, 160:192])]
    )
    scale = np.empty(len(x))
    for f in range(4):
        out = folds == f
        rest = ~out
        y, _ = corrected(train[rest])
        pred = solve(x[rest], y, np.ones(rest.sum()), True, 0.075)
        noise = ((y - x[rest] @ pred) @ OBJECTIVE) ** 2
        mu = z[rest].mean(0)
        sd = z[rest].std(0).clip(0.025, None)
        a = (z[rest] - mu) / sd
        w = np.linalg.solve(
            a.T @ a + np.eye(len(mu)) * (0.11 * len(a)), a.T @ (noise - noise.mean())
        )
        scale[out] = 1 + ((z[out] - mu) / sd) @ w / max(noise.mean(), 1e-10)
    return scale.clip(0.25, 4)


def summarize(coeff, x, raw, adjusted, reference):
    u = x @ coeff
    selected = u @ OBJECTIVE > 0
    delta = selected.astype(float) - reference.astype(float)

    def effect(a):
        g = delta[:, None] * a
        return g.mean(0).tolist()

    return {
        "changes": int(np.count_nonzero(delta)),
        "selected": int(selected.sum()),
        "delta_vs_632": effect(raw),
        "adjusted_delta_vs_632": effect(adjusted),
        "difference_mse": ((u - raw) ** 2).mean(0).tolist(),
    }


def fit(root):
    start = time.monotonic()
    base = root / "target-choice"
    out = root / "choice-variance"
    out.mkdir()
    a, folds = load_data(base)
    parent = json.loads((base / "csTargetChoice.json").read_text())
    _, beta = corrected(a[folds >= 0])
    if not np.allclose(beta, parent["controls"]):
        raise ValueError("different controls")
    groups = []
    models = []
    for call in [0, 1]:
        check(out, start)
        idx = (a[:, 224] == call) & (folds >= 0)
        train = a[idx]
        held = a[(a[:, 224] == call) & (folds < 0)]
        scale = uncertainty(train, folds[idx])
        x = train[:, :256].copy()
        x[:, 224] = 1
        y, _ = corrected(train, beta)
        u = held[:, :256].copy()
        u[:, 224] = 1
        adj, _ = corrected(held, beta)
        old = np.array(parent["models"][1 + 3 * call]["weights"]).T
        reference = (u @ old) @ OBJECTIVE > 0
        stats = {
            "response": bool(call),
            "train": len(train),
            "held": len(held),
            "folds": np.bincount(folds[idx]).tolist(),
            "noise_quantiles": np.percentile(scale, [5, 50, 95]).tolist(),
            "reference": summarize(old, u, held[:, 256:264], adj, reference),
        }
        groups.append(stats)
        for intercept, power, reg in MODES:
            weights = scale ** (-power)
            coeff = solve(x, y, weights, intercept, reg)
            if not np.isfinite(coeff).all():
                raise ValueError("invalid fit")
            metrics = summarize(coeff, u, held[:, 256:264], adj, reference)
            print(
                call,
                intercept,
                power,
                metrics["changes"],
                np.round(metrics["delta_vs_632"][:5], 5),
                flush=True,
            )
            models.append(
                {
                    "intercept": intercept,
                    "power": power,
                    "ridge": reg,
                    "weights": coeff.T.tolist(),
                    "metrics": metrics,
                }
            )
    save(
        out / "csChoiceVariance.json",
        {
            "groups": groups,
            "samples": digest(base / "samples.json"),
            "controls": beta.tolist(),
            "models": models,
            "seconds": time.monotonic() - start,
        },
    )
    with (out / "csChoiceVariance.inc").open("w") as f:
        print("constexpr float csChoiceVariance[6][8][256] = {", file=f)
        for m in models:
            print("{", file=f)
            for row in m["weights"]:
                print("{" + ",".join(f"{v:.8e}f" for v in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path("build/b15"))

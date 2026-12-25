"""Calibrate the size of predicted action differences using disjoint wall folds."""

import os
from pathlib import Path
from time import monotonic

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import numpy as np
from train_balance import check, digest, save
from train_temporal import read


def features(a):
    # Profile means occupy 112:224. The context starts with eight pace estimates.
    factors = [
        np.ones(len(a)),
        a[:, 233] - 0.5,
        a[:, 234],
        (a[:, 236] == 0).astype(float),
        np.clip(10 * a[:, 152], 0, 1),
        np.clip(5 * (a[:, 145] + a[:, 147]), 0, 1),
    ]
    return np.hstack([a[:, :112] * v[:, None] for v in factors])


def load(folder):
    folds = [[] for _ in range(5)]
    for i, (path, held) in enumerate(read(folder)):
        assert path.name == f"{147000000 + 1000 * i}.raw" and held == (i >= 144)
        rows = np.fromfile(path, "f").reshape(-1, 280)
        assert np.isfinite(rows).all()
        folds[min(4, i // 36)].append(rows)
    assert list(map(len, folds)) == [36, 36, 36, 36, 16]
    return [np.vstack(group).astype("d") for group in folds]


def moments(rows):
    x = features(rows)
    yz = rows[:, 256:]
    return len(x), x.T @ x, x.T @ yz, yz.T @ yz


def fit(parts, width, penalty):
    n, gram, cross, yy = map(sum, zip(*parts, strict=True))
    beta = np.empty((2, 8))
    for i in range(8):
        k = [8 + i, 16 + i]
        beta[:, i] = -np.linalg.solve(yy[np.ix_(k, k)] + np.eye(2), yy[k, i])
    rhs = cross[:, :8] + cross[:, 8:16] * beta[0] + cross[:, 16:] * beta[1]
    diag = np.maximum(np.diag(gram)[:width], 0.02**2 * n)
    gram = gram[:width, :width] + np.diag(diag * penalty)
    return np.linalg.solve(gram, rhs[:width])


def run(folder):
    start = monotonic()
    out = folder.parent / "shrink"
    out.mkdir(exist_ok=True)
    *folds, held = load(folder)
    moments_by_fold = [moments(a) for a in folds]
    models = []
    raw = np.vstack([a[:, 256:264] for a in folds])
    held_x = features(held)
    held_y = held[:, 256:264]
    choices = []
    for width in (112, 672):
        for penalty in (0.01, 0.1, 1.0, 10.0):
            check(out, start)
            oof = []
            for i, a in enumerate(folds):
                w = fit(
                    [m for j, m in enumerate(moments_by_fold) if j != i], width, penalty
                )
                oof.append(features(a)[:, :width] @ w)
            pred = np.vstack(oof)
            scale = ((pred * raw).sum(0) / np.maximum(1e-9, (pred**2).sum(0))).clip(
                0, 1.5
            )
            err = ((pred * scale - raw) ** 2).mean(0)
            weights = np.zeros((672, 8))
            weights[:width] = fit(moments_by_fold, width, penalty) * scale
            print(width, penalty, np.round(scale, 4), flush=True)
            choices.append((width, penalty, scale, err, weights))
    for size in (112, 672, 0):
        pick = [
            min(
                (i for i, e in enumerate(choices) if not size or e[0] == size),
                key=lambda i, k=k: choices[i][3][k],
            )
            for k in range(8)
        ]
        weights = np.column_stack([choices[i][4][:, k] for k, i in enumerate(pick)])
        pred = held_x @ weights
        metrics = []
        for obj in [
            [1, 0, 0, 0, 0, 0, 0, 0],
            [1, 0.85, 1.65, -3, -0.25, 0, 1.2, 0],
            [1, 1.6, 3.5, -4.4, -0.4, 0.2, 2, 0],
        ]:
            selected = pred @ obj > 0
            metrics.append(
                {
                    "objective": obj,
                    "changes": int(selected.sum()),
                    "raw": (held_y * selected[:, None]).mean(0).tolist(),
                }
            )
        print("held", size, metrics[0]["raw"], flush=True)
        models.append(
            {
                "size": size,
                "pick": pick,
                "weights": weights.T.tolist(),
                "mse": ((pred - held_y) ** 2).mean(0).tolist(),
                "metrics": metrics,
            }
        )
    data = {
        "models": models,
        "fold_rows": [len(a) for a in folds],
        "held": len(held),
        "source": digest(folder / "samples.json"),
        "zero_mse": (held_y**2).mean(0).tolist(),
        "options": [
            [width, p, scale.tolist(), err.tolist()]
            for width, p, scale, err, _ in choices
        ],
        "seconds": monotonic() - start,
    }
    save(out / "csShrink.json", data)
    with (out / "csShrink.inc").open("w") as f:
        print("constexpr float csShrink[3][8][672] = {", file=f)
        for model in models:
            print("{", file=f)
            for row in model["weights"]:
                print("{" + ",".join(f"{x:.8e}f" for x in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    run(Path("build/b15/contrast"))

"""Out-of-fold shrinkage of paired route returns using wall-level splits."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import json
from pathlib import Path
from time import monotonic

import numpy as np
from compare import check, digest, read, save

LEVELS = [0.002, 0.02, 0.2, 2.0, 20.0]
BIAS = 248


def samples(folder):
    paths = json.loads((folder / "samples.json").read_text())["hashes"]
    assert len(paths) == 512
    data = []
    for i in range(512):
        first = 153320000 + i * 125
        path = folder / f"{first}.raw"
        assert digest(path) == paths[path.name]
        data.append(read(path, first, 125))
    rows = np.concatenate(data).astype("d")
    rows[:, BIAS] = 1
    return rows


def regress(x, y, c):
    control = np.linalg.solve(c.T @ c + 0.5 * np.eye(c.shape[1]), -c.T @ y)
    z = y + c @ control
    mean = x.mean(0)
    mean[BIAS] = 0
    sd = x.std(0).clip(0.01)
    sd[BIAS] = 1
    u = (x - mean) / sd
    gram = u.T @ u
    response = u.T @ z
    penalty = np.eye(x.shape[1])
    penalty[BIAS, BIAS] = 0
    results = []
    for level in LEVELS:
        coef = np.linalg.solve(gram + level * len(x) * penalty, response) / sd[:, None]
        coef[BIAS] -= mean @ coef
        results.append(coef)
    return results, control


def model(a, kind):
    end = a[:, 264:].reshape(-1, 3, 32)
    diff = end[:, kind] - end[:, 0]
    x = a[:, :256]
    y = diff[:, :8]
    c = diff[:, 8:24]
    held = a[:, 256] >= 60000
    fold = a[:, 256] // 12000
    pred = np.zeros((len(LEVELS), len(x), 8))
    for k in range(5):
        use = (fold != k) & ~held
        test = fold == k
        fits, _ = regress(x[use], y[use], c[use])
        pred[:, test] = x[test] @ np.asarray(fits)
    err = np.square(pred[:, ~held] - y[~held]).mean(1)
    pick = err.argmin(0)
    oof = np.column_stack([pred[k, ~held, j] for j, k in enumerate(pick)])
    scale = ((oof * y[~held]).sum(0) / (oof**2).sum(0).clip(1e-10)).clip(0, 1)
    fits, controls = regress(x[~held], y[~held], c[~held])
    weights = np.column_stack([fits[k][:, j] for j, k in enumerate(pick)]) * scale
    p = x[held] @ weights
    selected = p[:, 0] > 0.1
    return {
        "weights": weights.T.tolist(),
        "control": controls.tolist(),
        "oof_loss": err.tolist(),
        "index": pick.tolist(),
        "scale": scale.tolist(),
        "held": {
            "zero_mse": np.square(y[held]).mean(0).tolist(),
            "mse": np.square(p - y[held]).mean(0).tolist(),
            "switches": int(selected.sum()),
            "raw_delta": y[held][selected].sum(0).tolist(),
            "full_change": float(diff[held][selected, 24].sum()),
        },
    }


def run(folder):
    start = monotonic()
    check(folder, start)
    a = samples(folder)
    models = []
    lines = ["constexpr float csRetain[2][8][256] = {"]
    for k in [1, 2]:
        check(folder, start)
        info = model(a, k)
        models.append(info)
        print(k, info["scale"], info["held"], flush=True)
        lines.append("{")
        for row in info["weights"]:
            lines.append("{" + ",".join(f"{z:.8e}f" for z in row) + "},")
        lines.append("},")
    lines.append("};")
    (folder / "csRetain.inc").write_text("\n".join(lines) + "\n")
    save(
        folder / "csRetain.json",
        {
            "models": models,
            "levels": LEVELS,
            "rows": len(a),
            "train": int((a[:, 256] < 60000).sum()),
            "seconds": monotonic() - start,
        },
    )


if __name__ == "__main__":
    run(Path("build/b15/retreat-compare"))

"""Compare payout estimates on the held-out 632 continuation rows."""

import json
from pathlib import Path

from train_horizon import digest, np, read, save
from train_regional import ROOT


def infer(x, model):
    w, b, u, c, v, d = [np.asarray(a, "f") for a in model["weights"]]
    h = np.maximum(x[:, : w.shape[0]] @ w + b, 0)
    g = np.maximum(h @ u + c, 0)
    z = g @ v + d
    z[:, :6] = 1 / (1 + np.exp(-z[:, :6].clip(-30, 30)))
    return z


def convert(y):
    return np.column_stack(
        [
            y[:, :4].sum(1),
            y[:, 1] + y[:, 3],
            y[:, 2] + y[:, 3],
            y[:, 3],
            y[:, 4],
            y[:, 5],
            6 * y[:, 7],
        ]
    )


def analyze(folder):
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    held = []
    for name in sorted(files)[-8:]:
        path = folder / name
        if digest(path) != files[name]:
            raise ValueError(path)
        held.append(read(path))
    a = np.vstack(held)
    truth = convert(a[:, 256:264]).astype("d")
    result = {
        "rows": len(a),
        "metrics": [
            "win",
            "high",
            "self",
            "high_self",
            "loss",
            "other_self",
            "net_before_show_and_birds",
        ],
        "observed": truth.mean(0).tolist(),
        "models": {},
    }
    root = ROOT / "evidence/b15"
    for name, path in [
        ("B13After", root / "teacher/b13/csB13After.json"),
        ("B14After", root / "teacher/b14/csB14After.json"),
        ("csHorizon", folder / "csHorizon.json"),
    ]:
        z = infer(a, json.loads(path.read_text()))
        if name == "csHorizon":
            pred = convert(z)
        else:
            pred = np.column_stack([z[:, :6], 6 * z[:, 7]])
        residual = pred - truth
        mse = (residual**2).mean(0)
        if not np.isfinite(mse).all():
            raise ValueError(name)
        result["models"][name] = {
            "predicted": pred.mean(0, dtype="d").tolist(),
            "mse": mse.tolist(),
            "sha256": digest(path),
        }
        print(name, mse.round(7))
    save(folder / "held-check.json", result)


if __name__ == "__main__":
    analyze(Path("build/b15/horizon"))

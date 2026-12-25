"""Train paired Changsha ranking with and without post-decision chance controls."""

import json
from pathlib import Path
import time

import numpy as np
from train_balance import save, check
from train_regional import ROOT
from train_temporal import read


def load(folder):
    groups = [[], []]
    for path, held in read(folder):
        z = np.fromfile(path, "f").reshape(-1, 280)
        if not np.isfinite(z).all():
            raise ValueError(path)
        groups[int(held)].append(z)
    return (np.vstack(g).astype("d") for g in groups)


def adjust(a, weights):
    return a[:, 256:264] + a[:, 264:272] * weights[0] + a[:, 272:] * weights[1]


def fit(folder):
    start = time.monotonic()
    train, dev = load(folder)
    check(folder, start)
    # Fit control coefficients on training walls only. Use held-out walls
    # to report variance and uncorrected/adjusted outcome agreement.
    beta = np.empty((2, 8))
    for i in range(8):
        c = train[:, [264 + i, 272 + i]]
        y = train[:, 256 + i]
        beta[:, i] = -np.linalg.solve(c.T @ c + np.eye(2), c.T @ y)
    if np.max(abs(beta)) > 3:
        raise ValueError("unstable variance correction")
    report = dict(controls=beta.tolist(), train=len(train), dev=len(dev))
    for sub, rows in [("training", train), ("held", dev)]:
        raw = rows[:, 256:264]
        corrected = adjust(rows, beta)
        report[sub] = dict(
            raw_mean=raw.mean(0).tolist(),
            raw_variance=raw.var(0).tolist(),
            adjusted_mean=corrected.mean(0).tolist(),
            adjusted_variance=corrected.var(0).tolist(),
            difference_se=((corrected - raw).std(0) / np.sqrt(len(raw))).tolist(),
        )
    print("weights", beta, flush=True)
    print("held", report["held"], flush=True)
    prior = np.asarray(
        json.loads((ROOT / "evidence/b15/experts/experts.json").read_text())["models"][
            0
        ]["weights"]
    ).T
    scale = np.full(256, 0.11)
    scale[:4] = 0.4
    scale[4:11] = [1.95, 4, 0.45, 0.18, 0.5, 0.26, 0.32]
    scale[11:43] = np.tile([0.35, 0.65, 1.0, 0.9, 0.36, 0.4, 0.9, 0.32], 4)
    scale[66:70] = 0.45
    scale[73:83] = np.tile([0.42, 0.94, 0.38, 1.42, 0.20], 2)
    scale[83:85] = [1.2, 3]
    scale[95:97] = [1.15, 3]
    scale[132:160] = np.tile([0.8, 1.8, 0.08, 0.08, 0.3, 0.5, 0.25], 4)
    scale[160:166] = 0.43
    scale[196:] = np.tile([0.29, 0.3, 0.9, 1.7, 0.22, 1.3, 0.35, 0.18, 0.05, 0.05], 6)
    x = train[:, :256]
    gram = x.T @ x
    models = []
    for correction in [False, True]:
        y = adjust(train, beta) if correction else train[:, 256:264]
        target = x.T @ (y - x @ prior)
        for lam in [5, 45, 450]:
            p = prior + np.linalg.solve(gram + np.diag(lam / scale**2), target)
            z = dev[:, :256] @ p
            switched = z @ np.array([1, 0.55, 1.8, -2.2, -0.15, 0, 0, 0]) < 0

            def assess(label):
                return dict(
                    mse=((z - label) ** 2).mean(0).tolist(),
                    gains=(-label * switched[:, None]).mean(0).tolist(),
                )

            models.append(
                dict(
                    weights=p.T.tolist(),
                    penalty=lam,
                    corrected=correction,
                    switched=float(switched.mean()),
                    raw=assess(dev[:, 256:264]),
                    adjusted=assess(adjust(dev, beta)),
                )
            )
            print(
                correction,
                lam,
                models[-1]["switched"],
                models[-1]["adjusted"]["gains"][:5],
                flush=True,
            )
    report["models"] = models
    report["seconds"] = time.monotonic() - start
    save(folder / "control.json", report)
    with (folder / "csControl.inc").open("w") as f:
        print("constexpr float csControl[6][8][256] = {", file=f)
        for item in models:
            print("{", file=f)
            for row in item["weights"]:
                print("{" + ",".join(f"{e:.8e}f" for e in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path("build/b15/control"))

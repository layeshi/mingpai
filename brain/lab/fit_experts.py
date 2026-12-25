"""Calibrate the value of choosing a different Changsha specialist using paired outcomes."""

import json
import sys
import time
from pathlib import Path
import numpy as np
from train_regional import digest, save


def fit(folder):
    start = time.monotonic()
    gram = np.zeros((264, 264))
    meta = json.loads((folder / "samples.json").read_text())
    hold = []
    n = 0
    for i, (name, h) in enumerate(sorted(meta["hashes"].items())):
        if (folder / "stop").exists() or (folder.parent / "stop").exists():
            raise RuntimeError("stopped")
        p = folder / name
        if digest(p) != h:
            raise ValueError(name)
        a = np.fromfile(p, "f").reshape(-1, 264).astype("d")
        if not np.isfinite(a).all() or (a[:, 161] < -1.0e-6).any():
            raise ValueError(p)
        if i >= len(meta["hashes"]) - 16:
            hold.append(a)
        else:
            gram += a.T @ a
            n += len(a)
    held = np.vstack(hold)
    x, y = held[:, :256], held[:, 256:]
    # Keep the teacher score in the prior. Fit changes, with stronger
    # shrinkage on interactions and sparse features.
    prior = np.zeros((256, 8))
    prior[161, 0] = 1
    for j in range(1, 8):
        prior[19 + j, j] = 1
    scale = np.full(256, 0.13)
    scale[:4] = 0.4
    scale[4:11] = [2, 4, 0.4, 0.25, 0.55, 0.3, 0.4]
    scale[11:43] = np.tile([0.45, 0.55, 1, 0.8, 0.5, 0.45, 1, 0.4], 4)
    scale[66:70] = 0.35
    scale[73:83] = np.tile([0.42, 1.15, 0.45, 1.5, 0.2], 2)
    scale[83:85] = [1.25, 3.5]
    scale[95:97] = [1.25, 3.5]
    scale[132:160] = np.tile([0.85, 1.8, 0.10, 0.10, 0.35, 0.6, 0.25], 4)
    scale[160:166] = 0.45
    scale[196:] = np.tile([0.3, 0.3, 0.7, 1.5, 0.4, 1.3, 0.5, 0.12, 0.06, 0.06], 6)
    models = []
    for lam in (8, 80, 800):
        A = gram[:256, :256]
        coef = prior + np.linalg.solve(
            A + np.diag(lam / scale**2), gram[:256, 256:] - A @ prior
        )
        pred = x @ coef
        dev = []
        for sw in [
            [1, 0.5, 1.0, -1.8, -0.1, 0, 0, 0],
            [1, 1.0, 3.0, -3.0, -0.2, 0, 0, 0],
            [1, 0.75, 2.0, -1.4, -0.1, 0, 0, 0],
        ]:
            switches = pred @ sw < 0
            diff = (-y * switches[:, None]).mean(0)
            dev.append(
                dict(weights=sw, rate=float(switches.mean()), change=diff.tolist())
            )
        models.append(
            dict(
                weights=coef.T.tolist(),
                ridge=lam,
                dev=dev,
                mse=((pred - y) ** 2).mean(0).tolist(),
            )
        )
        print(
            n,
            len(held),
            lam,
            np.array([r["change"] for r in dev])[:, :5].round(5),
            flush=True,
        )
    save(
        folder / "experts.json",
        dict(train=n, hold=len(held), models=models, seconds=time.monotonic() - start),
    )
    with (folder / "csExperts.inc").open("w") as f:
        print("constexpr float csExperts[3][8][256] = {", file=f)
        for model in models:
            print("{", file=f)
            for row in model["weights"]:
                print("{" + ",".join(f"{z:.8e}f" for z in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))

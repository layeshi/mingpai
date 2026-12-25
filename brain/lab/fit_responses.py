"""Combine three Changsha contrast datasets on the inputs they have in common."""

import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from train_balance import check, digest, save
from train_regional import ROOT

INDEX = [*range(35), 73, 74, 75, 76, 83, 84, 88, 89, 95, 96, *range(160, 171)]


def get(root, out, start):
    groups = [[], []]
    source = ROOT / "evidence/b15"
    teacher = np.array(
        json.loads((source / "experts/experts.json").read_text())["models"][0][
            "weights"
        ],
        "f",
    )
    for name, first, width in [
        ("experts", 118000000, 264),
        ("control", 124000000, 280),
        ("waits", 126000000, 152),
    ]:
        folder = root / name
        files = json.loads((folder / "samples.json").read_text())["hashes"]
        if name != "experts":
            file = "control.json" if name == "control" else "csWaits.json"
            controls = np.array(
                json.loads((folder / file).read_text())["controls"], "f"
            )
        for i, (file, h) in enumerate(sorted(files.items())):
            check(out, start)
            path = folder / file
            if file != f"{first + i * 500}.raw" or digest(path) != h:
                raise ValueError(path)
            a = np.fromfile(path, "f").reshape(-1, width)
            held = i >= len(files) - 16
            if name == "waits":
                x = a[:, :64]
                y = a[:, 128:]
            else:
                x = np.column_stack((a[:, :256] @ teacher.T, a[:, INDEX]))
                y = a[:, 256:]
            target = y[:, :8].copy()
            if not held and name != "experts":
                target += (y[:, 8:].reshape(-1, 2, 8) * controls).sum(axis=1)
            if (
                not np.isfinite(a).all()
                or x.shape[1] != 64
                or not np.isin(x[:, 49:51], [-1, 0, 1]).all()
            ):
                raise ValueError(path)
            groups[int(held)].append(np.column_stack((x, target)))
    return [np.vstack(g) for g in groups]


def train(data, dev, stage, start, out):
    x = np.ascontiguousarray(data[:, :64])
    scale = np.full(64, 0.12)
    scale[:8] = [0.24, 0.48, 0.8, 1.7, 0.25, 0.35, 1.3, 0.18]
    scale[12:16] = [1.0, 3.0, 0.25, 0.12]
    scale[43:51] = [0.3, 0.8, 0.24, 1.0, 1.0, 2.0, 0.045, 0.045]
    scale[53:59] = 0.17
    prior = np.array([1, 0.55, 1.8, -2.2, -0.15], "f")
    base = x[:, :5] @ prior
    x *= scale
    y = data[:, 64:]
    result = []
    for w in [
        [1, 0.8, 2.1, -3.0, -0.2, 0.3, 1.1, 0],
        [1, 1.2, 3.2, -4.8, -0.2, 0.2, 1.0, -0.1],
        [1, 1.8, 4.2, -6.0, -0.28, 0.1, 1.0, -0.15],
    ]:
        u = y @ np.array(w, "f")
        theta = np.zeros(64)
        for t, r in [(0.072, 0.003), (0.045, 0.0022)]:

            def loss(b, temp=t, reg=r, utility=u):
                check(out, start)
                p = 1 / (
                    1 + np.exp(np.clip(-(base + x @ b.astype("f")) / temp, -26, 26))
                )
                return -(p @ utility) / len(p) + 0.5 * reg * (b @ b), reg * b - x.T @ (
                    p * (1 - p) * utility
                ) / (len(p) * temp)

            opt = minimize(
                loss,
                theta,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 55, "ftol": 1e-9},
            )
            theta = opt.x
            coef = theta * scale
            if not np.isfinite(coef).all():
                raise ValueError(stage)
            before = dev[:, :5] @ prior
            after = before + dev[:, :64] @ coef
            delta = (before < 0).astype("f") - (after < 0).astype("f")
            gains = (delta[:, None] * dev[:, 64:]).mean(0, dtype="d")
            print(
                stage,
                len(result),
                len(data),
                len(dev),
                np.round(gains[:5], 5),
                flush=True,
            )
            result.append(
                {
                    "weights": coef.tolist(),
                    "objective": w,
                    "temperature": t,
                    "reg": r,
                    "gains": gains.tolist(),
                    "changed": int(np.count_nonzero(delta)),
                    "iterations": opt.nit,
                    "reason": opt.message,
                }
            )
    return result


if __name__ == "__main__":
    start = monotonic()
    root = Path("build/b15")
    out = root / "responses"
    out.mkdir()
    a, b = get(root, out, start)
    mask, held = [np.any(z[:, 49:51] != 0, axis=1) for z in (a, b)]
    groups = [train(a[mask == i], b[held == i], i, start, out) for i in range(2)]
    models = []
    for pair in zip(*groups, strict=True):
        models.append({"weights": [m.pop("weights") for m in pair], "info": pair})
    save(
        out / "csResponses.json",
        {
            "train": np.bincount(mask).tolist(),
            "hold": np.bincount(held).tolist(),
            "models": models,
            "columns": INDEX,
            "seconds": monotonic() - start,
        },
    )
    with (out / "csResponses.inc").open("w") as f:
        print("constexpr float csResponses[6][2][64] = {", file=f)
        for m in models:
            print("{", file=f)
            for row in m["weights"]:
                print("{" + ",".join(f"{a:.8e}f" for a in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)

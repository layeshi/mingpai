"""Predict when the nominated lower-risk move is worth its opportunity cost."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from train_balance import check, digest, generate, save


def collect(binary, root, start):
    p = root / "safety-probe.raw"
    if p.exists():
        raise FileExistsError(p)
    subprocess.run(
        [binary, "safety", "127900000", "128", p],
        check=True,
        timeout=check(root, start),
    )
    a = np.fromfile(p, "f").reshape(-1, 288)
    if len(a) < 20 or (a[:, 9] < 0).any() or not np.isfinite(a).all():
        raise ValueError("bad probe")
    print("probe", a.shape, flush=True)
    folder = root / "safety"
    generate(binary, ["safety"], 128000000, 192000, 1000, folder, start)
    save(
        folder / "probe.json",
        {"first": 127900000, "walls": 128, "pairs": len(a), "digest": digest(p)},
    )


def fit(folder, start):
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = [[], []]
    for j, (name, h) in enumerate(sorted(files.items())):
        check(folder, start)
        path = folder / name
        if name != f"{128000000 + 1000 * j}.raw" or digest(path) != h:
            raise ValueError(name)
        a = np.fromfile(path, "f").reshape(-1, 288)
        safer = (
            0.8 * a[:, 3]
            + 0.22 * a[:, 4]
            + 0.45 * a[:, 21]
            + 0.55 * a[:, 30]
            + 0.12 * a[:, 31]
        )
        if (a[:, 9] < 0).any() or (safer < 0.00399).any() or not np.isfinite(a).all():
            raise ValueError(name)
        parts[int(j >= len(files) - 16)].append(a)
    train, hold = [np.vstack(g) for g in parts]
    print("pairs", len(train), len(hold), flush=True)
    beta = np.zeros((3, 8))
    for i in range(8):
        c = train[:, [264 + i, 272 + i, 280 + i]].astype("d")
        beta[:, i] = -np.linalg.solve(c.T @ c + np.eye(3), c.T @ train[:, 256 + i])

    def adjust(a):
        return a[:, 256:264] + (a[:, 264:].reshape(-1, 3, 8) * beta).sum(1)

    y = adjust(train).astype("f")
    dev = adjust(hold)
    scale = np.outer(
        [1, 0.45, 0.48, 0.52, 0.72, 0.65, 0.62, 0.55],
        [
            0.33,
            0.65,
            1.0,
            2,
            0.55,
            0.38,
            0.3,
            0.44,
            0.3,
            0.15,
            0.12,
            0.06,
            0.16,
            0.36,
            0.58,
            0.48,
            0.18,
            0.9,
            0.12,
            0.09,
            0.14,
            1.6,
            1.6,
            2.1,
            0.48,
            0.15,
            0.28,
            0.32,
            0.22,
            0.12,
            1.7,
            1.0,
        ],
    ).ravel()
    x = np.ascontiguousarray(train[:, :256])
    prior = x[:, 9].copy()
    scale[9] = 0
    x *= scale
    models = []
    for target, penalty in [(0.0015, 3.35), (0.0035, 4.85), (0.005, 6.25)]:
        w = np.array([1.0, 0.75, 1.55, -penalty, -0.25, 0.16, 0.12, 0.10])
        signs = np.array([1, 1, 1, -1, -1, 1, 1, 1])
        floor = np.array([-0.001, -0.0006, -0.0006, target, 0, -0.0005, -0.0007, 0])
        strength = np.array([350, 950, 1750, 1400, 280, 200, 100, 0])
        theta = np.zeros(256)
        for t, r in [(0.075, 0.0034), (0.043, 0.0024)]:

            def loss(
                b, temp=t, reg=r, objective=w, limit=floor, weight=strength, sign=signs
            ):
                check(folder, start)
                a = prior + x @ b.astype("f")
                # Probability of switching to the safer candidate.
                p = 1 / (1 + np.exp(np.clip(a / temp, -26, 26)))
                gain = -(p @ y) / len(p)
                gap = np.maximum(0, limit - sign * gain)
                value = (
                    -objective @ gain + 0.5 * weight @ (gap * gap) + 0.5 * reg * (b @ b)
                )
                u = y @ (objective + weight * gap * sign).astype("f")
                grad = reg * b - x.T @ (p * (1 - p) * u) / (len(p) * temp)
                return value, grad

            opt = minimize(
                loss,
                theta,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 75, "ftol": 1e-9},
            )
            theta = opt.x
            coef = scale * theta
            coef[9] = 1
            if not np.isfinite(coef).all():
                raise ValueError("bad weights")
            switched = hold[:, :256] @ coef < 0
            raw = -hold[:, 256:264] * switched[:, None]
            controlled = -dev * switched[:, None]
            stats = raw.mean(0, dtype="d")
            print(
                len(models),
                switched.mean(),
                stats.round(5),
                controlled.mean(0).round(5),
                flush=True,
            )
            models.append(
                {
                    "weights": coef.tolist(),
                    "temperature": t,
                    "reg": r,
                    "objective": w.tolist(),
                    "floor": floor.tolist(),
                    "iterations": opt.nit,
                    "reason": opt.message,
                    "changed": int(switched.sum()),
                    "raw": stats.tolist(),
                    "adjusted": controlled.mean(0).tolist(),
                    "se": (raw.std(0, dtype="d") / np.sqrt(len(hold))).tolist(),
                }
            )
    save(
        folder / "scSafer.json",
        {
            "models": models,
            "train": len(train),
            "hold": len(hold),
            "controls": beta.tolist(),
            "seconds": monotonic() - start,
        },
    )
    with (folder / "scSafer.inc").open("w") as f:
        print("constexpr float scSafer[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{a:.8e}f" for a in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    root = Path("build/b15")
    start = monotonic()
    if len(sys.argv) > 1:
        collect(Path(sys.argv[1]), root, start)
    fit(root / "safety", start)

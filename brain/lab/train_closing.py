"""Fit action corrections on late Sichuan decisions, with held-out raw settlements."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from train_balance import check, digest, generate, save


def collect(binary, root, start):
    p = root / "closing-probe.raw"
    if p.exists():
        raise FileExistsError(p)
    subprocess.run(
        [binary, "130900000", "128", p], timeout=check(root, start), check=True
    )
    a = np.fromfile(p, "f").reshape(-1, 288)
    if not np.isfinite(a).all() or len(a) < 10 or (a[:, 9] < 0).any():
        raise ValueError("probe")
    print("verified", a.shape, flush=True)
    folder = root / "closing"
    generate(binary, [], 131000000, 192000, 1000, folder, start)
    save(
        folder / "probe.json",
        {"first": 130900000, "walls": 128, "rows": len(a), "digest": digest(p)},
    )


def fit(folder, start):
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    groups = [[], []]
    for i, (name, h) in enumerate(sorted(files.items())):
        check(folder, start)
        p = folder / name
        if digest(p) != h or name != f"{131000000 + i * 1000}.raw":
            raise ValueError(p)
        a = np.fromfile(p, "f").reshape(-1, 288)
        if not np.isfinite(a).all() or (a[:, 9] < 0).any():
            raise ValueError(p)
        groups[int(i >= len(files) - 16)].append(a)
    train, held = [np.vstack(g) for g in groups]
    beta = np.zeros((3, 8))
    for i in range(8):
        c = train[:, [264 + i, 272 + i, 280 + i]].astype("d")
        beta[:, i] = -np.linalg.solve(c.T @ c + np.eye(3), c.T @ train[:, 256 + i])
    y = train[:, 256:264].copy()
    y += (train[:, 264:].reshape(-1, 3, 8) * beta).sum(1)
    prior = train[:, 9].copy()
    scale = np.outer(
        [1.0, 0.75, 0.58, 0.48, 0.64, 0.48, 0.47, 0.6],
        [
            0.32,
            0.4,
            0.75,
            1.7,
            0.6,
            0.7,
            0.42,
            0.38,
            0.19,
            0.12,
            0.08,
            0.22,
            0.4,
            0.8,
            0.4,
            0.16,
            0.13,
            0.12,
            0.21,
            1.3,
            1.5,
            2.0,
            0.9,
            0.39,
            0.51,
            0.19,
            0.45,
            0.35,
            0.28,
            1.5,
            1.2,
            0.17,
        ],
    ).ravel()
    scale[9] = 0
    x = np.ascontiguousarray(train[:, :256])
    x *= scale
    gram = x.T @ x
    models = []
    for w in [
        [1, 0.45, 1.2, -3.0, -0.20, 0.22, 0.05, 0],
        [1, 0.72, 1.55, -4.6, -0.28, 0.24, 0.12, 0.1],
        [1, 0.62, 1.65, -5.8, -0.17, 0.4, 0.14, 0],
    ]:
        u = y @ np.asarray(w, "f")
        for method in ["ridge", "direct"]:
            details = {}
            if method == "ridge":
                coef = np.linalg.solve(gram + 320 * np.eye(256), x.T @ (u - prior))
            else:

                def score(b, z=u, objective=w):
                    check(folder, start)
                    t = 0.088
                    p = 1 / (
                        1 + np.exp(np.clip(-(prior + x @ b.astype("f")) / t, -26, 26))
                    )
                    r = 0.0025
                    gains = (p - 1) @ y / len(y)
                    sign = np.array([1, 1, 1, -1, -1, 1, 1, 1])
                    weights = np.array([75, 440, 850, 1450, 120, 160, 0, 0])
                    goal = np.array(
                        [0.0, -0.0008, 0.0, 0.0015, 0.0006, 0.0005, 0.0, 0.0]
                    )
                    gap = np.maximum(0, goal - gains * sign)
                    value = -(p @ z) / len(p) + 0.5 * (
                        weights @ (gap * gap) + r * (b @ b)
                    )
                    direction = y @ (
                        np.asarray(objective) + weights * gap * sign
                    ).astype("f")
                    grad = r * b - x.T @ (p * (1 - p) * direction) / (t * len(p))
                    return value, grad

                opt = minimize(
                    score,
                    np.zeros(256),
                    method="L-BFGS-B",
                    jac=True,
                    options={"maxiter": 65, "ftol": 1.0e-9},
                )
                coef = opt.x
                details = {"iterations": opt.nit, "reason": opt.message}
            coef *= scale
            if not np.isfinite(coef).all():
                raise ValueError("bad parameters")
            switched = held[:, 9] + held[:, :256] @ coef < 0
            change = -held[:, 256:264] * switched[:, None]
            mean = change.mean(0, dtype="d")
            print(
                len(models),
                method,
                len(train),
                len(held),
                switched.sum(),
                mean.round(5),
                flush=True,
            )
            models.append(
                {
                    "weights": coef.tolist(),
                    "objective": w,
                    "method": method,
                    "held": mean.tolist(),
                    "se": (change.std(0, dtype="d") / np.sqrt(len(held))).tolist(),
                    "switches": int(switched.sum()),
                    **details,
                }
            )
    save(
        folder / "scClosing.json",
        {
            "models": models,
            "train": len(train),
            "hold": len(held),
            "seconds": monotonic() - start,
            "controls": beta.tolist(),
        },
    )
    with (folder / "scClosing.inc").open("w") as f:
        print("constexpr float scClosing[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{v:.8e}f" for v in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    root = Path("build/b15")
    start = monotonic()
    if len(sys.argv) > 1:
        collect(Path(sys.argv[1]), root, start)
    fit(root / "closing", start)

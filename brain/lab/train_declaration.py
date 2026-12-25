"""Learn the value of choosing another missing suit after the new exchange policy."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from train_balance import check, digest, generate, save


def collect(root, binary, start):
    p = root / "declare-probe.raw"
    if p.exists():
        raise FileExistsError(p)
    subprocess.run(
        [binary, "126900000", "128", p], timeout=check(root, start), check=True
    )
    x = np.fromfile(p, "f").reshape(128, 290)
    if not np.isfinite(x).all() or (x[:, 184] < 0).any():
        raise ValueError("declaration sample")
    print("checked", x.shape, flush=True)
    folder = root / "declaration"
    generate(binary, [], 127000000, 288000, 1000, folder, start)
    save(
        folder / "probe.json",
        {"digest": digest(p), "first": 126900000, "walls": 128, "width": 290},
    )


def fit(folder, start):
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    parts = [[], []]
    for i, (name, h) in enumerate(sorted(files.items())):
        check(folder, start)
        path = folder / name
        if digest(path) != h or name != f"{127000000 + 1000 * i}.raw":
            raise ValueError(name)
        a = np.fromfile(path, "f").reshape(-1, 290)
        if not np.isfinite(a).all() or (a[:, 184] < 0).any():
            raise ValueError(name)
        parts[int(i >= len(files) - 16)].append(a)
    train, hold = [np.vstack(g) for g in parts]
    beta = np.zeros((3, 8))
    y = train[:, 256:266].copy()
    for i in range(8):
        c = train[:, [266 + i, 274 + i, 282 + i]].astype("d")
        beta[:, i] = -np.linalg.solve(c.T @ c + np.eye(3), c.T @ y[:, i])
        y[:, i] += c @ beta[:, i]
    x = np.ascontiguousarray(train[:, :256])
    prior = x[:, 184].copy()
    scale = np.full(256, 0.095)
    scale[96:104] = [0.45, 0.9, 1.45, 1.6, 0.6, 1.6, 0.7, 0.9]
    scale[176:185] = [0.28, 0.45, 1.0, 1.7, 0.62, 0.3, 0.32, 0.28, 0]
    scale[185:224] = 0.12
    scale[224:] = np.tile([0.16, 0.42, 0.62, 1.3, 0.54, 0.28, 0.26, 0.29], 4)
    x *= scale
    models = []
    for objective in [
        [1, 0.55, 1.4, -3.1, -0.16, 0.14, 0.12, 0, 0, 0],
        [1, 0.65, 1.55, -4.8, -0.18, 0.10, 0.06, 0, -1.2, -0.16],
        [1, 0.55, 1.75, -4.1, -0.19, 0.09, 0.18, 0.05, -2.4, -0.23],
    ]:
        u = y @ np.asarray(objective, "f")
        theta = np.zeros(256)
        for temperature, regularizer in [(0.175, 0.005), (0.095, 0.003)]:

            def loss(b, t=temperature, r=regularizer, z=u):
                check(folder, start)
                p = 1 / (1 + np.exp(np.clip(-(prior + x @ b.astype("f")) / t, -25, 25)))
                return -(p @ z) / len(p) + 0.5 * r * (b @ b), r * b - x.T @ (
                    p * (1 - p) * z
                ) / (len(x) * t)

            opt = minimize(
                loss,
                theta,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 60, "ftol": 1.0e-9},
            )
            theta = opt.x
            coef = theta * scale
            if not np.isfinite(coef).all():
                raise ValueError("bad declaration score")
            switch = hold[:, 184] + hold[:, :256] @ coef < 0
            gain = -hold[:, 256:266] * switch[:, None]
            means = gain.mean(0, dtype="d")
            se = gain.std(0, dtype="d", ddof=1) / np.sqrt(len(gain))
            print(
                len(models),
                len(train),
                len(hold),
                int(switch.sum()),
                means.round(6),
                flush=True,
            )
            models.append(
                {
                    "weights": coef.tolist(),
                    "changed": int(switch.sum()),
                    "gains": means.tolist(),
                    "se": se.tolist(),
                    "objective": objective,
                    "temperature": temperature,
                    "regularizer": regularizer,
                    "iterations": opt.nit,
                    "reason": opt.message,
                }
            )
    save(
        folder / "scDeclare.json",
        {
            "train": len(train),
            "hold": len(hold),
            "models": models,
            "controls": beta.tolist(),
            "seconds": monotonic() - start,
        },
    )
    with (folder / "scDeclare.inc").open("w") as f:
        print("constexpr float scDeclare[6][256] = {", file=f)
        for m in models:
            print("{" + ",".join(f"{a:.8e}f" for a in m["weights"]) + "},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    root = Path("build/b15")
    start = monotonic()
    if len(sys.argv) > 1:
        collect(root, Path(sys.argv[1]), start)
    fit(root / "declaration", start)

"""Train an optional decision to wait in Changsha against taking the current legal win."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from train_balance import check, digest, generate, save
from train_temporal import read


def collect(root, binary, start):
    folder = root / "accept"
    probe = root / "accept-probe.raw"
    if probe.exists():
        raise FileExistsError(probe)
    subprocess.run(
        [binary, "131900000", "128", probe], check=True, timeout=check(root, start)
    )
    a = np.fromfile(probe, "f").reshape(-1, 280)
    if len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("probe")
    print("checked", a.shape, flush=True)
    generate(binary, [], 132000000, 512000, 2000, folder, start)
    save(
        folder / "probe.json",
        {"walls": 128, "first": 131900000, "pairs": len(a), "digest": digest(probe)},
    )


def fit(folder, start, *, name="csAccept", group_key="take_high", is_offer=True):
    controls = 3 if name == "scAccept" else 2
    parts = [[], []]
    for path, held in read(folder):
        chunk = np.fromfile(path, "f").reshape(-1, 264 + controls * 8)
        if not np.isfinite(chunk).all():
            raise ValueError(path)
        parts[int(held)].append(chunk)
    train, hold = (np.vstack(part).astype("d") for part in parts)

    def adjust(rows, beta):
        result = rows[:, 256:264]
        for k in range(controls):
            result = result + rows[:, 264 + 8 * k : 272 + 8 * k] * beta[k]
        return result

    for a in [train, hold]:
        if (
            (is_offer and (a[:, 257] > 0).any())
            or not np.isin(a[:, 224], [0, 1]).all()
            or (is_offer and (a[:, 259] < 0).any())
            or (abs(a[:, [257, 258, 259]]) > 1).any()
        ):
            raise ValueError("win or payment inconsistency")
    beta = np.zeros((controls, 8))
    for i in range(8):
        c = train[:, [264 + 8 * k + i for k in range(controls)]]
        beta[:, i] = -np.linalg.solve(
            c.T @ c + np.eye(controls), c.T @ train[:, 256 + i]
        )
    y = adjust(train, beta)
    groups = []
    for high in [0, 1]:
        a = train[:, 224] == high
        b = hold[:, 224] == high
        x = train[a, :256]
        u = hold[b, :256]
        raw = hold[b, 256:264]
        z = adjust(hold[b], beta)
        mu = x.mean(0)
        sd = x.std(0).clip(0.03, None)
        x = (x - mu) / sd
        x[:, 224] = 1
        models = []
        print("group", high, len(x), len(u), raw.mean(0), flush=True)
        for shrink in [0.025, 0.075, 0.22]:
            check(folder, start)
            reg = np.eye(256) * shrink * len(x)
            reg[224, 224] = 0
            w = np.linalg.solve(x.T @ x + reg, x.T @ y[a])
            w /= sd[:, None]
            w[224] = 0
            w[224] = y[a].mean(0) - mu @ w
            if not np.isfinite(w).all():
                raise ValueError("weights")
            v = u.copy()
            v[:, 224] = 1
            pred = v @ w
            metrics = []
            for objective in [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [1, 0.5, 1.2, -2, -0.1, 0, 0, 0],
                [1, 1.5, 3, -4, -0.25, 0, 0, 0],
            ]:
                chosen = pred @ objective > 0
                gain = raw * chosen[:, None]
                info = {
                    "objective": objective,
                    "switches": int(chosen.sum()),
                    "raw": gain.mean(0).tolist(),
                    "se": (gain.std(0, ddof=1) / np.sqrt(len(u))).tolist(),
                    "corrected": (z * chosen[:, None]).mean(0).tolist(),
                }
                metrics.append(info)
                print(shrink, int(chosen.sum()), gain.mean(0)[:5].round(6), flush=True)
            models.append(
                {"weights": w.T.tolist(), "penalty": shrink, "metrics": metrics}
            )
        groups.append(
            {
                "train": len(x),
                "held": len(u),
                group_key: bool(high),
                ("always_pass" if is_offer else "always_switch"): raw.mean(0).tolist(),
                "models": models,
            }
        )
    flattened = [m for g in groups for m in g["models"]]
    for g in groups:
        del g["models"]
    save(
        folder / f"{name}.json",
        {
            "groups": groups,
            "controls": beta.tolist(),
            "seconds": monotonic() - start,
            "models": flattened,
        },
    )
    with (folder / f"{name}.inc").open("w") as f:
        print("constexpr float " + name + "[6][8][256] = {", file=f)
        for m in flattened:
            print("{", file=f)
            for row in m["weights"]:
                print("{" + ",".join(f"{a:.8e}f" for a in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    start = monotonic()
    root = Path("build/b15")
    if len(sys.argv) > 1:
        collect(root, Path(sys.argv[1]), start)
    fit(root / "accept", start)

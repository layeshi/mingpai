"""Sichuan policy iteration, using complete continuations of the selected teacher."""

import json
import sys

from train_balance import Path, check, digest, generate, np, save, time


def read(p):
    x = np.fromfile(p, "f").reshape(-1, 264)
    if not len(x) or not np.isfinite(x).all() or np.min(x[:, 8]) < -1e-5:
        raise ValueError(p)
    if np.max(np.abs(x[:, [257, 258, 259, 263]])) > 1:
        raise ValueError("nonbinary outcome")
    return x


def fit(folder, start):
    hashes = json.loads((folder / "samples.json").read_text())["hashes"]
    train = np.zeros((264, 264))
    valid = []
    n = 0
    for i, (name, h) in enumerate(sorted(hashes.items())):
        check(folder, start)
        path = folder / name
        if digest(path) != h:
            raise ValueError(path)
        a = read(path)
        if i >= len(hashes) - 16:
            valid.append(a)
        else:
            train += a.T @ a
            n += len(a)
    dev = np.concatenate(valid).astype("d")
    scale = np.full(256, 0.12)
    scale[:8] = 1
    scale[8:10] = 0.3
    scale[106:124] = 0.5
    scale[124:132] = [1.5, 2, 3, 1.0, 1.0, 0.3, 2, 0.2]
    scale[144:188] = 0.4
    scale[188:193] = [1.8, 2, 3, 1.4, 0.3]
    scale[193:212] = 0.36
    scale[212:] = np.tile([0.35, 0.65, 0.75, 1.5, 0.8, 0.5, 0.5, 1, 0.15, 0.15, 0.3], 4)
    prior = np.zeros((256, 8))
    prior[:8] = np.eye(8)
    models = []
    A = train[:256, :256]
    target = train[:256, 256:]
    for lam in (12, 100, 800):
        p = prior + np.linalg.solve(A + np.diag(lam / scale**2), target - A @ prior)
        pred = dev[:, :256] @ p
        y = dev[:, 256:]
        mse = np.mean((pred - y) ** 2, axis=0)
        utility = pred @ np.array([1, 0.75, 1.4, -5.5, -0.15, 0.1, 0.15, 0])
        changed = utility < 0
        gains = (-y * changed[:, None]).mean(0)
        print(lam, np.round(mse, 5), np.round(gains, 5), flush=True)
        models.append(
            {
                "weights": p.T.tolist(),
                "ridge": lam,
                "mse": mse.tolist(),
                "gains": gains.tolist(),
                "swap": float(changed.mean()),
            }
        )
    save(
        folder / "policy.json",
        {
            "train": n,
            "dev": len(dev),
            "models": models,
            "seconds": time.monotonic() - start,
        },
    )
    with (folder / "scPolicy.inc").open("w") as f:
        print("constexpr float scPolicy[3][8][256] = {", file=f)
        for model in models:
            print("{", file=f)
            for row in model["weights"]:
                print("{" + ",".join(f"{v:.8e}f" for v in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    start = time.monotonic()
    if len(sys.argv) > 2:
        generate(Path(sys.argv[2]), [], 117000000, 160000, 500, out, start)
    fit(out, start)

"""On-policy Changsha branch regression around the previous B14 choice."""

import json
import sys
import time
from pathlib import Path

from train_balance import digest, generate, np, save


def fit(folder):
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    gram = np.zeros((168, 168))
    rows = 0
    for i, (name, h) in enumerate(sorted(files.items())):
        path = folder / name
        if digest(path) != h:
            raise ValueError(path)
        a = np.fromfile(path, "f").reshape(-1, 168)
        if not np.isfinite(a).all():
            raise ValueError(path)
        gram += a.T @ a
        rows += len(a)
        if i == len(files) - 17:
            train = gram.copy()
            n = rows
    dev = gram - train
    prior = np.zeros((160, 8))
    prior[0, 0] = 1
    prior[19:27, :] = np.eye(8)
    prior[19, 0] = 0
    scale = np.full(160, 0.15)
    scale[:4] = 0.6
    scale[4:8] = [2, 4, 1, 0.35]
    scale[8:11] = 0.35
    scale[11:43] = 0.9
    scale[66:89] = 0.6
    scale[-28:] = np.tile([1, 2, 0.12, 0.12, 0.5, 0.7, 0.25], 4)
    models = []
    for lam in (20, 170, 1500):
        a = train[:160, :160]
        coefs = prior + np.linalg.solve(
            a + np.diag(lam / scale**2), train[:160, 160:] - a @ prior
        )
        combo = np.vstack((coefs, -np.eye(8)))
        mse = np.diag(combo.T @ dev @ combo) / (rows - n)
        print(lam, np.round(mse, 6), flush=True)
        models.append({"lambda": lam, "weights": coefs.T.tolist(), "mse": mse.tolist()})
    save(folder / "roll.json", {"models": models, "train": n, "dev": rows - n})
    with (folder / "csRoll.inc").open("w") as f:
        print("constexpr float csRoll[3][8][160] = {", file=f)
        for item in models:
            print("{", file=f)
            for row in item["weights"]:
                print("{" + ",".join(f"{x:.8e}f" for x in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if len(sys.argv) > 2:
        generate(
            Path(sys.argv[2]), [], 115000000, 160000, 500, folder, time.monotonic()
        )
    fit(folder)

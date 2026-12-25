"""Fit relative value and risk against the B14 prior, on paired development walls."""

import json
import sys

from train_balance import Path, digest, np, save


def fit(folder):
    info = json.loads((folder / "samples.json").read_text())
    gram = np.zeros((264, 264))
    rows = 0
    for i, (name, h) in enumerate(sorted(info["hashes"].items())):
        path = folder / name
        if digest(path) != h:
            raise ValueError(name)
        mat = np.fromfile(path, "f").reshape(-1, 528)
        x = mat[:, :256] - mat[:, 256:512]
        y = mat[:, 512:520] - mat[:, 520:528]
        a = np.column_stack((x, y))
        gram += a.T @ a
        rows += len(a)
        if i == len(info["hashes"]) - 9:
            train = gram.copy()
            n = rows
    dev = gram - train
    prior = np.zeros((256, 8))
    prior[203, 0] = 1
    prior[160, 1] = 1
    prior[161, 2] = 1
    prior[180, 3] = 1
    prior[180, 4] = 1
    prior[181, 4] = 5
    prior[162, 5] = 1
    prior[163, 6] = 1
    scale = np.full(256, 0.15)
    scale[96:160] = 0.4
    scale[160:180] = 1
    scale[180:182] = 4
    scale[182:188] = 1.3
    scale[188:203] = 0.3
    scale[203:205] = 1
    scale[205:223] = 0.75
    scale[223:225] = 3
    models = []
    for penalty in [25, 250, 2000]:
        a = train[:256, :256]
        coefs = prior + np.linalg.solve(
            a + np.diag(penalty / scale**2), train[:256, 256:] - a @ prior
        )
        combo = np.vstack((coefs, -np.eye(8)))
        err = np.diag(combo.T @ dev @ combo) / (rows - n)
        models.append(
            {"penalty": penalty, "weights": coefs.T.tolist(), "mse": err.tolist()}
        )
        print(penalty, err)
    save(folder / "csLinear.json", {"train": n, "dev": rows - n, "models": models})
    with (folder / "csLinear.inc").open("w") as f:
        print("constexpr float csLinear[3][8][256] = {", file=f)
        for model in models:
            print("{", file=f)
            for row in model["weights"]:
                print("{" + ",".join(f"{z:.8e}f" for z in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))

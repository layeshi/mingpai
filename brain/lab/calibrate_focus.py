"""Fit an additive correction to the frozen Sichuan ensemble on close decisions."""

import json
import sys

from train_balance import Path, digest, np, save


def fit(folder):
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    a = np.zeros((216, 216))
    first = len(files) - 8
    valid = []
    for i, (name, h) in enumerate(sorted(files.items())):
        p = folder / name
        if digest(p) != h:
            raise ValueError(name)
        z = np.fromfile(p, "f").reshape(-1, 432)
        row = np.column_stack((z[:, :208] - z[:, 208:416], z[:, 416:424] - z[:, 424:]))
        if i < first:
            a += row.T @ row
        else:
            valid.append(row)
    valid = np.vstack(valid)
    labels = valid[:, 208:]
    # The two experts have already been trained on earlier, disjoint walls.
    prior = np.zeros((208, 8))
    prior[:8] = 0.6 * np.eye(8)
    prior[8:16] = 0.4 * np.eye(8)
    scale = np.full(208, 0.12)
    scale[:16] = 1
    scale[16:21] = 1.3
    scale[22] = 0.5
    scale[38:40] = 1.3
    scale[60:85] = 0.4
    scale[85:109] = 0.5
    models = []

    def score(pred):
        diff = pred[:, 0] + 0.6 * pred[:, 1] + pred[:, 2] - 3.3 * pred[:, 3]
        return {
            "mse": ((pred - labels) ** 2).mean(axis=0).tolist(),
            "swap": float((diff < 0).mean()),
            "gains": (-labels * (diff < 0)[:, None]).mean(0).tolist(),
        }

    print("prior", score(valid[:, :208] @ prior))
    for lam in (40, 400, 4000):
        coef = prior + np.linalg.solve(
            a[:208, :208] + np.diag(lam / scale**2),
            a[:208, 208:] - a[:208, :208] @ prior,
        )
        report = score(valid[:, :208] @ coef)
        print(lam, report)
        models.append({"lambda": lam, "parameters": coef.T.tolist(), "dev": report})
    save(folder / "corrections.json", {"models": models})
    with (folder / "scCorrection.inc").open("w") as f:
        print("constexpr float correction[3][8][208]={", file=f)
        for m in models:
            print("{", file=f)
            for row in m["parameters"]:
                print("{" + ",".join(f"{z:.8e}f" for z in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))

"""Counterfactual same-wall action regression. Reserve final 16k walls."""

import json
import sys

from train_balance import Path, digest, generate, np, save, time


def train(folder, binary):
    start = time.monotonic()
    if binary:
        generate(binary, [], 105010000, 320000, 2000, folder, start)


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)


def fit(folder):
    gram = np.zeros((328, 328))
    rows = 0
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    for i, (name, h) in enumerate(sorted(files.items())):
        p = folder / name
        if digest(p) != h:
            raise ValueError(name)
        a = np.fromfile(p, "f").reshape(-1, 328)
        gram += a.T @ a
        rows += len(a)
        if i == len(files) - 9:
            train = gram.copy()
            n = rows
    dev = gram - train
    prior = np.zeros((320, 8))
    prior[104, 0] = 1
    prior[114, 0] = -1.5
    prior[115, 0] = -1
    prior[116, 0] = -2
    prior[120, 0] = -2
    prior[96, 1] = 1
    prior[97, 2] = 1
    prior[114, 3] = 1
    prior[114:117, 4] = [1, 1, 2]
    prior[103, 5] = 4
    prior[102, 6] = 6
    prior[100, 7] = 1
    scale = np.full(320, 0.1)
    scale[96:114] = 1.2
    scale[114:121] = 2
    scale[122:134] = 0.24
    scale[134:154] = 0.4
    scale[154:178] = 0.5
    scale[178:304] = np.tile(
        [1.3, 1.3, 1.3, 0.3, 1, 0.25, 0.25, 0.4, 0.3, 0.4, 1, 0.4, 0.6, 0.6], 9
    )
    models = []
    for penalty in (15, 150, 1200):
        a = train[:320, :320]
        coeff = prior + np.linalg.solve(
            a + np.diag(penalty / scale**2), train[:320, 320:] - a @ prior
        )
        combined = np.vstack((coeff, -np.eye(8)))
        err = np.diag(combined.T @ dev @ combined) / (rows - n)
        models.append(
            {"penalty": penalty, "coeff": coeff.T.tolist(), "mse": err.tolist()}
        )
        print("penalty", penalty, err, flush=True)
    save(folder / "models.json", {"train": n, "dev": rows - n, "models": models})
    with (folder / "scPairs.inc").open("w") as f:
        print("constexpr float scPairs[3][8][320] = {", file=f)
        for model in models:
            print("{", file=f)
            for row in model["coeff"]:
                print("{" + ",".join(f"{z:.8e}f" for z in row) + "},", file=f)
            print("},", file=f)
        print("};", file=f)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))

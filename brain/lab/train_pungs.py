"""Estimate completion, opportunity cost and liability under an all-pung continuation."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

from train_balance import check, digest, export, fit, generate, np, save


def read(p):
    a = np.fromfile(p, "f").reshape(-1, 200)
    z = a[:, 192:]
    if not np.isfinite(a).all() or not np.isin(z[:, :6], [0, 1]).all():
        raise ValueError(p)
    if (
        np.any(z[:, 0] < z[:, 1])
        or np.any(z[:, 4] > z[:, 3])
        or np.any(z[:, 0] + z[:, 3] + z[:, 5] > 1)
    ):
        raise ValueError("impossible outcome")
    if not np.allclose(z[:, 7] * 6, z[:, 3] + 5 * z[:, 4]) or np.any(
        (z[:, 0] > 0) & (z[:, 6] != (1 + 2 * z[:, 1]))
    ):
        raise ValueError("payment")
    return a


def score(train, held, model):
    def index(x):
        pairs, sets, _, opened, left = x[:, 168:173].astype(int).T
        return ((pairs * 5 + sets) * 5 + opened) * 7 + left // 9

    ix = index(train)
    y = train[:, 192:].astype("d")
    bins = 7 * 5 * 5 * 7
    sums = np.zeros((bins, 8))
    np.add.at(sums, ix, y)
    prior = (sums + 3 * y.mean(0)) / (np.bincount(ix, minlength=bins)[:, None] + 3)
    w, b, u, c, v, d = [np.asarray(t, "f") for t in model["weights"]]
    out = np.maximum(np.maximum(held[:, :192] @ w + b, 0) @ u + c, 0) @ v + d
    out[:, :6] = 1 / (1 + np.exp(-out[:, :6].clip(-30, 30)))
    truth = held[:, 192:].astype("d")
    result = {"rows": len(held), "actual": truth.mean(0).tolist()}
    for name, z in (("grouped", prior[index(held)]), ("predicted", out)):
        result[name] = {
            "mse": ((truth - z) ** 2).mean(0).tolist(),
            "mean": z.mean(0, dtype="d").tolist(),
        }
    return result


def run(binary=None):
    root = Path("build/b15")
    folder = root / "pungs"
    start = monotonic()
    if binary:
        path = root / "pungs-recheck.raw"
        subprocess.run(
            [binary, "144950000", "128", path], check=True, timeout=check(root, start)
        )
        assert digest(path) == digest(root / "pungs-probe.raw")
        count = len(read(path))
        print("checked", count, flush=True)
        generate(binary, [], 145000000, 192000, 2000, folder, start, workers=4)
        save(
            folder / "probe.json",
            {"first": 144950000, "walls": 128, "rows": count, "digest": digest(path)},
        )
    manifest = json.loads((folder / "samples.json").read_text())["hashes"]
    assert len(manifest) == 96
    blocks = []
    for i, (name, h) in enumerate(sorted(manifest.items())):
        path = folder / name
        if name != f"{145000000 + i * 2000}.raw" or digest(path) != h:
            raise ValueError(name)
        blocks.append(read(path))
    train = np.vstack(blocks[:-6])
    held = np.vstack(blocks[-6:])
    model = fit(train, held, 192, 8, 49172, folder, start, 12)
    save(folder / "csPungs.json", model)
    export("csPungs", model, folder / "csPungs.inc")
    metrics = score(train, held, model)
    save(folder / "error.json", metrics)
    save(folder / "done.json", {"seconds": monotonic() - start})
    print(metrics, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else None)

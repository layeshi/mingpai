"""Measure the time until the opponents finish a Changsha hand."""

import json
import subprocess
import sys

from train_balance import Path, check, digest, export, generate, np, save, time
from train_value import fit


def read(path):
    a = np.fromfile(path, "f").reshape(-1, 136)
    z = a[:, 128:]
    if not np.isfinite(a).all() or not np.isin(z[:, :6], [0, 1]).all():
        raise ValueError(path)
    if not np.array_equal(
        z[:, :5], np.rint(14 * z[:, 6, None]) >= np.array([1, 2, 4, 6, 9])
    ):
        raise ValueError("inconsistent turns")
    return a


def evaluate(data, dev, model):
    def groups(a):
        return np.rint(a[:, 0] * 54).astype(int) * 3 + (a[:, 1] + a[:, 2]).astype(int)

    key = groups(data)
    ground = data[:, 128:].astype("d")
    mean = ground.mean(0)
    prior = np.vstack(
        [ground[key == k].mean(0) if np.any(key == k) else mean for k in range(165)]
    )
    w, b, u, c, v, d = [np.asarray(p, "f") for p in model["weights"]]
    y = np.maximum(np.maximum(dev[:, :128] @ w + b, 0) @ u + c, 0) @ v + d
    y[:, :6] = 1 / (1 + np.exp(-y[:, :6].clip(-30, 30)))
    actual = dev[:, 128:].astype("d")
    stats = {"rows": len(dev), "actual": actual.mean(0).tolist()}
    for label, p in [("grouped", prior[groups(dev)]), ("network", y)]:
        stats[label] = {
            "mse": ((actual - p) ** 2).mean(0).tolist(),
            "draw_mae": float(14 * np.mean(abs(actual[:, 6] - p[:, 6]))),
        }
    return stats


def run(root, binary=None):
    folder = root / "pace"
    start = time.monotonic()
    if binary:
        path = root / "pace-probe.raw"
        if path.exists():
            raise FileExistsError(path)
        subprocess.run(
            [binary, "137950000", "128", path], timeout=check(root, start), check=True
        )
        probe = read(path)
        assert len(probe) >= 128
        print("checked", probe.shape, flush=True)
        generate(binary, [], 138000000, 192000, 2000, folder, start)
        save(
            folder / "probe.json",
            {
                "walls": 128,
                "first": 137950000,
                "rows": len(probe),
                "digest": digest(path),
            },
        )
    manifest = json.loads((folder / "samples.json").read_text())["hashes"]
    blocks = []
    for i, (name, h) in enumerate(sorted(manifest.items())):
        f = folder / name
        if digest(f) != h or name != f"{138000000 + i * 2000}.raw":
            raise ValueError(f)
        blocks.append(read(f))
    assert len(blocks) == 96
    data = np.vstack(blocks[:-4])
    dev = np.vstack(blocks[-4:])
    model = fit(data, dev, 128, 8, 1851, folder, start, 16)
    save(folder / "csPace.json", model)
    export("csPace", model, folder / "csPace.inc")
    stats = evaluate(data, dev, model)
    save(folder / "error.json", stats)
    save(folder / "done.json", {"seconds": time.monotonic() - start})
    print(stats, flush=True)


if __name__ == "__main__":
    run(Path("build/b15"), Path(sys.argv[1]) if len(sys.argv) > 1 else None)

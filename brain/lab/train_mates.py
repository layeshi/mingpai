"""Measure the chance of drawing a mate or developing a triplet."""

import json
import subprocess
import sys

from train_balance import Path, check, digest, export, generate, np, save, time
from train_value import fit


def read(path):
    a = np.fromfile(path, "f").reshape(-1, 224)
    z = a[:, 216:]
    if not np.isfinite(a).all() or not np.isin(z[:, :6], [0, 1]).all():
        raise ValueError(path)
    if (
        not np.array_equal(z[:, 1], z[:, 2] + z[:, 3])
        or np.any(z[:, 4] > z[:, 0])
        or np.any(z[:, 5] > z[:, 1])
        or np.any((a[:, 205] == 1) & (z[:, 1] > z[:, 0]))
        or np.any(  # A previously shown tile can still be discarded and claimed.
            (a[:, 205] + a[:, 206] < 3) & (z[:, 2] > 0)
        )
    ):
        raise ValueError("invalid mate event")
    return a


def evaluate(data, dev, model):
    def groups(a):
        hand = a[:, 205].astype(int) - 1
        unseen = a[:, 206].astype(int) - 1
        rank = a[:, 215].astype(int)
        left = np.rint(a[:, 207] * 54).astype(int) // 9
        return ((hand * 3 + unseen) * 9 + rank) * 7 + left

    key = groups(data)
    ground = data[:, 216:].astype("d")
    mean = ground.mean(0)
    n = 2 * 3 * 9 * 7
    sums = np.zeros((n, 8))
    np.add.at(sums, key, ground)
    count = np.bincount(key, minlength=n)
    prior = (sums + mean * 5) / (count[:, None] + 5)
    w, b, u, c, v, d = [np.asarray(p, "f") for p in model["weights"]]
    y = np.maximum(np.maximum(dev[:, :216] @ w + b, 0) @ u + c, 0) @ v + d
    y[:, :6] = 1 / (1 + np.exp(-y[:, :6].clip(-30, 30)))
    actual = dev[:, 216:].astype("d")
    stats = {"rows": len(dev), "actual": actual.mean(0).tolist()}
    for label, p in [("grouped", prior[groups(dev)]), ("network", y)]:
        stats[label] = {
            "mse": ((actual - p) ** 2).mean(0).tolist(),
            "predicted": p.mean(0, dtype="d").tolist(),
        }
    return stats


def run(root, binary=None):
    folder = root / "mates"
    start = time.monotonic()
    if binary:
        path = root / "mates-probe.raw"
        if path.exists():
            raise FileExistsError(path)
        subprocess.run(
            [binary, "139950000", "128", path], timeout=check(root, start), check=True
        )
        probe = read(path)
        assert len(probe) >= 128
        print("checked", probe.shape, flush=True)
        generate(binary, [], 140000000, 192000, 2000, folder, start)
        save(
            folder / "probe.json",
            {
                "walls": 128,
                "first": 139950000,
                "rows": len(probe),
                "digest": digest(path),
            },
        )
    manifest = json.loads((folder / "samples.json").read_text())["hashes"]
    blocks = []
    for i, (name, h) in enumerate(sorted(manifest.items())):
        f = folder / name
        if digest(f) != h or name != f"{140000000 + i * 2000}.raw":
            raise ValueError(f)
        blocks.append(read(f))
    assert len(blocks) == 96
    data = np.vstack(blocks[:-4])
    dev = np.vstack(blocks[-4:])
    model = fit(data, dev, 216, 8, 1913, folder, start, 16)
    save(folder / "csMates.json", model)
    export("csMates", model, folder / "csMates.inc")
    stats = evaluate(data, dev, model)
    save(folder / "error.json", stats)
    save(folder / "done.json", {"seconds": time.monotonic() - start})
    print(stats, flush=True)


if __name__ == "__main__":
    run(Path("build/b15"), Path(sys.argv[1]) if len(sys.argv) > 1 else None)

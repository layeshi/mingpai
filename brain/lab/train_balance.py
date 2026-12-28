"""B15 generation, fit and export. No evaluation walls are used here."""

import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from train_regional import digest, save
from train_value import check, fit, np


def generate(binary, args, first, n, batch, folder, start, workers=8):
    if not 1 <= workers <= 8:
        raise ValueError("worker count")
    folder.mkdir(parents=True)
    plan = {
        "binary": digest(binary),
        "versions": {"cs": "cs-v2", "sc": "sc-v1"},
        "args": args,
        "first": first,
        "count": n,
        "batch": batch,
        "workers": workers,
        "seconds": 3600,
        "numpy": np.__version__,
    }
    save(folder / "plan.json", plan)
    assert 101000000 <= first and first + n <= 180000000 and n % batch == 0

    def job(i):
        p = folder / f"{i}.raw"
        subprocess.run(
            [binary, *args, str(i), str(batch), p],
            check=True,
            timeout=check(folder, start),
        )
        return p.name, digest(p)

    with ThreadPoolExecutor(workers) as pool:
        hashes = dict(pool.map(job, range(first, first + n, batch)))
    assert digest(binary) == plan["binary"]
    save(
        folder / "samples.json", {"hashes": hashes, "seconds": time.monotonic() - start}
    )
    print("generated", time.monotonic() - start, flush=True)
    return [folder / p for p in hashes]


def export(name, model, path):
    values = np.concatenate(
        [np.asarray(p, dtype="f").ravel() for p in model["weights"]]
    )
    assert np.isfinite(values).all()
    with path.open("w") as f:
        print("constexpr float " + name + "[] = {", file=f)
        for i in range(0, len(values), 8):
            print(
                "    " + ", ".join(f"{v:.8e}f" for v in values[i : i + 8]) + ",", file=f
            )
        print("};", file=f)


def train_open(folder, binary):
    start = time.monotonic()
    files = generate(binary, [], 101010000, 1280000, 8000, folder, start)
    data = np.concatenate([np.fromfile(p, "f").reshape(-1, 200) for p in files])
    for j, name in enumerate(("scSwap", "scLack")):
        xy = np.column_stack((data[:, 96 * j : 96 * j + 96], data[:, -8:]))
        model = fit(xy[:-32000], xy[-32000:], 96, 8, 150 + j, folder, start, 20)
        save(folder / (name + ".json"), model)
        export(name, model, folder / (name + ".inc"))
    save(folder / "done.json", {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    train_open(args.folder, args.binary)

"""Train a paired outcome model on disagreements and wider legal alternatives."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from fit_dual import fit
from train_balance import check, digest, generate, save


def collect(binary, root, start):
    probe = root / "diverse-probe.raw"
    if probe.exists():
        raise FileExistsError(probe)
    subprocess.run(
        [binary, "129900000", "128", probe], timeout=check(root, start), check=True
    )
    a = np.fromfile(probe, "f").reshape(-1, 544)
    if not np.isfinite(a).all() or len(a) < 50:
        raise ValueError("probe")
    print("probe", a.shape, flush=True)
    folder = root / "diverse"
    generate(binary, [], 130000000, 160000, 1000, folder, start)
    save(
        folder / "probe.json",
        {"first": 129900000, "walls": 128, "pairs": len(a), "digest": digest(probe)},
    )


def prepare(root, start):
    folder = root / "diverse"
    files = sorted(json.loads((folder / "samples.json").read_text())["hashes"].items())

    def read(name, h):
        check(folder, start)
        p = folder / name
        if digest(p) != h:
            raise ValueError(name)
        a = np.fromfile(p, "f").reshape(-1, 544)
        if not np.isfinite(a).all():
            raise ValueError(name)
        return a

    a = np.vstack([read(name, h)[:, 512:] for name, h in files[:-8]]).astype("d")
    beta = np.zeros((2, 8))
    for i in range(8):
        c = a[:, [16 + i, 24 + i]]
        beta[:, i] = -np.linalg.solve(
            c.T @ c + np.eye(2), c.T @ (a[:, i] - a[:, 8 + i])
        )
    out = root / "diverse-fit"
    out.mkdir()
    hashes = {}
    for j, (name, h) in enumerate(files):
        a = read(name, h)
        b = np.ascontiguousarray(a[:, :528])
        if j < len(files) - 8:
            correction = 0.5 * (a[:, 528:].reshape(-1, 2, 8) * beta).sum(axis=1)
            b[:, 512:520] += correction
            b[:, 520:528] -= correction
        b.tofile(out / name)
        hashes[name] = digest(out / name)
    save(
        out / "samples.json",
        {"hashes": hashes, "controls": beta.tolist(), "seconds": monotonic() - start},
    )
    fit(out, "csDiverse", 256, 1553, 16)


if __name__ == "__main__":
    root = Path("build/b15")
    start = monotonic()
    if len(sys.argv) > 1:
        collect(Path(sys.argv[1]), root, start)
    prepare(root, start)

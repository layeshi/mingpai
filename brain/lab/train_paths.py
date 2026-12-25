"""Train paired comparisons between multi-step strategies before opening the hand."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from train_accept import fit
from train_balance import check, digest, generate, save


def collect(root, binary, start):
    folder = root / "paths"
    probe = root / "paths-probe.raw"
    if probe.exists():
        raise FileExistsError(probe)
    subprocess.run(
        [binary, "145950000", "128", probe], check=True, timeout=check(root, start)
    )
    a = np.fromfile(probe, "f").reshape(-1, 280)
    if len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("probe")
    print("checked", a.shape, flush=True)
    generate(binary, [], 146000000, 128000, 1000, folder, start, workers=8)
    save(
        folder / "probe.json",
        {"walls": 128, "first": 145950000, "pairs": len(a), "digest": digest(probe)},
    )


if __name__ == "__main__":
    start = monotonic()
    root = Path("build/b15")
    if len(sys.argv) > 1:
        collect(root, Path(sys.argv[1]), start)
    fit(
        root / "paths",
        start,
        name="csPaths",
        group_key="speed",
        is_offer=False,
    )

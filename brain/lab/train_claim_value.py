"""Train paired comparisons between claiming a tile and keeping the next natural draw."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from train_accept import fit
from train_balance import check, digest, generate, save


def collect(root, binary, start):
    folder = root / "claim-value"
    probe = root / "claim-value-probe.raw"
    if probe.exists():
        raise FileExistsError(probe)
    subprocess.run(
        [binary, "136950000", "128", probe], check=True, timeout=check(root, start)
    )
    a = np.fromfile(probe, "f").reshape(-1, 280)
    if len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("probe")
    print("checked", a.shape, flush=True)
    generate(binary, [], 137000000, 96000, 500, folder, start)
    save(
        folder / "probe.json",
        {"walls": 128, "first": 136950000, "pairs": len(a), "digest": digest(probe)},
    )


if __name__ == "__main__":
    start = monotonic()
    root = Path("build/b15")
    if len(sys.argv) > 1:
        collect(root, Path(sys.argv[1]), start)
    fit(
        root / "claim-value",
        start,
        name="csClaimValue",
        group_key="peng",
        is_offer=False,
    )

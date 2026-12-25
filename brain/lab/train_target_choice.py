"""Train paired comparisons between Changsha options with different large-hand projections."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from train_accept import fit
from train_balance import check, digest, generate, save


def collect(root, binary, start):
    folder = root / "target-choice"
    probe = root / "target-choice-probe.raw"
    if probe.exists():
        raise FileExistsError(probe)
    subprocess.run(
        [binary, "134950000", "128", probe], check=True, timeout=check(root, start)
    )
    a = np.fromfile(probe, "f").reshape(-1, 280)
    if len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("probe")
    print("checked", a.shape, flush=True)
    generate(binary, [], 135000000, 128000, 1000, folder, start)
    save(
        folder / "probe.json",
        {"walls": 128, "first": 134950000, "pairs": len(a), "digest": digest(probe)},
    )


if __name__ == "__main__":
    start = monotonic()
    root = Path("build/b15")
    if len(sys.argv) > 1:
        collect(root, Path(sys.argv[1]), start)
    fit(
        root / "target-choice",
        start,
        name="csTargetChoice",
        group_key="response",
        is_offer=False,
    )

"""Train paired comparisons between the B14 and B15 actions at a disagreement."""

import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from train_accept import fit
from train_balance import check, digest, generate, save


def collect(root, binary, start):
    folder = root / "duel"
    probe = root / "duel-probe.raw"
    if probe.exists():
        raise FileExistsError(probe)
    subprocess.run(
        [binary, "138950000", "128", probe], check=True, timeout=check(root, start)
    )
    a = np.fromfile(probe, "f").reshape(-1, 280)
    if len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("probe")
    print("checked", a.shape, flush=True)
    generate(binary, [], 139000000, 96000, 500, folder, start)
    save(
        folder / "probe.json",
        {"walls": 128, "first": 138950000, "pairs": len(a), "digest": digest(probe)},
    )


if __name__ == "__main__":
    start = monotonic()
    root = Path("build/b15")
    if len(sys.argv) > 1:
        collect(root, Path(sys.argv[1]), start)
    fit(
        root / "duel",
        start,
        name="csDuel",
        group_key="response",
        is_offer=False,
    )

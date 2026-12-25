"""Train paired values for close Sichuan actions with the current blended continuation."""

import subprocess
import sys
import time
from pathlib import Path
from train_balance import generate, np
from fit_dual import fit

if __name__ == "__main__":
    out = Path("build/b15/continued")
    if len(sys.argv) > 1:
        binary = Path(sys.argv[1])
        probe = out.parent / "continued-check.raw"
        if probe.exists():
            raise FileExistsError(probe)
        subprocess.run(
            [binary, "refine", "120900000", "64", probe], check=True, timeout=120
        )
        a = np.fromfile(probe, "f").reshape(-1, 528)
        assert len(a) > 0 and np.isfinite(a).all() and (a[:, 9] >= a[:, 265]).all()
        print("verified", len(a), "pairs", flush=True)
        generate(binary, ["refine"], 121000000, 240000, 2000, out, time.monotonic())
    fit(out, "continued", 256, 199, 18)

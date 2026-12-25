"""Compare the exported probabilities against the trainer at every pilot decision."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from critic import forward, prob, save
from trajectories import read


def check(binary, version, name):
    folder = Path("build/b15/transitions" if version == 794 else "build/b15/release")
    pilot = Path("build/b15/td-bin/pilot.raw")
    a, _ = read(pilot, 152980000, 128)
    out = folder / f"predictions-{version}.raw"
    subprocess.run([binary, pilot, out, str(version)], check=True, timeout=120)
    cpp = np.fromfile(out, "f").reshape(-1, 8)
    params = [
        np.asarray(x, "f")
        for x in json.loads((folder / f"{name}.json").read_text())["weights"]
    ]
    y = prob(forward(a[:, :224], params)[2])
    assert cpp.shape == y.shape and abs(y - cpp).max() < 0.0001
    save(
        Path(f"brain/evidence/b15/parity/transition-{version}.json"),
        {"rows": len(a), "max_error": float(abs(y - cpp).max())},
    )


if __name__ == "__main__":
    for version, name in enumerate(("csTransition", "csReleaseRaw", "csRelease"), 794):
        check(Path(sys.argv[1]), version, name)

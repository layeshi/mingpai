"""Train an exchange model using close alternatives and downstream outcomes."""

import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from train_balance import generate
from fit_dual import fit


def train(binary, folder):
    path = folder.parent / "gift-probe.raw"
    if path.exists():
        raise FileExistsError(path)
    subprocess.run([binary, "118900000", "64", path], check=True, timeout=120)
    data = np.fromfile(path, "f").reshape(64, 528)
    if not np.isfinite(data).all() or np.any(
        np.all(data[:, :256] == data[:, 256:512], axis=1)
    ):
        raise ValueError(path)
    print("verified", len(data), "pairs", flush=True)
    generate(binary, [], 119000000, 800000, 4000, folder, time.monotonic())
    fit(folder, "gift", 256, 195, 20)


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]))

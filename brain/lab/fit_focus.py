"""Second Sichuan policy iteration, concentrating on competing high-rated moves."""

import sys
import time
from pathlib import Path

from fit_dual import fit
from train_balance import generate

folder = Path(sys.argv[1])
if len(sys.argv) > 2:
    generate(
        Path(sys.argv[2]), ["focus"], 113010000, 240000, 1000, folder, time.monotonic()
    )
fit(folder, "focus", 208, 162, 16)

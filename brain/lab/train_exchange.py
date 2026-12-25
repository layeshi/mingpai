"""Learn exchange and declaration from alternate starts on identical deals."""

import sys
from pathlib import Path
from time import monotonic

from fit_dual import fit
from train_balance import generate

for mode, first, n, seed in [
    ("swap", 110000000, 960000, 159),
    ("lack", 111000000, 640000, 160),
]:
    folder = Path(sys.argv[1]) / mode
    if len(sys.argv) > 2:
        generate(Path(sys.argv[2]), [mode], first, n, 4000, folder, monotonic())
    fit(folder, mode, 176, seed, 15)

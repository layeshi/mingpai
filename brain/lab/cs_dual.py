import sys

from fit_dual import fit
from train_balance import Path, generate, time

folder = Path(sys.argv[1])
if len(sys.argv) > 2:
    generate(Path(sys.argv[2]), [], 107010000, 240000, 1000, folder, time.monotonic())
fit(folder, "cs", 256, 156, 17)

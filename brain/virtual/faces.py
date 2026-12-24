from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mats import tile

folder = Path("build/virtual/faces")
folder.mkdir(parents=True, exist_ok=True)
for s, key in zip("WBT", "wpb"):
    for n in range(1, 10):
        # The concept art only has a stick for T1. This fixture never shows its face.
        if s == "T" and n == 1:
            continue
        tile(key + str(n)).save(folder / f"{s}{n}.png")

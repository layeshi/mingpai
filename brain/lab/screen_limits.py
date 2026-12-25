"""Test all six action optimizers against the unchanged teacher and the direct optimizer."""

import sys
from pathlib import Path
from screen_combined import evaluate
from screen_preference import arms

if __name__ == "__main__":
    baseline = arms("sc")
    items = baseline[:2]
    for i in range(6):
        w = baseline[1].copy()
        w[5] = 4201 + i
        items.append(w)
    evaluate(
        Path(sys.argv[1]), Path("build/b15/test-limits"), "sc", 180470000, 12288, items
    )

"""Measure the impact of discard order while clearing the missing suit."""

import sys
from pathlib import Path

from screen_combined import evaluate
from select_b15 import select

if __name__ == "__main__":
    root = Path("build/b15")
    base = select(root / "tune-sc", "sc")[2]
    items = []
    for k in range(6):
        w = base.copy()
        w[7] += k * 16
        items.append(w)
    evaluate(Path(sys.argv[1]), root / "clearing", "sc", 180320000, 6144, items)

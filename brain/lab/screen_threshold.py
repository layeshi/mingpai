"""Replicate the strongest exposure controls, including a stand-on-win condition."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_safety import arm

if __name__ == "__main__":
    items = [
        arm(0, 0),
        arm(5, 110, -4),
        arm(5, 120, -6),
        arm(5, 130, -7),
        arm(5, 140, -8),
        arm(5, 140, -10, 2),
        arm(5, 160, -14, 2),
        arm(3, 145, -10),
        arm(3, 160, -14),
        arm(4, 150, -15),
        arm(4, 180, -20, 2),
    ]
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/threshold-test"),
        "sc",
        182030000,
        24576,
        items,
    )

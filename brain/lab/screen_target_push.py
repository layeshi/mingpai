"""Separate the incentives for all wins, high wins, and high self-draws."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_target_choice import arm


if __name__ == "__main__":
    items = [
        arm(),
        arm(1, 1, 150, 420, 300, 20, 120),
        arm(1, 1, 175, 620, 270, 18, 400),
        arm(1, 1, 155, 850, 305, 30, 80),
        arm(1, 1, 250, 620, 325, 45, 250),
        arm(2, 1, 160, 550, 315, 20, 550, 80, 180),
        arm(1, 1, 170, 350, 240, 25, 700, 55, 90),
        arm(0, 1, 195, 650, 300, 35, 0, 30, 100, 3, 8),
        arm(2, 1, 210, 820, 370, 20, 350, 105, 180, 2, 20),
        arm(1, 1, 265, 575, 360, 28, 235, 75, 170, 1, 8),
    ]
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/target-push"),
        "cs",
        182640000,
        8192,
        items,
        workers=4,
    )

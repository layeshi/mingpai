"""Measure how tile retention predictions change full-game results."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_target_choice import arm as prior
from tune_b15 import Sweep


def arm(pairs=2, draw=100, triple=300, fast=0, early=0, risk=100, split=0, left=0):
    return [6, pairs, draw, triple, fast, early, risk, split, left] + [0] * 14 + [691]


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0)
    Sweep(binary, root / "mates-parity", workers=4).run(
        "cs", 182899900, 24, [prior(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(1, 150, 0),
        arm(2, 0, 600),
        arm(3, 100, 600),
        arm(2, 0, 0, 250, 650),
        arm(2, 50, 100, 0, 0, 250, 1),
        arm(2, 200, 500, 0, 0, 0, 0, 22),
        arm(1, -100, -300, 0, 0, 0),
    ]
    evaluate(binary, root / "mates-test", "cs", 182900000, 4096, items, workers=4)

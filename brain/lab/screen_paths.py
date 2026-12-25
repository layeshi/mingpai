"""Measure selective switching to scoring or speed before the first meld."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_mates import arm as prior
from tune_b15 import Sweep


def arm(
    k=1,
    mode=1,
    win=130,
    high=270,
    loss=400,
    cost=40,
    draw=20,
    big=150,
    risk=45,
    heavy=130,
    attack=0,
    speed=0,
    cap=0,
):
    return (
        [6, mode, win, high, loss, cost, draw, big, risk, heavy, attack, speed, cap]
        + [0] * 10
        + [761 + k]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(mode=0)
    Sweep(binary, root / "paths-parity", workers=4).run(
        "cs",
        183099900,
        24,
        [prior(3, 100, 600), anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        arm(0),
        arm(1),
        arm(2),
        arm(1, 2),
        arm(1, 3),
        arm(1, 4),
        arm(1, 5),
        arm(1, 1, 0, 0, 0, 0, 0, 0, 0, 0),
        arm(2, 1, 175, 400, 520, 60, 50, 220, 120, 280, 5, 3, 10),
        arm(1, 1, 180, 420, 460, 50, 0, 200, 75, 180, -5, 3, 12),
        arm(2, 1, 270, 320, 440, 25, 20, 180, 70, 100, 2, -2, 8),
    ]
    evaluate(binary, root / "paths-test", "cs", 183100000, 4096, items, workers=4)

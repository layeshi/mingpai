"""Measure when taking B14's single step improves the 632 continuation."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_target_choice import arm as prior
from tune_b15 import Sweep


def arm(
    k=1,
    mode=1,
    win=85,
    high=165,
    loss=300,
    cost=25,
    draw=0,
    big=120,
    risk=0,
    heavy=0,
    margin=0,
    need=0,
    cap=0,
    shape=0,
):
    return (
        [
            6,
            mode,
            win,
            high,
            loss,
            cost,
            draw,
            big,
            risk,
            heavy,
            margin,
            need,
            cap,
            shape,
        ]
        + [0] * 9
        + [671 + k]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(mode=0)
    Sweep(binary, root / "duel-parity", workers=4).run(
        "cs", 182839900, 24, [prior(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(0),
        arm(1),
        arm(2),
        arm(1, 2),
        arm(1, 3),
        arm(1, 1, 0, 0, 0, 0, 0, 0),
        arm(1, 1, 120, 340, 370, 30, 30, 250, 75, 185, 3, 0, 12, 90),
        arm(2, 1, 160, 450, 330, 40, 50, 150, 75, 190, 2, 5, 8, 125),
        arm(1, 4, need=25, cap=6),
    ]
    evaluate(binary, root / "duel-test", "cs", 182840000, 4096, items, workers=4)

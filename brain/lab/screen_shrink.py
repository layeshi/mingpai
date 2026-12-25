"""Measure calibrated pairwise margins with optional nonlinear and safety corrections."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_contrast import arm as comparison
from screen_contrast import parent
from tune_b15 import Sweep


def arm(
    model=2,
    mix=0,
    mode=1,
    win=120,
    high=245,
    loss=380,
    cost=35,
    draw=0,
    big=125,
    risk=65,
    heavy=160,
    margin=3,
    prior=30,
    cap=10,
    known=0,
):
    w = comparison(
        mode, win, high, loss, cost, draw, big, risk, heavy, margin, prior, cap, known
    )
    w[16] = mix
    w[23] = 772 + model
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(mode=0)
    Sweep(binary, root / "shrink-parity", workers=4).run(
        "cs", 183199900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(0),
        arm(1),
        arm(2),
        arm(2, 20),
        arm(2, 45),
        arm(mode=2),
        arm(mode=3),
        arm(2, 10, 1, 100, 380, 380, 20, 20, 230, 100, 180, 6, 40, 9),
        arm(1, 15, 1, 160, 250, 460, 40, 20, 150, 130, 220, 8, 65, 6, 1),
        arm(1, 0, 1, 110, 255, 410, 20, 25, 210, 80, 150, 1, 15, 8, 1),
    ]
    evaluate(binary, root / "shrink-test", "cs", 183200000, 4096, items, workers=4)

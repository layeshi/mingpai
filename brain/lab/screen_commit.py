"""Gate repeated flush attempts on the predicted difference in complete games."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_mates import arm as prior
from tune_b15 import Sweep


def arm(
    k=1,
    mode=1,
    win=110,
    high=170,
    loss=400,
    cost=35,
    draw=0,
    big=130,
    risk=0,
    heavy=0,
    margin=0,
    cap=0,
    cards=0,
):
    return (
        [6, mode, win, high, loss, cost, draw, big, risk, heavy, margin, cap, cards]
        + [0] * 10
        + [695 + k]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(mode=0)
    Sweep(binary, root / "commit-parity", workers=4).run(
        "cs",
        182919900,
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
        arm(1, 1, 0, 0, 0, 0, 0, 0),
        arm(1, 1, 200, 320, 450, 40, 0, 150, 100, 300, 5, 10, 8),
        arm(2, 1, 85, 400, 350, 30, 10, 150, 60, 170, 0, 8),
        arm(2, 1, 200, 200, 500, 25, 0, 180, 150, 240, 8, 6, 9),
    ]
    evaluate(binary, root / "commit-test", "cs", 182920000, 4096, items, workers=4)

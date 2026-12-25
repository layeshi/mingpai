"""Isolate the missed post-claim stage and test fitting separate chow and pung policies."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_mates import arm as prior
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
    cap=0,
    blend=0,
):
    return (
        [6, mode, win, high, loss, cost, draw, big, risk, heavy, margin, cap, blend]
        + [0] * 10
        + [721 + k]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(mode=0)
    Sweep(binary, root / "post-parity", workers=4).run(
        "cs",
        182999900,
        24,
        [prior(3, 100, 600), anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        arm(mode=4),
        arm(0),
        arm(1),
        arm(2),
        arm(1, 2),
        arm(1, 3),
        arm(1, 1, 0, 0, 0, 0, 0, 0),
        arm(1, 1, 90, 290, 330, 45, 30, 250, 50, 100, 2, 8, 50),
        arm(2, 1, 130, 400, 405, 25, 5, 200, 80, 200, 1, 12, 115),
    ]
    evaluate(binary, root / "post-test", "cs", 183000000, 4096, items, workers=4)

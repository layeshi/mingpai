"""Test taking a legal meld against preserving the next draw in Changsha."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_target_choice import arm as prior
from tune_b15 import Sweep


def arm(
    k=1,
    mode=1,
    win=90,
    high=175,
    loss=300,
    cost=20,
    draw=0,
    big=0,
    risk=0,
    heavy=0,
    margin=0,
    chi=0,
    pung=0,
):
    return (
        [6, mode, win, high, loss, cost, draw, big, risk, heavy, margin, chi, pung]
        + [0] * 10
        + [651 + k]
    )


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    anchor = arm(mode=0)
    Sweep(binary, root / "claim-value-parity", workers=4).run(
        "cs", 182759900, 24, [prior(), anchor], "same", compare=True, identical=(0, 1)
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
        arm(1, 1, 125, 260, 340, 30, 45, 150, 30, 90, 8),
        arm(2, 1, 185, 340, 300, 30, 20, 70, 35, 75, 4, -3, 7),
    ]
    evaluate(binary, root / "claim-value-test", "cs", 182760000, 4096, items, workers=4)

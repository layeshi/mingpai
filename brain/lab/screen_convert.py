"""Rebalance mid-game win preferences with the separately estimated cost of passing."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_retain import retain


def policy(mix, high, risk, first, mid, bonus, shape=106, guard=0, check=25):
    w = retain(mix, high, risk, first, mid, 150, shape, bonus, 85, check)
    w[18] = guard
    return w


if __name__ == "__main__":
    items = [
        retain(100, 380, 470, 65, 65, 125, 106, 30, 85, 20),
        policy(100, 325, 580, 100, 60, 35),
        policy(100, 315, 650, 110, 65, 50),
        policy(85, 370, 680, 120, 75, 48, 109),
        policy(70, 350, 600, 120, 65, 45, 109, 15),
        policy(85, 270, 535, 100, 65, 38, 109),
        policy(100, 290, 630, 150, 75, 55, 106, 20),
        policy(75, 340, 680, 130, 65, 50, 0),
        policy(65, 370, 660, 150, 85, 62, 106, 15, 40),
        policy(100, 320, 640, 110, 65, 40, 106, 32, 40),
        policy(90, 410, 750, 175, 85, 65, 0, 22, 35),
        policy(85, 325, 560, 125, 80, 56, 109, 8, 32),
    ]
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/convert-test"),
        "sc",
        182480000,
        32768,
        items,
        workers=4,
    )

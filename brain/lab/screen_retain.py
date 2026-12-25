"""Combine Sichuan waiting costs with the value of converting small wins."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_sc_margin import select
from tune_b15 import Sweep


def retain(
    mix, high, risk, first, mid, win=100, shape=106, bonus=0, protect=0, check=0
):
    w = select(1, win, high, risk, shape, first)
    w[5] = 5402
    w[13] = mix
    w[15] = protect
    w[20] = check
    w[22:] = [bonus, mid]
    return w


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    anchor = select(1, 100, 120, 600)
    Sweep(binary, root / "retain-parity", workers=4).run(
        "sc",
        182449900,
        24,
        [anchor, retain(0, 120, 600, 0, 0)],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        retain(100, 120, 600, 0, 0),
        retain(100, 430, 550, 45, 35),
        retain(70, 550, 560, 65, 45),
        retain(100, 660, 620, 70, 75),
        retain(60, 750, 675, 85, 75, 135, 0, 30),
        retain(100, 380, 470, 65, 65, 125, 106, 30, 85, 20),
        retain(85, 550, 570, 95, 100, 125, 106, 24),
        retain(50, 550, 580, 95, 85, 98, 0, 27),
        retain(70, 350, 420, 80, 55, 100, 109, 15, 130, 20),
        retain(0, 650, 615, 80, 85, 110, 0, 25),
        retain(100, 800, 675, 105, 125, 150, 106, 40),
    ]
    evaluate(binary, root / "retain-test", "sc", 182450000, 24576, items, workers=4)

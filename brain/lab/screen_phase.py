"""Separate the risk of a first payment from the cost of a further payment."""

import sys
from pathlib import Path

from screen_closing import arm
from screen_combined import evaluate
from tune_b15 import Sweep


def phase(k, share=100, paid=1, win=1, risk=0, shape=0, earlier=0):
    w = arm(k, share)
    w[14:16] = [paid, win]
    w[17:20] = [risk, shape, earlier]
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    parity = Sweep(binary, root / "phase-parity")
    parity.run(
        "sc", 182239900, 24, [arm(0), phase(0)], "same", compare=True, identical=(0, 1)
    )
    items = [
        arm(0, 0),
        arm(0),
        phase(2),
        phase(4),
        phase(5),
        phase(2, 90, 1, 3, 0, 106),
        phase(4, 85, 1, 3, 0, 106, 100),
        phase(2, 100, 1, 1, 15, 0, 80),
        phase(4, 90, 1, 1, 15, 0, 65),
        phase(5, 110, 1, 1, 30, 0, 80),
        phase(2, 95, 1, 3, 25, 0, 30),
    ]
    evaluate(binary, root / "phase-test", "sc", 182240000, 24576, items, workers=4)

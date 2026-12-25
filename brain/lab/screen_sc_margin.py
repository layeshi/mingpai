"""Measure risk aversion when waiting for a more valuable win."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_sc_accept import arm


def select(k, win, high, risk, shape=106, first=0, forecast=0):
    w = arm(k, 1, win, high, risk, 30, shape=shape)
    w[17:19] = [first, forecast]
    return w


def candidates():
    return [
        arm(0, 0),
        select(1, 100, 140, 280),
        select(1, 100, 110, 450),
        select(1, 100, 120, 600),
        select(2, 100, 120, 600),
        select(1, 180, 130, 750),
        select(2, 140, 145, 480, 109),
        select(1, 100, 125, 450, 106, 35),
        select(1, 120, 130, 530, 106, 25, 15),
        select(2, 105, 125, 520, 0, 85),
        select(1, 105, 150, 420, 109, 25, 10),
        select(0, 125, 155, 450, 106, 30, 15),
    ]


if __name__ == "__main__":
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/sc-margin-test"),
        "sc",
        182410000,
        32768,
        candidates(),
        workers=4,
    )

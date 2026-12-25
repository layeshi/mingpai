"""Test whether 258 retention helps all-pung hands, with and without a defense adjustment."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_mates import arm as prior
from tune_b15 import Sweep


def arm(keep=0, trip=0, peng=0, protect=0, pairs=3, draw=100, triple=600, cap=0):
    w = prior(pairs, draw, triple)
    w[9:20] = [
        keep,
        trip,
        30 * protect,
        30 * protect,
        100 * protect,
        10 * protect,
        0,
        40 * protect,
        100 * protect,
        peng,
        cap,
    ]
    w[23] = 698
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm()
    Sweep(binary, root / "eyes-parity", workers=4).run(
        "cs",
        182939900,
        24,
        [prior(3, 100, 600), anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        arm(5),
        arm(-5),
        arm(0, 180),
        arm(peng=8),
        arm(peng=-8),
        arm(protect=1),
        arm(4, 120, 5, 1, 2, 80, 400, 8),
        arm(-4, -90, -5, 1, 2, 100, 300, 8),
        arm(3, 60, 0, 1, 3, 100, 600, 10),
        arm(0, 0, 0, 1, 2, 100, 300, 6),
        arm(0, 0, 0, 2, 3, 120, 400, 5),
    ]
    evaluate(binary, root / "eyes-test", "cs", 182940000, 4096, items, workers=4)

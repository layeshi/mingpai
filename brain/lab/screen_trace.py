"""Adjust only the disagreement between the old and new discard risk estimates."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_mates import arm as prior
from tune_b15 import Sweep


def arm(mode=2, hit=400, high=580, scope=0, defense=0, big=0):
    w = prior(3, 100, 600)
    w[12] = big
    w[13] = defense
    w[20:] = [hit, high, scope, 731 + mode]
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(hit=0, high=0)
    Sweep(binary, root / "trace-parity", workers=4).run(
        "cs",
        183019900,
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
        arm(2, 250, 400, 1),
        arm(2, 550, 850, 1, 60, 100),
        arm(2, 650, 900, 2),
        arm(2, 650, 900, 3),
        arm(2, 0, 1050),
        arm(2, 800, 600, 0, 70, 150),
        arm(2, 350, 520, 0, -60, 140),
    ]
    evaluate(binary, root / "trace-test", "cs", 183020000, 4096, items, workers=4)

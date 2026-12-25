"""Score legal alternatives by reachable large-hand patterns."""

import sys
from pathlib import Path

from screen_accept import arm as accept
from screen_combined import evaluate
from tune_b15 import Sweep


def arm(pung=0, flush=0, pairs=0, scale=75, wide=0, cost=0, wait=0, risk=0, high=0):
    return (
        [6, pung, flush, pairs, scale, wide, cost, wait, risk, high] + [0] * 13 + [591]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm()
    Sweep(binary, root / "targets-parity", workers=4).run(
        "cs",
        182539900,
        24,
        [accept(0, 0), anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        arm(50),
        arm(0, 50),
        arm(0, 0, 70),
        arm(35, 30, 50),
        arm(90, 70, 100, 100),
        arm(35, 30, 50, 85, 1, 12),
        arm(20, 25, 40, 80, 0, 0, 1, 80, 90),
        arm(-25, -25, -25),
        arm(65, 25, 50, 68, 0, 0, 1, 170, 250),
    ]
    evaluate(binary, root / "targets-test", "cs", 182540000, 4096, items, workers=4)

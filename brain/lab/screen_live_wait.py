"""Compare live Changsha waits, independently and coupled to the accept model."""

import sys
from pathlib import Path

from screen_accept import arm as accept
from screen_combined import evaluate
from tune_b15 import Sweep


def arm(k, mode=1, win=70, high=160, loss=250, cost=15, margin=0, wait=0, extra=0):
    return [6, mode, win, high, loss, cost, margin, wait, extra] + [0] * 14 + [581 + k]


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0, 0)
    for i, (old, new) in enumerate(
        [(accept(0, 0), anchor), (accept(1, 1, 0, 0, 0, 0, 12), arm(0, 0, wait=1))]
    ):
        Sweep(binary, root / f"live-wait-parity-{i}", workers=4).run(
            "cs",
            182519850 + 40 * i,
            24,
            [old, new],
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
        arm(1, 1, 0, 0, 0, 0),
        arm(1, margin=6, wait=1),
        arm(2, 1, 130, 230, 480, 25, 2, 1, 120),
    ]
    evaluate(binary, root / "live-wait-test", "cs", 182520000, 4096, items, workers=4)

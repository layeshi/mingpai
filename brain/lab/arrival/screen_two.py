"""Audit early two-tile continuation before the first live wait."""

import sys
from pathlib import Path

from screen import Sweep, evaluate, parent


def arm(
    mode=1, win=100, big=300, loss=400, cost=40, draw=0, high=100, threshold=5, cap=0
):
    return (
        [6, mode, win, big, loss, cost, draw, high, threshold, cap] + [0] * 13 + [799]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0)
    Sweep(binary, root / "prewait-parity", workers=4).run(
        "cs", 183629900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(2),
        arm(3),
        arm(1, 0, 0, 0, 0, 0, 0, 5),
        arm(high=250, big=500, cap=8),
        arm(1, 130, 470, 610, 80, 0, 140, 10, 5),
        arm(3, threshold=0, cap=5),
    ]
    evaluate(binary, root / "prewait-test", "cs", 183630000, 4096, items, workers=6)

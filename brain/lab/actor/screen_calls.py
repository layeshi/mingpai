"""Replicate the pass-to-call observation on whole games and new walls."""

import sys
from pathlib import Path

from screen_transition import Sweep, arm, evaluate, parent


def call(mode=4, keep=10, win=0, high=0, loss=0, cost=0):
    return arm(mode, win, high, loss, cost, 0, 0, 0, keep)


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = call(mode=0)
    Sweep(binary, root / "td-calls-parity", workers=4).run(
        "cs", 183519900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        call(),
        call(5),
        call(6),
        call(5, 0),
        call(4, 5, 100, 280, 400, 40),
        call(5, 5, 100, 350, 500, 40),
        call(4, 10, 80, 450, 620, 60),
    ]
    evaluate(binary, root / "td-calls-test", "cs", 183520000, 8192, items, workers=6)

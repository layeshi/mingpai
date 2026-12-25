"""Estimate competing waits only on already-ready choices."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_combined import evaluate
from screen_contrast import parent
from tune_b15 import Sweep


def arm(
    mode=1,
    win=100,
    big=300,
    loss=400,
    cost=40,
    draw=0,
    high=100,
    threshold=20,
    late=0,
    cap=0,
):
    return (
        [6, mode, win, big, loss, cost, draw, high, threshold, late, cap]
        + [0] * 12
        + [798]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0)
    Sweep(binary, root / "arrival-parity", workers=4).run(
        "cs", 183609900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(2),
        arm(3),
        arm(threshold=0),
        arm(2, big=550, loss=600, cap=15),
        arm(loss=700, cost=100, threshold=8, late=20, cap=8),
        arm(1, 0, 0, 0, 0, 0, 0, 10),
    ]
    evaluate(binary, root / "arrival-test", "cs", 183610000, 4096, items, workers=6)

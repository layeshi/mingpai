"""Evaluate the paired network across early and late discards on complete games."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_paths import arm as previous
from tune_b15 import Sweep


def parent():
    return previous(1, 1, 168, 274, 458, 38, -3, 107, -6, 117, -4, 10, 12)


def arm(
    mode=1,
    win=110,
    high=250,
    loss=380,
    cost=35,
    draw=0,
    big=125,
    risk=40,
    heavy=110,
    margin=4,
    prior=20,
    cap=0,
    known=0,
    left=0,
    other=0,
):
    return (
        [
            6,
            mode,
            win,
            high,
            loss,
            cost,
            draw,
            big,
            risk,
            heavy,
            margin,
            prior,
            cap,
            known,
            left,
            other,
        ]
        + [0] * 7
        + [771]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0)
    Sweep(binary, root / "contrast-parity", workers=4).run(
        "cs", 183179900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(2),
        arm(3),
        arm(4),
        arm(5),
        arm(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        arm(1, 180, 380, 450, 40, 25, 220, 100, 240, 8, 60, 9),
        arm(1, 75, 250, 360, 35, 20, 120, 65, 200, 5, 90, 10, 1),
        arm(1, 170, 400, 380, 40, 0, 220, 100, 240, 12, 30, 8, 0, 20, 60),
        arm(2, 100, 450, 430, 50, 25, 230, 145, 280, 7, 45, 7),
        arm(3, 150, 240, 500, 50, 50, 140, 130, 300, 6, 50, 8),
    ]
    evaluate(binary, root / "contrast-test", "cs", 183180000, 4096, items, workers=4)

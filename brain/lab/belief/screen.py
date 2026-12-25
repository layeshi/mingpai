"""Paired rollouts at close decisions only, using public inferences and an independent synthetic game."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_combined import evaluate
from tune_b15 import Sweep


def arm(
    wide=True,
    active=1,
    win=100,
    big=300,
    loss=400,
    cost=40,
    draw=0,
    heavy=80,
    threshold=30,
    prior=60,
    safe=0,
    positive=0,
    margin=0,
):
    return (
        [
            6,
            active,
            win,
            big,
            loss,
            cost,
            draw,
            heavy,
            threshold,
            prior,
            safe,
            positive,
            margin,
        ]
        + [0] * 10
        + [792 if wide else 791]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(False, 0)
    Sweep(binary, root / "belief-parity", workers=4).run(
        "cs",
        183459900,
        24,
        [[0] * 23 + [785], anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        arm(False),
        arm(),
        arm(threshold=0, prior=15),
        arm(safe=1),
        arm(positive=1),
        arm(True, 1, 130, 480, 550, 60, 10, 250, 20, 35, 1, 0, 90),
        arm(True, 1, 60, 560, 390, 30, 0, 250, 5, 15, 0, 1),
    ]
    evaluate(binary, root / "belief-test", "cs", 183460000, 4096, items, workers=6)

"""Compare one-step, repeat and jointly favorable continuation values."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_combined import evaluate
from screen_contrast import parent
from tune_b15 import Sweep


def arm(
    mode=1,
    win=100,
    high=300,
    loss=430,
    cost=40,
    draw=0,
    big=120,
    margin=0,
    risk=0,
    no_pairs=0,
):
    return (
        [6, mode, win, high, loss, cost, draw, big, margin, risk, no_pairs]
        + [0] * 12
        + [797]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0)
    Sweep(binary, root / "cs-retain-fresh-parity", workers=4).run(
        "cs", 183589900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(2),
        arm(3),
        arm(4),
        arm(2, high=450, loss=600, risk=10),
        arm(3, margin=10, no_pairs=1),
        arm(1, 0, 0, 0, 0, 0, 0, 5),
    ]
    evaluate(binary, root / "cs-retain-fresh-test", "cs", 183590000, 4096, items, workers=6)

"""Compare frozen singleton value heads on full rules with all four rotations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_combined import evaluate
from screen_contrast import parent
from tune_b15 import Sweep


def arm(
    groups=3,
    win=100,
    big=300,
    loss=400,
    cost=40,
    selfdraw=0,
    large=100,
    prior=4,
    keep=10,
    mate=0,
    later=0,
):
    return (
        [6, groups, win, big, loss, cost, selfdraw, large, prior, keep, mate, later]
        + [0] * 11
        + [803]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = arm(0)
    Sweep(binary, root / "singles-parity", workers=4).run(
        "cs", 183709900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        arm(),
        arm(4),
        arm(3, 0, 0, 0, 0, 0, 0, 0, 5),
        arm(prior=0, keep=0),
        arm(3, 110, 460, 560, 65, 20, 180, 5, 20),
        arm(mate=180, later=400),
        arm(4, mate=250, later=650),
    ]
    evaluate(binary, root / "singles-test", "cs", 183710000, 4096, items, workers=6)

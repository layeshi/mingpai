"""Replace estimates in the full policy and compare against both fixed reference versions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from screen_combined import evaluate
from screen_contrast import parent
from tune_b15 import Sweep


def arm(active=1, risk=0, stock=0, release=0, loss=400, big=280, keep=10):
    return (
        [6, active, 100, big, loss, 40, 0, 100, 4, keep, risk, stock, release]
        + [0] * 10
        + [801]
    )


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    fresh = len(sys.argv) == 3 and sys.argv[2] == "--fresh"
    offset = 20000 if fresh else 0
    tag = "table-fresh" if fresh else "table"
    anchor = arm(0)
    original = arm()
    previous = original.copy()
    previous[23] = 794
    Sweep(binary, root / f"{tag}-parity", workers=4).run(
        "cs",
        183649800 + offset,
        24,
        [parent(), anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    Sweep(binary, root / f"{tag}-prior", workers=4).run(
        "cs",
        183649900 + offset,
        24,
        [previous, original],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        original,
        arm(risk=100),
        arm(stock=100),
        arm(release=100),
        arm(1, 50, 50, 50),
        arm(1, 100, 100, 100),
        arm(1, 100, 100, 60, 550, 385, 16),
    ]
    evaluate(
        binary, root / f"{tag}-test", "cs", 183650000 + offset, 4096, items, workers=6
    )

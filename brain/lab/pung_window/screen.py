"""Retest the ordered opportunity signal under the original game and payments."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate, parent


def option(mode=1, loss=0, self_draw=0, early=0, risk=0, margin=0):
    w = arm(mode)
    w[10:15] = [loss, self_draw, early, risk, margin]
    w[23] = 806
    return w


def designs():
    return [
        option(0),
        option(),
        option(1, 300),
        option(1, 600, 600, 200),
        option(1, 425, 750, 150, 8),
        option(2, 325, 300, 100, 10, 15),
        option(3, 700, 650, 175, 10, 20),
        option(2, 750, 850, 250, 7, 50),
    ]


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    items = designs()
    for i, (label, base) in enumerate([("parity", parent()), ("prior", arm())]):
        Sweep(binary, root / ("window-" + label), workers=4).run(
            "cs",
            183769800 + i * 100,
            24,
            [base, items[i]],
            "same",
            compare=True,
            identical=(0, 1),
        )
    evaluate(binary, root / "window-test", "cs", 183770000, 4096, items, workers=6)

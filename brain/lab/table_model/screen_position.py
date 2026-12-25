"""Contrast seat-specific and state-specific effects under unmodified opponents."""

import sys
from pathlib import Path

from screen import Sweep, arm, evaluate, parent


def option(scale=0, seat=0, center=0, active=1, loss=400, big=280, keep=10):
    w = arm(active, scale, seat, center, loss, big, keep)
    w[23] = 802
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = option(active=0)
    base = option()
    prior = base.copy()
    prior[23] = 794
    Sweep(binary, root / "position-parity", workers=4).run(
        "cs", 183689800, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    Sweep(binary, root / "position-prior", workers=4).run(
        "cs", 183689900, 24, [prior, base], "same", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        base,
        option(100),
        option(100, 1),
        option(100, 0, 1),
        option(100, 1, 1),
        option(45),
        option(65, loss=530, big=390, keep=18),
    ]
    evaluate(binary, root / "position-test", "cs", 183690000, 4096, items, workers=6)

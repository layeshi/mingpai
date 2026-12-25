"""Compare paired targets with and without conditional draw adjustments."""

import sys
from pathlib import Path

from screen_transition import Sweep, arm, evaluate, parent


def option(version, **kwargs):
    w = arm(**kwargs)
    w[23] = version
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = option(796, mode=0)
    Sweep(binary, root / "release-parity", workers=4).run(
        "cs", 183549900, 24, [parent(), anchor], "same", compare=True, identical=(0, 1)
    )
    focus = {"win": 110, "high": 450, "loss": 520, "cost": 50, "prior": 5, "keep": 18}
    items = [
        anchor,
        option(794),
        option(795),
        option(796),
        option(795, **focus),
        option(796, **focus),
        option(796, keep=25),
        option(796, mode=2, **focus),
    ]
    evaluate(binary, root / "release-test", "cs", 183550000, 4096, items, workers=6)

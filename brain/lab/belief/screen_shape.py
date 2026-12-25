"""Compare shape-conditioned sampling against the public marginal distribution."""

import sys
from pathlib import Path

from screen import Sweep, arm, evaluate


def shaped(**kwargs):
    w = arm(**kwargs)
    w[23] = 793
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    anchor = shaped(active=0)
    Sweep(binary, root / "shape-parity", workers=4).run(
        "cs",
        183479900,
        24,
        [[0] * 23 + [785], anchor],
        "same",
        compare=True,
        identical=(0, 1),
    )
    items = [
        anchor,
        arm(),
        shaped(),
        shaped(threshold=0, prior=15),
        shaped(safe=1),
        shaped(positive=1),
        shaped(
            win=130,
            big=480,
            loss=550,
            cost=60,
            draw=10,
            heavy=250,
            threshold=20,
            prior=35,
            safe=1,
            margin=90,
        ),
        shaped(
            win=60,
            big=560,
            loss=390,
            cost=30,
            heavy=250,
            threshold=5,
            prior=15,
            positive=1,
        ),
    ]
    evaluate(binary, root / "shape-test", "cs", 183480000, 4096, items, workers=6)

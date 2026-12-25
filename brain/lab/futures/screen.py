"""Compare matching single and averaged settlement policies against their fixed parents."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate, parent


def model(version, **kwargs):
    w = arm(**kwargs)
    w[23] = version
    return w


def designs():
    aggression = {
        "win": 100,
        "high": 475,
        "loss": 525,
        "cost": 55,
        "draw": 42,
        "big": 190,
        "prior": 5,
        "keep": 14,
    }
    return [
        model(805, mode=0),
        arm(),
        model(804),
        model(805),
        model(804, **aggression),
        model(805, **aggression),
        model(805, mode=2),
        model(805, mode=3),
    ]


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    items = designs()
    Sweep(binary, root / "futures-parity", workers=4).run(
        "cs",
        183749900,
        24,
        [parent(), items[0]],
        "same",
        compare=True,
        identical=(0, 1),
    )
    evaluate(binary, root / "futures-test", "cs", 183750000, 4096, items, workers=6)

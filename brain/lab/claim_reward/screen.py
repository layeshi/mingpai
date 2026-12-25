"""Test the high-claim table against 762, 794 and the identical opening policy."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate, parent


def designs():
    return [[6, j] + [0] * 21 + [816] for j in range(4)]


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    items = designs()
    fixed = [6, 3] + [0] * 21 + [815]
    for i, (name, origin) in enumerate(
        [("parity", parent()), ("prior", arm()), ("opening", fixed)]
    ):
        Sweep(binary, root / ("claim-reward-" + name), workers=4).run(
            "cs",
            184179600 + i * 100,
            24,
            [origin, items[i]],
            "same",
            compare=True,
            identical=(0, 1),
        )
    evaluate(
        binary, root / "claim-reward-test", "cs", 184180000, 16384, items, workers=8
    )

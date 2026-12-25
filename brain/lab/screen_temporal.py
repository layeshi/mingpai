"""Check the value of a Changsha action against successor and terminal models."""

from pathlib import Path
import sys
from screen_combined import evaluate
from screen_experts import mix
from tune_b15 import Sweep


def option(k, share=100, win=60, high=185, loss=215):
    w = mix(1, share, win, high, loss)
    w[23] = 450 + k
    return w


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    parity = Sweep(binary, root / "temporal-parity")
    parity.run(
        "cs",
        181349900,
        24,
        [mix(1), option(1, 0)],
        "equivalent",
        compare=True,
        identical=(0, 1),
    )
    arms = [
        mix(1),
        *[option(i) for i in range(1, 7)],
        option(1, 50, 95, 290, 305),
        option(2, 50, 90, 265, 300),
        option(4, 60, 75, 310, 255),
    ]
    evaluate(binary, root / "temporal-test", "cs", 181350000, 4096, arms)

"""Measure whether the corrections generalize beyond the training contrasts."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_experts import mix
from tune_b15 import Sweep


def arm(k, share=100, high=180, risk=220):
    w = mix(1, 100, 55, high, risk)
    w[21:23] = [k, share]
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    probe = Sweep(binary, root / "selective-parity")
    probe.run(
        "cs",
        181969900,
        24,
        [mix(1), arm(1, 0)],
        "equal",
        compare=True,
        identical=(0, 1),
    )
    items = [
        mix(1),
        *[arm(i) for i in range(1, 7)],
        arm(3, 70, 255, 285),
        arm(5, 80, 280, 305),
        arm(6, 80, 275, 265),
    ]
    evaluate(binary, root / "selective-test", "cs", 181970000, 4096, items, workers=4)

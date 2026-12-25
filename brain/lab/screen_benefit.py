"""Compare learned utility weights directly, plus controlled shifts in risk and large hands."""

import sys
from pathlib import Path
from screen_combined import evaluate
from screen_experts import mix


def arm(k, share=100, risk=0, high=0):
    w = mix(1)
    w[1] = share
    w[10] = high
    w[11] = risk
    w[23] = 480 + k
    return w


if __name__ == "__main__":
    items = [
        mix(1),
        *[arm(k) for k in range(1, 7)],
        arm(2, 70, 110, 45),
        arm(4, 80, 160, 80),
        arm(6, 90, 185, 110),
    ]
    evaluate(
        Path(sys.argv[1]), Path("build/b15/benefit-test"), "cs", 181430000, 4096, items
    )

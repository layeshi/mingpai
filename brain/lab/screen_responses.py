"""Evaluate the separately trained call scores on whole games."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_experts import mix


def arm(play, call, share=100, risk=0):
    w = mix(1)
    w[17:21] = [risk, play, call, share]
    return w


if __name__ == "__main__":
    items = [
        mix(1),
        *[arm(0, k) for k in range(1, 7)],
        arm(2, 3),
        arm(4, 5),
        arm(6, 6),
        arm(6, 5, 70, 526),
        arm(0, 5, 125, 523),
    ]
    evaluate(
        Path(sys.argv[1]),
        Path("build/b15/responses-test"),
        "cs",
        181550000,
        4096,
        items,
        workers=4,
    )

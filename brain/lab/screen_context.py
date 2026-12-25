"""Compare contextual Sichuan scoring and alternative Changsha lookahead estimators."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_experts import mix
from screen_width import arm
from tune_condition import reference


def contextual(k, share=100, risk=0, danger=0, high=0, win=0, cost=0):
    w = reference()[:5] + [4901 + k] + [0] * 18
    w[8:12] = [win, high, risk, cost]
    w[16] = danger
    w[22] = share
    return w


if __name__ == "__main__":
    rule = sys.argv[2]
    assert rule in ("cs", "sc")
    if rule == "sc":
        first, count = 180760000, 12288
        items = [
            reference(),
            *[contextual(i) for i in range(6)],
            contextual(1, 90, 35, 35, 5, 12, 5),
            contextual(3, 100, 16, 24, 22, 5, 3),
            contextual(5, 85, 30, 38, 10, 10, 10),
        ]
    else:
        first, count = 181470000, 4096
        items = [mix(1)]
        for code in [501, 502, 503, 604, 605]:
            w = arm(False, 6)
            w[21] = code
            items.append(w)
    evaluate(
        Path(sys.argv[1]), Path("build/b15/context-" + rule), rule, first, count, items
    )

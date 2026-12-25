"""Compare shortlist breadth and the assumed discard on a successful call."""

import sys
from pathlib import Path
from screen_combined import evaluate
from screen_experts import mix
from tune_b15 import Sweep
from tune_condition import reference


def arm(sc, n, follow=0, all_options=False, penalty=0, high=0, caution=0):
    w = [0] * 24
    if sc:
        w[:6] = [100, 100, 70, 350, 160, 4800]
        w[6] = n
    else:
        w[0] = n
        w[23] = 491
    w[10:12] = [high, caution]
    w[18:21] = [penalty, int(all_options), follow]
    return w


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    rule = sys.argv[2]
    sc = rule == "sc"
    assert rule in ["sc", "cs"]
    first, count = (180740000, 8192) if sc else (181450000, 4096)
    root = Path("build/b15")
    base = reference() if sc else mix(1)
    n = 5 if sc else 6
    items = [
        arm(sc, n),
        arm(sc, 3),
        arm(sc, 9),
        arm(sc, n, 12),
        arm(sc, n, 1000),
        arm(sc, 9, 16),
    ]
    if sc:
        items.extend(
            [
                arm(True, 9, 0, high=18, caution=25),
                arm(True, 12, 14, high=12, caution=35),
            ]
        )
    else:
        items.extend(
            [
                arm(False, 6, 0, True),
                arm(False, 9, 15, True, 6),
                arm(False, 9, 0, True, 5, 55, 100),
            ]
        )
    parity = Sweep(binary, root / ("width-parity-" + rule))
    parity.run(
        rule,
        first - 100,
        24,
        [base, items[0]],
        "unchanged",
        compare=True,
        identical=(0, 1),
    )
    evaluate(binary, root / ("width-" + rule), rule, first, count, items)

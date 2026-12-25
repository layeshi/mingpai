"""Check separate win, self-draw and loss classes, with narrow and wider choice sets."""

import sys
from pathlib import Path
from screen_combined import evaluate
from screen_experts import mix
from tune_b15 import Sweep


def payout(wide, share, win=65, high=205, risk=230):
    w = mix(1, share, win, high, risk)
    w[23] = 461 + int(wide)
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    baseline = mix(1)
    check = Sweep(binary, root / "results-parity")
    check.run(
        "cs",
        181369900,
        24,
        [baseline, payout(False, 0)],
        "unchanged",
        compare=True,
        identical=(0, 1),
    )
    arms = [
        baseline,
        payout(False, 100),
        payout(False, 50),
        payout(True, 100),
        payout(True, 50),
        payout(False, 75, 80, 260, 330),
        payout(True, 65, 80, 260, 330),
        payout(False, 85, 40, 100, 120),
    ]
    evaluate(binary, root / "results-test", "cs", 181370000, 4096, arms)

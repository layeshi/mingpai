"""Screen the policy for selectively pursuing high hands against both parent policies."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT
from tune_b15 import Sweep


def arm(k, choose=1, bias=0, high=0, loss=0, cost=0):
    return [6, choose, bias, high, loss, cost] + [0] * 17 + [551 + k]


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    base = json.loads(
        (ROOT / "evidence/b15/opportunity-test/comparison.json").read_text()
    )["items"][3]
    extra = [6, 100, 35, 430, 190, 20, 25, 225, 20] + [0] * 14 + [431]
    probe = Sweep(binary, root / "pursuit-parity")
    probe.run(
        "cs",
        181929850,
        24,
        [base, arm(0, 0)],
        "regular",
        compare=True,
        identical=(0, 1),
    )
    probe.run(
        "cs",
        181929900,
        24,
        [extra, arm(0, -1)],
        "ambitious",
        compare=True,
        identical=(0, 1),
    )
    items = [
        arm(0, 0),
        arm(0, -1),
        *[arm(k) for k in range(6)],
        arm(3, 1, 7, 75, 115, 12),
        arm(5, 1, -8, 120, 90, 35),
    ]
    evaluate(binary, root / "pursuit-test", "cs", 181930000, 4096, items, workers=4)

"""Check the cost of choosing lower-risk actions on independent development deals."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT
from tune_b15 import Sweep


def arm(k, share=100, bias=0, only=0):
    return [4700, 100, 70, 350, 160, 5101 + k, share, bias, only] + [0] * 15


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    old = json.loads(
        (ROOT / "evidence/b15/specialist-test/comparison.json").read_text()
    )["items"][1]
    anchor = arm(0, 0)
    probe = Sweep(binary, root / "safety-parity")
    probe.run(
        "sc", 181999900, 24, [old, anchor], "equivalent", compare=True, identical=(0, 1)
    )
    items = [
        anchor,
        *[arm(k) for k in range(6)],
        arm(4, 85, 0, 1),
        arm(5, 90, 0, 2),
        arm(3, 110, -4),
        arm(5, 110, -4),
    ]
    evaluate(binary, root / "safety-test", "sc", 182000000, 24576, items)

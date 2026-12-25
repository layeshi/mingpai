"""Check a selective defensive switch on the higher-scoring underlying policy."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from screen_safety import arm
from train_regional import ROOT
from tune_b15 import Sweep


def option(k, share=100, bias=0, only=0):
    w = arm(k, share, bias, only)
    w[9] = 1
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    old = json.loads((ROOT / "evidence/b15/open-four-pooled.json").read_text())[
        "weights"
    ]
    anchor = option(0, 0)
    check = Sweep(binary, root / "original-parity")
    check.run("sc", 182059900, 24, [old, anchor], "old", compare=True, identical=(0, 1))
    items = [
        anchor,
        *[option(i) for i in range(6)],
        option(3, 125, -6),
        option(5, 118, -5),
        option(5, 138, -10, 2),
        option(5, 130, -8, 1),
    ]
    evaluate(binary, root / "original-test", "sc", 182060000, 32768, items)

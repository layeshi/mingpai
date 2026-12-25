"""Test a closer comparison of swap candidates with downstream player targets."""

from pathlib import Path
import sys
from screen_combined import evaluate
from train_regional import ROOT
import json
from tune_b15 import Sweep


def gift(code):
    w = json.loads((ROOT / "evidence/b15/settle-sc/recheck.json").read_text())["arms"][
        6
    ]["weights"]
    assert w[0:6] == [100, 100, 70, 350, 160, 4300]
    w[0] = code
    return w


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    parity = Sweep(binary, root / "gift-parity")
    parity.run(
        "sc",
        180579900,
        48,
        [gift(100), gift(6000)],
        "equivalent",
        compare=True,
        identical=(0, 1),
    )
    items = [gift(k) for k in [100, 6035, 6070, 6100, 7050, 7100, 8070, 9070]]
    evaluate(binary, root / "gift-test", "sc", 180580000, 8192, items)

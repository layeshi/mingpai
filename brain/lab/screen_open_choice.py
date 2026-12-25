"""Hold the mid-hand decisions fixed and measure only the change in exchange policy."""

import json
import sys
from pathlib import Path

from screen_combined import evaluate
from train_regional import ROOT
from tune_b15 import Sweep

if __name__ == "__main__":
    folder = ROOT / "evidence/b15" / sys.argv[2]
    control = json.loads((folder / "recheck.json").read_text())["arms"][
        int(sys.argv[3])
    ]["weights"]
    assert control[:5] == [100, 100, 70, 350, 160]
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    parity = Sweep(binary, root / "opening-choice-parity")
    parity.run(
        "sc",
        180819900,
        24,
        [control, [4000, *control[1:]]],
        "equivalent",
        compare=True,
        identical=(0, 1),
    )
    items = [control] + [
        [k, *control[1:]] for k in [4100, 4300, 4500, 4700, 4900, 5100, 4850, 5050]
    ]
    evaluate(binary, root / "opening-choice-test", "sc", 180820000, 12288, items)

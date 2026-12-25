"""Validate the fixed on-policy pass strategy with complete payments."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate

if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    assert json.loads((root / "continue-win/fit.json").read_text())["advance"] == [0]
    items = [[6, k] + [0] * 21 + [807] for k in [0, 1]]
    Sweep(binary, root / "continue-win-parity", workers=4).run(
        "cs", 183829900, 24, [arm(), items[0]], "same", compare=True, identical=(0, 1)
    )
    evaluate(
        binary, root / "continue-win-test", "cs", 183830000, 8192, items, workers=6
    )

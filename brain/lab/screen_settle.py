"""Evaluate the same blends with more emphasis on check payments near exhaustion."""

import sys
import json
from pathlib import Path
from screen_combined import evaluate
from train_regional import ROOT

if __name__ == "__main__":
    source = json.loads(
        (ROOT / "evidence/b15/blend-test-sc/comparison.json").read_text()
    )
    weights = []
    for index in [2, 4]:
        for mode in range(6):
            w = source["items"][index].copy()
            assert w[5] == 4300
            w[5] += mode
            weights.append(w)
    evaluate(
        Path(sys.argv[1]), Path("build/b15/settle-sc"), "sc", 180560000, 8192, weights
    )

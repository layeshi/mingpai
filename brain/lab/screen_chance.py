"""Compare uncorrected and chance-adjusted Sichuan policies on identical deals."""

import sys
from pathlib import Path
from screen_combined import evaluate
from tune_condition import reference

if __name__ == "__main__":
    items = [reference()]
    for i in range(12):
        w = reference()[:5] + [4701 + i] + [0] * 18
        w[22] = 100
        items.append(w)
    evaluate(
        Path(sys.argv[1]), Path("build/b15/chance-test"), "sc", 180720000, 12288, items
    )

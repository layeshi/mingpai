"""Compare joint-response models to the unmodified current policies."""

import sys
from pathlib import Path

from screen_combined import evaluate
from screen_experts import mix
from tune_condition import reference

if __name__ == "__main__":
    rule = sys.argv[2]
    root = Path("build/b15")
    items = []
    if rule == "sc":
        first, n = 180700000, 8192
        for i in range(10):
            w = reference()
            if i:
                w[5] = 4600 + i
            items.append(w)
    elif rule == "cs":
        first, n = 181390000, 4096
        for i in range(10):
            w = mix(1)
            if i:
                w[17] = 500 + i
            items.append(w)
    else:
        raise ValueError(rule)
    evaluate(Path(sys.argv[1]), root / ("joint-test-" + rule), rule, first, n, items)

"""Compare all direct return optimizers with their unchanged anchor."""

import sys
from pathlib import Path
from screen_combined import evaluate
from screen_fast import policy
from screen_policy import case


def arms(rule):
    items = []
    for index in [0, 1, 2, 3, 4, 5, 6]:
        if rule == "sc":
            w = case(max(index, 1), 100 if index else 0)
            w[5] = 4100 + max(index, 1)
            w[8:22] = [0] * 14
        else:
            w = policy(410 + max(index, 1))
            w[1] = 100 if index else 0
        items.append(w)
    return items


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    rule = sys.argv[2]
    if rule == "sc":
        evaluate(binary, root / "direct-sc", rule, 180410000, 8192, arms(rule))
    elif rule == "cs":
        evaluate(binary, root / "direct-cs", rule, 181280000, 3072, arms(rule))
    else:
        raise ValueError(rule)

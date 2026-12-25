"""Change only Sichuan exchange and declaration priorities on the current continuation."""

import json
import sys
from pathlib import Path

import numpy as np
from screen_combined import evaluate


def choose(root):
    options = []
    for name in ("finalists-policy", "direct-sc"):
        folder = root / name
        info = json.loads((folder / "comparison.json").read_text())
        checked = json.loads((folder / "recheck.json").read_text())
        ref = checked["references"]["B14"]
        base = ref["totals"]["net"] / ref["games"]
        for i, (w, row) in enumerate(zip(info["items"], info["rows"])):
            n, win, loss, cost, high = row[:5]
            value = (
                n
                - base
                - 5 * max(0, loss - 0.318)
                - 4 * max(0, 0.252 - high)
                - 2 * max(0, 0.684 - win)
                - 0.5 * max(0, cost - 0.53)
            )
            options.append((value, name, i, w))
    _, name, i, base = max(options)
    print("selected", name, i, base, flush=True)
    items = [base]
    for swap, lack, win, penalty, high in [
        (100, 100, 50, 520, 200),
        (100, 100, 80, 630, 270),
        (100, 100, 100, 450, 270),
        (100, 100, 35, 375, 90),
        (100, 100, 100, 220, 170),
        (75, 100, 70, 460, 170),
        (100, 75, 70, 460, 170),
    ]:
        items.append([swap, lack, win, penalty, high, *base[5:]])
    assert np.asarray(items).shape == (8, 24)
    return items


if __name__ == "__main__":
    root = Path("build/b15")
    items = choose(Path("brain/evidence/b15"))
    evaluate(Path(sys.argv[1]), root / "open-weights", "sc", 180430000, 6144, items)

"""Full game test of the nine conditional suit interventions."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate


def option(mode=0, spec=0):
    return [6, mode, spec] + [0] * 20 + [808]


if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    doc = json.loads((root / "suit-choice/fit.json").read_text())
    assert doc["advance"] == list(range(9))
    items = [option()] + [
        option(doc["held"][i]["mode"] + 1, doc["held"][i]["spec"])
        for i in doc["advance"]
    ]
    assert items[1:] == [option(m, k) for m in [1, 2, 3] for k in range(3)]
    Sweep(binary, root / "suit-choice-parity", workers=4).run(
        "cs", 183849900, 24, [arm(), items[0]], "same", compare=True, identical=(0, 1)
    )
    evaluate(binary, root / "suit-choice-test", "cs", 183850000, 4096, items, workers=6)

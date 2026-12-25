"""Compare two repeated-outcome defense preferences with both fixed policies on the same walls."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from screen_transition import Sweep, arm, evaluate, parent
from train_regional import digest


def designs():
    return [[6, k] + [0] * 21 + [814] for k in (0, 1, 2, 3)]


def qualified(path):
    doc = json.loads((path / "recheck.json").read_text())
    p = doc["arms"][0]["totals"]
    for candidate in doc["arms"][2:]:
        q = candidate["totals"]
        if q["net"] > p["net"] or (
            q["high"] > p["high"] and q["deal_in"] < p["deal_in"]
        ):
            return True
    return False


if __name__ == "__main__":
    root = Path("build/b15")
    binary = Path(sys.argv[1])
    items = designs()
    if len(sys.argv) == 2:
        for i, (label, base) in enumerate([("parity", parent()), ("prior", arm())]):
            Sweep(binary, root / ("replicas-" + label), workers=4).run(
                "cs",
                184059800 + 100 * i,
                24,
                [base, items[i]],
                "same",
                compare=True,
                identical=(0, 1),
            )
        evaluate(
            binary, root / "replicas-test", "cs", 184060000, 8192, items, workers=6
        )
    else:
        path = Path("brain/evidence/b15/replicas-test")
        m = json.loads((path / "comparison.json").read_text())
        assert m["items"] == items and m["binary"] == digest(binary)
        if sys.argv[2:] == ["--eligible"]:
            print(int(qualified(path)))
        else:
            assert sys.argv[2:] == ["--large"] and qualified(path)
            evaluate(
                binary,
                root / "replicas-large",
                "cs",
                184080000,
                16384,
                items,
                workers=6,
            )

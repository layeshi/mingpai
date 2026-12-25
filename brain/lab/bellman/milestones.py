"""Track development progress separately from the unchanged independent acceptance requirements."""

import json
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_regional import save
from verify_balance import gates


def assess(stats):
    references = stats["references"]

    def judge(record):
        formal = gates("cs", dict(references, balance=record))
        assert formal == record["checks"]
        n = record["games"]
        t = record["totals"]
        b = references["B14"]["totals"]["net"]
        assert n == references["B13"]["games"] == references["B14"]["games"] and b > 0
        common = all(formal[k] for k in ["win", "deal_in", "defense"])

        def meets(net, percent, high):
            return (
                common
                and t["net"] >= Fraction(net) * n
                and t["high"] >= Fraction(high) * n
                and 100 * t["net"] >= (100 + percent) * b
            )

        return {
            "index": record["index"],
            "near": meets("1.20", 4, "0.094"),
            "advanced": meets("1.21", 5, "0.095"),
            "formal_measured": all(formal.values()),
        }

    return {"development_only": True, "arms": [judge(s) for s in stats["arms"]]}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    stats = json.loads((folder / "recheck.json").read_text())
    assert stats["development_only"]
    report = assess(stats)
    print(report)
    save(folder / "milestones.json", report)

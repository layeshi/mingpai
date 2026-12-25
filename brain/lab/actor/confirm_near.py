"""Check the fixed 762 milestone on fresh development walls, without tuning."""

import json
import sys
from pathlib import Path
from time import monotonic

from screen_transition import Sweep, arm, evaluate, parent
from train_regional import digest, save

if __name__ == "__main__":
    binary = Path(sys.argv[1])
    root = Path("build/b15")
    evidence = Path("brain/evidence/b15")
    pre = evidence / "distinct-test"
    source = json.loads((pre / "comparison.json").read_text())
    assert source["binary"] == digest(binary) and source["items"][:2] == [
        parent(),
        arm(),
    ]
    assert json.loads((pre / "milestones.json").read_text())["arms"][0]["near"]
    assert sys.argv[2:] in ([], ["--retry"])
    retry = len(sys.argv) > 2
    prefix = "stage-retry" if retry else "stage"
    first = 184360000 if retry else 184300000
    n = 50000
    for p in evidence.glob("*/comparison.json"):
        d = json.loads(p.read_text())
        if p.parent.name == "turn-effects":
            assert set(d) == {"probe", "groups", "columns"}
            continue
        assert d["first"] + d["count"] <= first - 200 or d["first"] >= first + n
    a = [arm(0), arm()]
    lock = evidence / (prefix + "-lock.json")
    if retry:
        old = json.loads((evidence / "stage-lock.json").read_text())
        assert old["binary"] == digest(binary) and old["items"] == a
        assert old["first"] + old["count"] < first - 200
        assert (
            "group timeout"
            in (evidence / "stage-interrupted/stage-test.log").read_text()
        )
    assert not lock.exists()
    save(
        lock,
        {
            "binary": digest(binary),
            "rule": "cs",
            "first": first,
            "count": n,
            "workers": 8,
            "budget": 3600,
            "items": a,
            "target": parent(),
            "index": 0,
            "development_only": True,
            "source": digest(pre / "recheck.json"),
            "lineup": ["base"] * 3,
            "reference": ["B13", "B14"],
            "unit": "wall",
            "seats": 4,
            "plan": digest(evidence / "plan.md"),
        },
    )
    start = monotonic()
    Sweep(binary, root / (prefix + "-parity"), workers=4).run(
        "cs", first - 200, 24, [parent(), a[0]], "same", compare=True, identical=(0, 1)
    )
    assert digest(binary) == source["binary"] and not (root / "stop").exists()
    evaluate(binary, root / (prefix + "-test"), "cs", first, n, a, workers=8)
    assert monotonic() - start < 3600 and digest(binary) == source["binary"]

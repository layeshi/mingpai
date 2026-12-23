import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bank"))
from score import evaluate, score, ROOT


def fails(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("unexpected acceptance")


for cat in json.loads((ROOT / "summary.json").read_text())["counts"]:
    answers = []
    for line in gzip.decompress(
        (ROOT / "validation" / (cat + ".jsonl.gz")).read_bytes()
    ).splitlines():
        row = json.loads(line)
        expected = row["answer"]
        if "before" in expected:
            choice = {k: expected[k]["best"][-1] for k in ("before", "after")}
        elif "loss" in expected:
            choice = expected["best"][-1]
        else:
            choice = expected
        answers.append(json.dumps(dict(id=row["id"], choice=choice)))
    assert score(cat, answers)["meanLoss"] == 0
    fails(lambda: score(cat, answers[:-1]))
    fails(lambda: score(cat, answers + answers[:1]))
assert evaluate(dict(loss={"p1": 0, "w2": 3}, denominator=6), "w2") == 0.5
fails(lambda: evaluate(dict(loss={}, denominator=1), "invalid"))

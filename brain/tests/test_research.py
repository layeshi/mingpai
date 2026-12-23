"""Verify automatic triage, action substitution and input boundaries."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arena"))
import research
from store import Run

binary = Path(sys.argv[1]).resolve()


def rejects(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("expected rejection")


assert len(research.catalog()["trials"]) == 6
rejects(lambda: research.sample("../sealed/rules", 0))
rejects(lambda: research.sample("rules", -1))
assert research.sample("rules", 0)["split"] == "development"
hand = "w1 w2 w3 w4 w5 w6 p5 p5 p7 p8 p9 b4 b5 E".split()
rows = [[], [], [], [], hand]
assert "进张未见 8" in research.analyze(binary, rows)["text"]
rejects(lambda: research.analyze(binary, [["E"] * 4, *rows[1:]]))
with tempfile.TemporaryDirectory() as folder:
    run = Run(Path(folder) / "test", binary, dict(candidate="B11", reference="B10",
                                                  count=6, opponents=["B2"]*3))
    rejects(lambda: research.probe(run, 0))
    run.run()
    data = run.details()
    assert data["state"] == "complete"
    clusters = research.diagnose(run, data)
    cases = [x for g in clusters for x in g["cases"]]
    assert cases and {x["pair"] for x in cases} == {p["pair"] for p in data["pairs"] if p["delta"] < 0}
    for case in cases:
        result = research.probe(run, case["pair"])
        assert result["action"] == case["moves"][1]
        assert result["original"] == data["pairs"][case["pair"]]["scores"][0]
    assert run.details() == data
    print(len(cases), "regressions replayed, original evidence unchanged")

"""Check the post-score, one-click opening review separately from automatic results."""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read, saved
from replay_score import assess_lesson, bag, decisions, match_plays, side
from resume_blind import EVIDENCE, guard, verify


def check(root, manual):
    if read(root / "sealed-predictions.json") != verify(root, guard(root)):
        raise ValueError("自动验收尚未封存")
    data = read(manual)
    record = next(
        g for g in read(root / "results/games.json") if g["clip"] == data["clip"]
    )
    assert record["seed"] == 2950102
    folder = root / "rounds" / data["clip"]
    plan = read(folder / "plan.json")
    events = plan["events"]
    viewer = plan["config"]["seat"]
    missing = next(
        e["code"] for e in events if e["seat"] == viewer and e["action"] == "LACK"
    )
    first = next(e["time"] for e in events if e["action"] == "PLAY")
    assert missing == "W" and first > 134 / 5
    real = decisions(events, viewer, 5)
    want = {t["frame"] for t in real}
    with (folder / "frames.jsonl").open() as f:
        expected = {
            i: bag(
                dict(t, seat=side(t["seat"], viewer)) for t in json.loads(line)["tiles"]
            )
            for i, line in enumerate(f)
            if i in want
        }
    with gzip.open(root / "sealed" / data["clip"] / "v19.books.gz") as f:
        original = json.load(f)["books"]["resume"]["plays"]
    result = {
        "seed": record["seed"],
        "opening": 134,
        "first_action_seconds": first,
        "edits": 1,
    }
    for name in ("before", "after"):
        plays = data[name]
        mapping = match_plays(real, plays)
        assert len(plays) == len(real) == len(mapping) == 4
        if name == "before":
            assert all(
                p["candidates"][missing].get("view")
                == b["candidates"][missing].get("view")
                for p, b in zip(plays, original, strict=True)
            )
        results = [
            dict(
                assess_lesson(
                    plays[mapping[t["frame"]]], t, expected[t["frame"]], missing
                ),
                frame=t["frame"],
            )
            for t in real
        ]
        assert all(t.get("wrong", 0) == 0 for t in results)
        result[name] = [
            {"frame": t["frame"], "source": t["source"], "valid": t.get("wrong") == 0}
            for t in results
        ]
    saved(EVIDENCE / "manual-opening.json", result)
    print(result)


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))

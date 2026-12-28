"""Verify the two post-score review inputs of the 2191260 browser control."""

import argparse
import json
from pathlib import Path

from assessment import ROOT, read, saved
from recovery_report import require
from replay_score import assess_lesson, bag, check_meta, side


def audit(root, record, output):
    data = read(record)
    games = read(ROOT / "brain/evidence/vision-turn-order/revision/new/games.json")
    game = next(g for g in games if g["seed"] == data["seed"])
    job = root / game["group"] / game["clip"]
    plan, _, events, wall, _ = check_meta(job)
    require(
        game["seed"] == 2191260
        and wall == game["wall"]
        and data["activity"]["edits"] == 1,
        "人工复核记录不符",
    )
    seat = plan["config"]["seat"]
    lack = next(
        e["code"] for e in events if e["action"] == "LACK" and e["seat"] == seat
    )
    turns = {t["reported"]: t for t in game["turns"]}
    with (job / "frames.jsonl").open() as f:
        wanted = {turns[d["reported"]]["frame"] for d in data["decisions"]}
        truth = {
            i: bag(
                dict(t, seat=side(t["seat"], seat)) for t in json.loads(line)["tiles"]
            )
            for i, line in enumerate(f)
            if i in wanted
        }
    for item in data["decisions"]:
        t = turns[item["reported"]]
        require(
            not t["valid"]
            and item["input"]["missing"] == lack
            and item["input"]["rule"] == "sc-v1",
            "输入分支不符",
        )
        play = {
            "frame": item["reported"],
            "basis": "review",
            "code": t["actual"],
            "candidates": {
                lack: {"view": item["input"], "frame": item["source"], "blocked": ""}
            },
        }
        result = assess_lesson(play, t, truth[t["frame"]], lack)
        item.update(
            before=t["frame"], actual=t["actual"], valid=result.get("wrong") == 0
        )
    saved(output, data)
    print(
        data["seed"],
        [(d["before"], d["source"], d["valid"]) for d in data["decisions"]],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "record", "output"):
        p.add_argument(key, type=Path)
    audit(**vars(p.parse_args()))

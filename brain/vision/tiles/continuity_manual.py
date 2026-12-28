"""Post-score correction controls. Audit every input, including unmatched reports."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

from assessment import ROOT, read, saved
from continuity_blind import STUDY
from recovery_report import checked, require
from replay_score import assess_lesson, bag, check_meta, decisions, match_plays, side


def manual(cache, out):
    results = []
    for game in read(STUDY.sources / "holdout/games.json"):
        if game["seed"] not in (2820014, 2770338):
            continue
        clip = game["clip"]
        folder = cache / game["group"] / clip
        source = cache / "sealed/v182" / clip
        checked(folder / "video.mp4", source, "v182")
        with gzip.open(source / "tracks.jsonl.gz") as stream:
            data = json.loads(
                subprocess.check_output(
                    [
                        "node",
                        ROOT / "brain/tests/continuity_manual.cjs",
                        str(game["seed"]),
                    ],
                    input=stream.read(),
                )
            )
        plan, _, events, wall, _ = check_meta(folder)
        require(wall == game["wall"], "录像不同")
        viewer = plan["config"]["seat"]
        missing = next(
            (
                e["code"]
                for e in events
                if e["action"] == "LACK" and e["seat"] == viewer
            ),
            "",
        )
        turns = decisions(events, viewer, 5)
        wanted = {t["frame"] for t in turns}
        with (folder / "frames.jsonl").open() as frames:
            truth = {
                i: bag(
                    dict(t, seat=side(t["seat"], viewer))
                    for t in json.loads(line)["tiles"]
                )
                for i, line in enumerate(frames)
                if i in wanted
            }
        report = {"seed": game["seed"], "edits": data["edits"], "undo_redo": True}
        for k in ("before", "after"):
            plays = data[k]
            pairs = match_plays(turns, plays)
            require(len(pairs) == len(turns) == len(plays), "核对录像有未匹配出牌")
            report[k] = [
                dict(
                    frame=t["frame"],
                    **assess_lesson(
                        plays[pairs[t["frame"]]], t, truth[t["frame"]], missing
                    ),
                )
                for t in turns
            ]
        results.append(report)
    require(len(results) == 2, "更正对照盘数不符")
    saved(out, results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    manual(**vars(cli.parse_args()))

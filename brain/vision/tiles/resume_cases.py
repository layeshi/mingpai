"""After unsealing, check whether the four staged events produced the intended visual difficulty."""

import argparse
import gzip
import json
import math
from pathlib import Path

from assessment import read, saved
from evaluate import match
from resume_blind import VISIONS, guard, verify
from round_metrics import side


def check_clip(job, folder, row, game):
    events = read(job / "events.json")["events"]
    seat = game["viewer"]
    slot = row["slot"]
    last = max(e["time"] for e in events if e["action"] == "PLAY" and e["seat"] == seat)
    if slot == 1:
        wins = [
            e
            for e in events
            if e["action"] in ("HU", "SELF") and e["seat"] != seat and e["end"] < last
        ]
        turns = [t for t in game["turns"] if t["after_win"]]
        return {
            "scenario": "after_exit",
            "wins": len(wins),
            "turns_after_exit": len(turns),
            "long_gaps": {
                v: sorted(
                    {
                        (g["start"], g["frame"])
                        for t in turns
                        for g in t[v]["gaps"]
                        if "间隔较长" in g["reason"]
                    }
                )
                for v in ("baseline", "resume", "v19", "joint")
            },
        }
    kinds = {"GANG", "UPGRADE"} if slot == 5 else {"PENG"}
    index, e = next(
        (i, e)
        for i, e in enumerate(events)
        if e["action"] in kinds
        and e["seat"] != seat
        and e["end"] + (5 if slot == 5 else 6) < last
    )
    before = events[index - 1]
    if slot != 5:
        assert before["action"] == "PLAY" and before["tiles"][0] in e["tiles"]
    start = max(0, math.floor(before["time"] * 5))
    end = math.ceil((e["end"] + 6) * 5)
    with (job / "frames.jsonl").open() as f:
        visuals = {
            i: json.loads(line)["tiles"] for i, line in enumerate(f) if start <= i < end
        }
    note = {
        "scenario": {0: "short_source", 2: "split_peng", 5: "fourth"}[slot],
        "action": e["action"],
        "seat": side(e["seat"], seat),
        "code": e["code"],
        "start": start,
        "end_exclusive": end,
    }
    for v in VISIONS:
        source = []
        read_source = []
        by_frame = {}
        all_four = []
        partial = []
        with gzip.open(folder / (v + ".tracks.gz")) as f:
            for i, line in enumerate(f):
                if i not in visuals:
                    continue
                seen = json.loads(line)["tiles"]
                tiles = visuals[i]
                pairs = match([{"quad": t["quad_px"]} for t in tiles], seen)
                group = []
                named = []
                for j, t in enumerate(tiles):
                    if (
                        t["code"] != e["code"]
                        or not t["visible"]
                        or t["surface"] != "face"
                    ):
                        continue
                    hit = seen[pairs[j]] if j in pairs else None
                    right = hit and hit.get("code") == e["code"]
                    if (
                        slot != 5
                        and t["zone"] == "river"
                        and t["id"] == before["tiles"][0]
                        and t["seat"] == before["seat"]
                    ):
                        source.append(i)
                        if (
                            right
                            and hit["zone"] == "river"
                            and hit["seat"] == side(before["seat"], seat)
                        ):
                            read_source.append(i)
                    if t["zone"] == "meld" and t["seat"] == e["seat"] and right:
                        named.append(t["id"])
                        if hit["zone"] == "meld" and hit["seat"] == note["seat"]:
                            group.append(t["id"])
                if group:
                    by_frame[i] = set(group)
                if len(named) == 4:
                    all_four.append(i)
                    if len(group) < 4:
                        partial.append(i)
        pairs = {tuple(sorted(g)) for g in by_frame.values() if len(g) == 2}
        note[v] = {
            "visible_source": source,
            "read_source": read_source,
            "max_simultaneous": max(map(len, by_frame.values()), default=0),
            "overlapping_pairs": any(
                len(set(x) | set(y)) == 3 for x in pairs for y in pairs
            ),
            "all_four_named": all_four,
            "fourth_unassigned": partial,
            "evidence": game["tracking"][v]["evidence"],
        }
    return note


def run(folder):
    root = folder.parent
    rows = guard(root)
    if read(root / "sealed-predictions.json") != verify(root, rows):
        raise ValueError("封存记录不符")
    games = {g["clip"]: g for g in read(folder / "games.json")}
    result = []
    for r in rows:
        if r["group"] != "stress":
            continue
        g = games[r["clip"]]
        note = check_clip(
            root / "stress" / r["clip"], root / "sealed" / r["clip"], r, g
        )
        result.append(dict(note, seed=g["seed"]))
    saved(folder / "cases.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    run(cli.parse_args().folder)

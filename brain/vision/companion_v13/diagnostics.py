"""Post-score analysis of physical visibility, action timing and multi-turn recovery."""
import argparse
from collections import Counter
import gzip
import json
from math import ceil

import cv2
import numpy as np

from .studio import HOME, check, read, sha
from .trial import grade, receipt, roster

FPS = 5


def visibility(job, n):
    """Keep physical IDs, never count the three original faces as a newly visible fourth."""
    path = job / "frames.jsonl"
    frames = []
    with (path.open("rb") if path.exists() else gzip.open(job / "frames.jsonl.gz")) as stream:
        for i, line in enumerate(stream):
            r = json.loads(line)
            check(r["frame"] == i and len(r["tiles"]) == 108, "frame alignment")
            visible, clear = set(), set()
            for tile in r["tiles"]:
                if tile["surface"] != "face" or not tile["visible"]:
                    continue
                visible.add(tile["id"])
                if tile["visible"] >= 64 and cv2.contourArea(np.float32(tile["quad_px"])) >= 320:
                    clear.add(tile["id"])
            frames.append((visible, clear))
    check(len(frames) == n, "visibility length")
    return frames


def meld_windows(events, viewer, wall, frames, rows):
    """Match a complete group to the action that made it, including multiplicity."""
    result = []
    packs = [[] for _ in range(4)]
    for i, action in enumerate(events):
        op = action["action"]
        if op not in ("CHI", "PENG", "OPEN", "BU", "UPGRADE", "GANG"):
            continue
        seat = (action["seat"] - viewer) % 4
        side = packs[seat]
        tiles = action["tiles"]
        if op == "UPGRADE":
            old, = [g for g in side if len(g) == 3 and all(wall[t] == action["code"] for t in g)]
            old.extend(tiles)
            group = old
        else:
            group = tiles.copy()
            side.append(group)
        cards = sorted(wall[t] for t in group)
        expected = Counter(tuple(sorted(wall[t] for t in g)) for g in side)
        start, end = ceil(action["time"] * FPS), ceil(action["end"] * FPS)
        # A second meld by the same seat changes the expected set, even if
        # our next discard is still several actions away.
        stop = next((ceil(e["time"] * FPS) for e in events[i+1:]
                     if (e["action"] == "PLAY" and e["seat"] == viewer)
                     or (e["seat"] == action["seat"] and e["action"] in
                         ("CHI", "PENG", "OPEN", "BU", "UPGRADE", "GANG"))), len(rows))
        # First relevant decision may be very soon after our own claim.
        witness = range(end, stop)
        seen = sum(set(tiles) <= frames[f][0] for f in witness)
        clear = sum(set(tiles) <= frames[f][1] for f in witness)
        def correct(f):
            actual = rows[f]["board"]["melds"][seat]
            return Counter(tuple(sorted(g)) for g in actual) == expected

        hit = next((f for f in range(start, stop) if correct(f)), None)
        complete = sum(set(group) <= frames[f][1] for f in witness)
        result.append(dict(event=i, action=op, seat=seat, cards=cards, source=action.get("source"),
                           start=start, end=end, stop=stop, first=hit, correct_at_stop=correct(stop-1),
                           frames_any_visibility=seen, frames_clear=clear, frames_group_clear=complete,
                           delta_ms=None if hit is None else 200*(hit-end)))
    return result


def recovery(labels, glances, frames, rows, turns):
    """Measure recognition separately from visibility and the engine's own heal flag."""
    events, viewer = labels["events"], labels["config"]["seat"]
    own = [i for i, e in enumerate(events) if e["action"] == "PLAY" and e["seat"] == viewer]
    check(len(own) == len(turns), "missing physical turns")
    result = []
    for j, i in enumerate(own):
        turn, prior = turns[j], events[i-1]
        if prior["action"] != "DRAW":
            continue
        target, = prior["tiles"]
        start, end = ceil(prior["time"]*FPS), turn["frame"]
        away = [k for k, (a, b, *_) in enumerate(glances) if a <= end/FPS and b >= start/FPS]
        seen = sum(target in frames[f][0] for f in range(start, end+1))
        clear = sum(target in frames[f][1] for f in range(start, end+1))
        if not away and clear >= 2 and turn["exact"] and turn["first"]:
            continue
        # After the discard and before the next own action the hand is constant.
        stop = next((ceil(e["time"]*FPS) for e in events[i+1:]
                     if e["seat"] == viewer and e["action"] in
                     ("DRAW", "CHI", "PENG", "BU", "OPEN", "OFFER", "HU", "SELF")), len(rows))
        rest = Counter(turn["expected"]["hand"])
        rest[turn["played"]] -= 1
        restored = next((f for f in range(turn["landing"], stop-1)
                         if all(Counter(rows[g]["board"]["hand"]) == rest for g in (f, f+1))), None)
        # If a hidden draw is immediately discarded, unmodified memory can be
        # correct even while the camera is still pointing away. Keep the first
        # full direct read separate from coincidental agreement with the ledger.
        reread = next((f for f in range(turn["landing"], stop)
                       if Counter(rows[f].get("visible", ())) == rest), None)
        later = turns[j+1:]
        exact = next((t["frame"] for t in later if t["exact"]), None)
        result.append(dict(turn=j+1, deadline=end, glances=away, target_seen=seen, target_clear=clear,
                           look=turn["look"], first=turn["first"], hand=turn["hand"], exact=turn["exact"],
                           landing=turn["landing"], rest_before=stop, restored=restored, full_reread=reread,
                           frames_to_rest=None if restored is None else restored-turn["landing"],
                           exact_next=later[0]["exact"] if later else None, next_exact=exact))
    return result


def analyze(job, data, score):
    labels = read(job/"events.json")
    events, viewer = labels["events"], labels["config"]["seat"]
    wall = ["WBT"[k//9] + str(k%9+1) for k in read(job/"record.json")["wall"]]
    rows = data["rows"]
    frames = visibility(job, len(rows))
    groups = meld_windows(events, viewer, wall, frames, rows)
    missed = recovery(labels, read(job/"plan.json").get("glances", []), frames, rows, score["turns"])
    options = []
    for w in score.get("supplements", {}).get("windows", []):
        draw, = [e for e in events if e["action"] == "DRAW" and e["seat"] == viewer
                 and ceil(e["time"]*FPS) == w["start"]]
        tile, = draw["tiles"]
        window = range(w["start"],w["stop"])
        options.append(dict(start=w["start"],stop=w["stop"],draw=draw["code"],
                            seen=sum(tile in frames[f][0] for f in window),
                            clear=sum(tile in frames[f][1] for f in window),
                            look=any(f in score["looks"] for f in window)))
    ms = np.array([r["ms"] for r in rows])
    return dict(clip=job.name, groups=groups, recovery=missed, draw_visibility=options,
                mean_ms=round(float(ms.mean()), 2), p95_ms=round(float(np.percentile(ms, 95)), 2),
                over_200=int((ms > 200).sum()), peak_mb=data["peak_mb"])


def inspect(stage, name):
    folder = HOME/"runs"/stage
    blind = stage == "blind"
    if blind:
        check((folder/"report.json").is_file(), "blind report not published")
    index, row = next((i, r) for i, r in enumerate(roster(blind)) if r["name"] == name)
    job, _ = receipt(row)
    path = folder / f"prediction-{index:02}.json.gz"
    check(read(folder / f"seal-{index:02}.json") ==
          dict(clip=job.name, freeze=sha(folder/"freeze.json"), prediction=sha(path)), "bad seal")
    score = grade(folder, row, index)
    with gzip.open(path) as stream:
        return analyze(job, json.load(stream), score)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "coreml-control", "grip-test", "recovery-test", "finder-test", "kong-check",
                                          "candidate", "blind"])
    parser.add_argument("name")
    args = parser.parse_args()
    print(json.dumps(inspect(args.stage, args.name), indent=2))

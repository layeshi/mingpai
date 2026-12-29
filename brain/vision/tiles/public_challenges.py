"""Post-seal studio checks for the four registered V21 scenarios."""

import json
import math

from assessment import read
from replay_score import side


def target(plan, slot):
    viewer = plan["config"]["seat"]
    events = plan["events"]
    own = [e["time"] for e in events if e["action"] == "PLAY" and e["seat"] == viewer]
    river = []
    for i, e in enumerate(events):
        op = e["action"]
        if op == "PLAY":
            river.append(e)
        if (
            slot == 1
            and op in ("HU", "SELF")
            and e["seat"] != viewer
            and e["end"] < own[-2]
        ):
            return i, None
        if (
            slot == 5
            and op in ("GANG", "UPGRADE")
            and e["seat"] != viewer
            and math.isclose(e["time"] + 0.65, plan["glances"][0][0])
        ):
            return i, None
        if op not in ("PENG", "CHI") or not river:
            continue
        src = river.pop()
        if (
            src != events[i - 1]
            or e["seat"] == viewer
            or e["end"] + 4 >= own[-1]
            or src["tiles"][0] not in e["tiles"]
        ):
            continue
        if (
            slot == 0
            and op == "PENG"
            and side(e["seat"], viewer) == 3
            and math.isclose(e["time"] + 0.6, plan["glances"][0][0])
        ):
            return i, None
        if (
            slot == 2
            and river
            and river[-1]["code"] == src["code"]
            and river[-1]["seat"] != src["seat"]
        ):
            return i, river[-1]
    return None, None


def visible(tile, zone, seat):
    return (
        tile["zone"] == zone
        and tile["seat"] == seat
        and tile["surface"] == "face"
        and tile["visible"] >= 64
    )


def inspect(job, slot, game):
    plan = read(job / "plan.json")
    index, prior = target(plan, slot)
    result = dict(slot=slot, index=index, triggered=False)
    if index is None:
        return result
    events = plan["events"]
    e = events[index]
    if slot == 1:
        prev = next(
            (t for t in reversed(events[:index]) if t["action"] == "PLAY"), None
        )
        after = next((t for t in events[index + 1 :] if t["action"] == "PLAY"), None)
        gap = round(after["end"] - prev["end"], 5) if prev and after else 0
        result.update(
            triggered=gap > 5,
            interval_seconds=gap,
            candidate_alert=any(
                g["reason"].startswith("弃牌间隔较长")
                and prev
                and after
                and g["start"] / 5 <= e["time"] <= g["frame"] / 5
                for t in game["turns"]
                for g in t["candidate"]["gaps"]
            ),
        )
        return result
    start = math.ceil(e["end"] * 5)
    stop = next((t["frame"] for t in game["turns"] if t["frame"] >= start), start - 1)
    if slot == 5:
        stop = min(stop, start + 9)
    result.update(start=start, stop=stop)
    if stop < start:
        return result
    ids = e["tiles"]
    seat = e["seat"]
    if slot == 5 and e["action"] == "UPGRADE":
        pung = next(
            (
                p
                for p in reversed(events[:index])
                if p["action"] == "PENG"
                and p["seat"] == seat
                and p["code"] == e["code"]
            ),
            None,
        )
        if not pung:
            return result
        ids = pung["tiles"] + ids
    seen = set()
    simultaneous = 0
    single_missing = 0
    with (job / "frames.jsonl").open("rb") as fh:
        for n, line in enumerate(fh):
            if n < start:
                continue
            if n > stop:
                break
            tiles = json.loads(line)["tiles"]
            clear = {i for i in ids if visible(tiles[i], "meld", seat)}
            seen.update(clear)
            if slot == 2:
                old = tiles[prior["tiles"][0]]
                taken = events[index - 1]["tiles"][0]
                if n == start:
                    result["triggered"] = (
                        old["zone"] == "river"
                        and old["seat"] == prior["seat"]
                        and tiles[taken]["zone"] == "meld"
                        and tiles[taken]["seat"] == seat
                    )
                simultaneous += int(
                    visible(old, "river", prior["seat"]) and taken in clear
                )
            else:
                simultaneous += int(len(clear) == len(ids))
                if slot == 5 and len(ids) == 4 and clear == set(ids[:3]):
                    single_missing += 1
    result.update(simultaneous=simultaneous, distinct_melds_seen=len(seen))
    if slot == 0:
        result["triggered"] = len(seen) == 3 and not simultaneous
    if slot == 5:
        result.update(triggered=single_missing > 0, fourth_hidden=single_missing)
    return result

"""Offline-only paired checks. Labels are read after verifying the prediction receipts."""

import json
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from action_audit import provenance
from action_memory import key, readable
from assessment import check_meta, references
from blind import digest, verify
from discards import score_discards
from ledger import replay
from packs import alignment, pattern
from reconcile_audit import frame_delta, require, visible_entities
from recovery import Recovery
from recovery_hand import continuous
from river_map import project, view
from round_metrics import MELDS, bag, checkpoints, claim, score_state, side

FEATURES = ("kong", "meld", "hand", "river")
VERSIONS = ("v14", "v15c", "v16")
KINDS = {
    "kong_pending",
    "kong_reverted",
    "fourth_checked",
    "additional_set",
    "staggered_set",
    "edge_return",
    "held_departure",
    "exchange_row",
    "chow_taken",
    "pending_hand_edge",
}


def sight(rows, frame, i):
    require(
        0 <= frame < len(rows) and rows[frame]["segment"] == rows[-1]["segment"],
        "观测越段",
    )
    hits = [t for t in rows[frame]["tiles"] if t["id"] == i]
    require(len(hits) == 1, "来源位置缺失或重复")
    return hits[0]


def observed(rows, v):
    t = sight(rows, v["frame"], v["id"])
    require(
        readable(t) and key(t) == key(v) and rows[v["frame"]]["t_ms"] == v["ms"],
        "读数与引用画面不符",
    )
    return t


def audit_events(rows, source):
    """Independently check positions, actual names and times, not only counts."""
    row = rows[-1]
    f = row["frame"]
    memory = row["memory"]
    require(len(row["tiles"]) == len(source["tiles"]), "观测数量被改动")
    for a, b in zip(row["tiles"], source["tiles"], strict=True):
        require(
            a["quad"] == b["quad"]
            and a["code"] == b["code"]
            and a["surface"] == b["surface"],
            "牌面或检测框被改写",
        )
        if "row_evidence" in a:
            e = a["row_evidence"]
            seq = [sight(rows, f, i) for i in e["peers"]]
            require(
                e["first_frame"] < f
                and len(seq) in (13, 14)
                and continuous(seq)
                and all(readable(t) and t["zone"] == "hand" for t in seq),
                "整排手牌的实际读数不足",
            )
        if "fixed_position" in a:
            origin = a["fixed_position"]["origin"]
            observed(rows, origin)
            require(
                project(view(rows[origin["frame"]]), origin["id"], view(row), a["id"]),
                "旧位置投影不能重现",
            )
    result = []
    for note in memory["updates"]:
        k = note["kind"]
        if k not in KINDS:
            continue
        require(note["frame"] == f and note["ms"] == row["t_ms"], "复核时刻错误")
        refs = note.get("arrivals", [])
        for v in refs:
            observed(rows, v)
        if k == "fourth_checked":
            q = note["observation"]
            observed(rows, note["prior"])
            observed(rows, q)
            first = note["first_frame"]
            require(
                first < f
                and len(refs) == 4
                and len({t["id"] for t in refs}) == 4
                and pattern([t["code"] for t in refs]) == "kong",
                "缺少独立第四张",
            )
            if note["mode"] == "positions":
                for n in (first, f):
                    tiles = [sight(rows, n, t["id"]) for t in refs]
                    require(alignment(tiles) is not None, "杠位不可核对")
            else:
                require(note["prior"]["frame"] < q["frame"], "独立两次读数不足")
        elif k == "kong_reverted":
            observed(rows, note["removed"])
            for v in note["contrary"]:
                observed(rows, v)
            require(
                len({v["frame"] for v in note["contrary"]}) >= 3
                and len(refs) == 3
                and len({v["code"] for v in note["contrary"]}) == 1
                and note["contrary"][0]["code"] != note["removed"]["code"],
                "撤销杠反证不足",
            )
        elif k == "additional_set":
            used = {i for p in note["occupied"] for i in p["ids"]}
            require(
                used
                and not used.intersection(v["id"] for v in refs)
                and len(refs) == 3
                and alignment([observed(rows, v) for v in refs]) is not None,
                "新旧副露占用同一位置",
            )
        elif k == "staggered_set":
            ids = {v["id"] for v in refs}
            pairs = set()
            for a, b in note["pairs"]:
                observed(rows, a)
                observed(rows, b)
                require(
                    a["frame"] == b["frame"]
                    and a["id"] != b["id"]
                    and key(a) == key(b),
                    "同框证据不完整",
                )
                pairs.add(frozenset((a["id"], b["id"])))
            require(
                len(ids) == len(pairs) == 3 and set.union(*map(set, pairs)) == ids,
                "没有覆盖三个位置",
            )
        elif k == "chow_taken":
            src = note["origin"]
            observed(rows, src)
            observed(rows, note["removed"])
            covered = sight(rows, note["masked"], src["id"])
            moving = sight(rows, note["moving"]["frame"], src["id"])
            require(
                covered["zone"] == "river"
                and not covered["code"]
                and moving["zone"] == "moving"
                and src["seat"] != note["seat"]
                and pattern([v["code"] for v in refs]) == "chow"
                and src["code"] in [v["code"] for v in refs],
                "取走的牌与顺子不符",
            )
            for v in note["backs"]:
                t = sight(rows, v["frame"], v["id"])
                require(
                    t["zone"] == "hand"
                    and t["surface"] == "back"
                    and t["seat"] == note["seat"],
                    "缺少手牌移出证据",
                )
            require(
                not any(
                    t["id"] == src["id"] and key(t) == key(src) for t in memory["items"]
                ),
                "顺子来源重复",
            )
        elif k in ("held_departure", "edge_return"):
            observed(rows, note["origin"])
            observed(rows, note["observation"])
        elif k == "exchange_row":
            require(
                len(refs) == 13 and len(note["removed"]) == len(note["added"]) == 3,
                "换三张证据缺失",
            )
        result.append(note)
    for e in row["changes"]:
        if e.get("basis") not in ("paired_landing", "same_seat_landing"):
            continue
        t = sight(rows, f, e["id"])
        other = observed(rows, e["companion"])
        require(
            t["id"] != other["id"]
            and readable(t)
            and t["code"] == other["code"] == e["code"]
            and t["seat"] == e["seat"]
            and e["reported_ms"] == row["t_ms"],
            "落点复核不符",
        )
        require(len({v["frame"] for v in e["support"]}) >= 3, "缺少连续同框")
        for v in e["support"]:
            earlier = sight(rows, v["frame"], v["id"])
            require(
                earlier["code"] == e["code"] and earlier["zone"] == "river",
                "落点名称不符",
            )
        old = e["proof"]["origin"]
        if e["basis"] == "paired_landing":
            observed(rows, old)
            require(
                project(view(rows[old["frame"]]), old["id"], view(row), other["id"]),
                "原位置投影失败",
            )
        else:
            back = sight(rows, old["frame"], old["id"])
            require(
                back["zone"] == "hand"
                and back["surface"] == "back"
                and back["seat"] == t["seat"],
                "未确认同座手牌",
            )
        result.append(dict(e, frame=f, kind=e["basis"]))
    return result


def hand_gaps(history, fps):
    """Runs after the first readable own face, bounded by the next gap or cut."""
    runs = []
    active = None
    started = False
    for f, (segment, seen, full, exact, expired) in enumerate(history):
        if f and segment != history[f - 1][0]:
            active = None
            started = False
        if not seen and started:
            if active is None or active["return"] is not None:
                active = {
                    "start": f,
                    "end": f,
                    "return": None,
                    "whole_view": None,
                    "exact": None,
                    "expired": None,
                }
                runs.append(active)
            active["end"] = f
            if expired and active["expired"] is None:
                active["expired"] = f
        if not seen:
            continue
        started = True
        if active:
            if active["return"] is None:
                active["return"] = f
            if full and active["whole_view"] is None:
                active["whole_view"] = f
            if exact and active["exact"] is None:
                active["exact"] = f
    return [r for r in runs if r["end"] - r["start"] + 1 >= fps]


def evaluate(job, folders, development=False, controls=False, *, current="v16"):
    """Use the same checkpoints, denominators and provenance audit across editions."""
    earlier = None
    if current == "v17":
        from verification import Verification
        from verify_audit import FEATURES as features
        from verify_audit import inspect

        profiles = ("v14", "v16", current)
        observer = Verification
        if development and "v16" not in folders and "v15c" in folders:
            earlier = Recovery()
    elif current == "v16":
        profiles, features, observer, inspect = (
            VERSIONS,
            FEATURES,
            Recovery,
            audit_events,
        )
    else:
        raise ValueError("未知复算版本")
    previous = profiles[1]
    versions = list(folders)
    require(
        (previous in versions or earlier is not None)
        and "v14" in versions
        and (development or current in versions),
        "缺少配对观察",
    )
    receipts = {v: verify(job / "video.mp4", d) for v, d in folders.items()}
    require(
        all(r["profile"] == v for v, r in receipts.items())
        and len({r["input"] for r in receipts.values()}) == 1,
        "观察来源不一致",
    )
    plan, spec, events, wall, full = check_meta(job, development)
    fps = spec["format"][2]
    frames = spec["frames"]
    viewer = plan["config"]["seat"]
    points = checkpoints(events, fps, frames)
    refs = [
        dict(a, seat=side(a["seat"], viewer))
        for a in references(job)
        if a["time"] <= (frames - 1) / fps
        and (a["until"] <= frames / fps or a["seen"] >= 2)
    ]
    arms = {current: observer()}
    if controls:
        arms.update({"without_" + k: observer((k,)) for k in features})
    data = {v: Counter() for v in (*profiles, *arms)}
    actions = defaultdict(list)
    losses = {v: [] for v in profiles[:2]}
    deltas = {v: Counter() for v in losses}
    history = []
    intervals = defaultdict(list)
    checked = []
    changes = []
    per_point = []
    errors = {}
    conflicts = defaultdict(list)
    order = []
    with ExitStack() as stack:
        files = {
            k: stack.enter_context((d / "tracks.jsonl").open())
            for k, d in folders.items()
        }
        labels = stack.enter_context((job / "frames.jsonl").open())
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        records = temp / "predicted.jsonl"
        with records.open("x") as dest:
            for f, (line, *lines) in enumerate(
                zip(labels, *files.values(), strict=True)
            ):
                rows = {k: json.loads(s) for k, s in zip(versions, lines, strict=True)}
                if earlier is not None:
                    rows[previous] = earlier.step(rows.pop("v15c"))
                source = rows[previous]
                for k, arm in arms.items():
                    derived = arm.step(source)
                    if k in rows:
                        require(rows[k] == derived, f"直接推理与历史观测复算不符 #{f}")
                    rows[k] = derived
                row = rows[current]
                require(
                    all(
                        r["frame"] == f and r["t_ms"] == row["t_ms"]
                        for r in rows.values()
                    ),
                    "帧或时刻错位",
                )
                print(
                    json.dumps(row, separators=(",", ":"), allow_nan=False), file=dest
                )
                history.append(row)
                frame = json.loads(line)
                truth = [dict(t, seat=side(t["seat"], viewer)) for t in frame["tiles"]]
                expected = bag(truth)
                notes = inspect(history, source)
                if notes:
                    matched = visible_entities(frame, row)
                    for note in notes:
                        ids = {v["id"] for v in note.get("arrivals", [])}
                        ids.update(
                            [note["id"], note["companion"]["id"]]
                            if "companion" in note
                            else []
                        )
                        checked.append(
                            dict(
                                note,
                                matched=[
                                    [i, matched[i]["id"]]
                                    for i in sorted(ids)
                                    if i in matched
                                ],
                            )
                        )
                for t in row["tiles"]:
                    for tag in ("row_evidence", "fixed_position"):
                        if tag in t:
                            changes.append(
                                [f, tag, t["id"], t["zone"], t["seat"], t["code"]]
                            )
                bags = {}
                point = {}
                for k, r in rows.items():
                    items = r["memory"]["items"]
                    observed_now = bag(items)
                    bags[k] = observed_now
                    counts = data[k]
                    counts["conflict_frames"] += int(r["memory"]["conflict"])
                    if r["memory"]["conflict"] and k in profiles:
                        conflicts[k].append(f)
                    actions[k].extend(
                        dict(e, frame=f, segment=r["segment"], t_ms=e["reported_ms"])
                        for e in r["changes"]
                        if e["kind"] == "discard"
                    )
                    if k in profiles:
                        faces = [
                            t for t in r["tiles"] if t["zone"] == "hand" and readable(t)
                        ]
                        a = Counter(
                            t["code"]
                            for t in truth
                            if t["zone"] == "hand" and not t["seat"]
                        )
                        b = Counter(t["code"] for t in items if t["zone"] == "hand")
                        intervals[k].append(
                            (
                                r["segment"],
                                bool(faces),
                                a == Counter(t["code"] for t in faces),
                                a == b,
                                not b,
                            )
                        )
                    if f not in points:
                        continue
                    action = points[f]
                    score = score_state(expected, observed_now)
                    counts.update(score)
                    if k in profiles:
                        point[k] = [
                            score.get(m, 0)
                            for m in (
                                "exact",
                                "hand_exact",
                                "river_exact",
                                "meld_exact",
                            )
                        ]
                    if action["action"] == "SWAP":
                        counts["exchanges"] += 1
                        counts["exchange_exact"] += score.get("hand_exact", 0)
                    if (
                        action["action"] in MELDS
                        and action.get("source", action["seat"]) != action["seat"]
                    ):
                        c = claim(action, viewer, truth, expected, observed_now, {})
                        counts["claims"] += 1
                        counts["both"] += int(
                            c["meld_complete"] and c["extra_in_river"] == 0
                        )
                if point:
                    per_point.append(
                        [f, points[f]["action"], *[point[k] for k in profiles]]
                    )
                for k, deficits in losses.items():
                    frame_delta(
                        f, bags[k], bags[current], expected, deltas[k], deficits
                    )
        require(len(history) == frames, "帧数与录像不符")
        replay(records, temp / "ledger.jsonl", current)
        with records.open() as scenes, (temp / "ledger.jsonl").open() as ledger:
            origins = provenance(scenes, map(json.loads, ledger), True, True)
        for k, counts in data.items():
            delivered, details = score_discards(refs, actions[k])
            counts.update({"play_" + field: n for field, n in delivered.items()})
            if k in profiles:
                errors[k] = [v for v in details if v["outcome"] != "correct"]
        for e in actions[current]:
            if e.get("basis") in ("paired_landing", "same_seat_landing"):
                order.append([e["frame"], e["id"], e["seat"], e["code"]])
        return {
            "clip": job.name,
            "seed": plan["config"]["seed"],
            "rule": plan["config"]["rule"],
            "wall": wall,
            "frames": frames,
            "full": full,
            "fps": fps,
            "receipts": {v: r["output"] for v, r in receipts.items()},
            "derived": digest(records),
            "source": receipts["v14"]["input"],
            "origins": origins,
            "stats": data,
            "trigger_counts": Counter(v["kind"] for v in checked)
            + Counter(v[1] for v in changes),
            "signals": checked,
            "locations": changes,
            "points": per_point,
            "remaining": errors,
            "plays": order,
            "conflicts": conflicts,
            "delta": deltas,
            "regressions": losses,
            "gaps": {k: hand_gaps(v, fps) for k, v in intervals.items()},
        }


def summarize(records):
    require(len(records) == len({r["wall"] for r in records}), "牌墙重复")
    versions = list(records[0]["stats"])
    totals = {v: Counter() for v in versions}
    categories = Counter()
    counts = Counter()
    gaps = defaultdict(Counter)
    for r in records:
        categories.update(r["trigger_counts"])
        for v in versions:
            totals[v].update(r["stats"][v])
        for v, runs in r["gaps"].items():
            for g in runs:
                gaps[v]["gaps"] += 1
                if g["return"] is None:
                    gaps[v]["no_return"] += 1
                elif g["exact"] is None:
                    gaps[v]["no_recovery"] += 1
                else:
                    gaps[v]["recovered"] += 1
                gaps[v]["whole_view"] += int(g["whole_view"] is not None)
        for v in r["delta"]:
            counts.update({v + "_" + k: n for k, n in r["delta"][v].items()})
    return {
        "games": len(records),
        "frames": sum(r["frames"] for r in records),
        "stats": totals,
        "trigger_counts": categories,
        "gaps": gaps,
        "changes": counts,
    }

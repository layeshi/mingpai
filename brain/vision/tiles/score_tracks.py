"""Post-hoc V04/V05 checks. The observer has no access to this module or to studio answers."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from dataset import ROOT, wall_id
from evaluate import match
from regions import Regions, region

sys.path.insert(0, str(ROOT / "brain/virtual"))
from audit import references


def count_zone(counts, zone, seat, pred):
    if zone not in ("hand", "river", "wall", "meld"):
        return
    key = (
        "own"
        if zone == "hand" and seat == 0
        else "other_hand"
        if zone == "hand"
        else zone
    )
    if zone == "river":
        counts["river" + str(seat)]["truth"] += 1
    c = counts[key]
    c["truth"] += 1
    if pred is None:
        return
    c["matched"] += 1
    if pred["zone"] == zone:
        c["zone"] += 1
        if pred["seat"] == seat:
            c["zone_and_seat"] += 1
    if zone == "river":
        c = counts["river" + str(seat)]
        c["matched"] += 1
        if pred["zone"] == zone and pred["seat"] == seat:
            c["zone_and_seat"] += 1


def stills(base):
    net = Regions()
    counts = defaultdict(Counter)
    for r in json.loads(base.read_text()):
        det = r["predictions"]
        desc = net.describe(det, (1152, 648))
        matched = dict(r["links"])
        for i, o in enumerate(r["truth"]):
            k = o["label"]
            if not o["clear"] or k >= 13:
                continue
            typ = ("hand", "river", "meld", "wall")[k // 4]
            seat = k % 4 if k != 12 else None
            count_zone(
                counts, typ, seat, region(desc[matched[i]][0]) if i in matched else None
            )
    return {"zones": counts}


def score_clip(job, predictions):
    meta = json.loads((job / "events.json").read_text())
    wall = wall_id(json.loads((job / "record.json").read_text())["wall"])
    seat = meta["config"]["seat"]
    counts = defaultdict(Counter)
    per_id = {}
    standing = {}
    transitions = []
    candidates = []
    metrics = Counter()
    with (job / "frames.jsonl").open() as truth, predictions.open() as preds:
        for f, (x, y) in enumerate(zip(truth, preds, strict=True)):
            truth_row = json.loads(x)
            row = json.loads(y)
            if (
                f != truth_row["frame"]
                or f != row["frame"]
                or abs(row["t_ms"] - truth_row["t_ms"]) > 1
            ):
                raise ValueError("时间错位")
            metrics["frames"] += 1
            metrics["resets"] += int(row["reset"])
            candidates.extend(c for c in row["changes"] if c["kind"] == "discard")
            tiles = row["tiles"]
            ids = [o["id"] for o in tiles]
            grouped = [j for group in row["groups"] for j in group["ids"]]
            if sorted(ids) != sorted(grouped) or len(set(ids)) != len(ids):
                raise ValueError("编号重复或区域汇总错误")
            if sum(g["visible"] for g in row["groups"]) != len(tiles):
                raise ValueError("重复计数")
            metrics["boxes"] += len(tiles)
            metrics["named_on_back"] += sum(
                t["surface"] == "back" and t["code"] is not None for t in tiles
            )
            metrics["held_candidates"] += sum(t["state"] == "carried" for t in tiles)
            refs = [
                dict(t, quad=t["quad_px"])
                for t in truth_row["tiles"]
                if t["visible"] > 0 and t["surface"] != "edge"
            ]
            pairs = match(refs, tiles)
            metrics["unmatched_boxes"] += len(tiles) - len(pairs)
            face = Counter(
                t["code"] for t in refs if t["surface"] == "face" and t["visible"] >= 64
            )
            for i, t in enumerate(refs):
                side = (t["seat"] - seat) % 4 if t["seat"] >= 0 else None
                obj = tiles[pairs[i]] if i in pairs else None
                if (
                    t["visible"] >= 64
                    and t["in_frame"] == 80
                    and cv2.contourArea(np.float32(t["quad"])) >= 320
                ):
                    count_zone(counts, t["zone"], side, obj)
                if t["visible"] < 24:
                    continue
                metrics["observable"] += 1
                if t["zone"] == "flight":
                    metrics["in_motion"] += 1
                if not obj:
                    continue
                metrics["visible_matches"] += 1
                if obj["state"] == "carried" and t["zone"] == "flight":
                    metrics["held_on_flight"] += 1
                k = t["id"]
                marker = (row["segment"], obj["id"])
                z = t["zone"]
                if z == "flight":
                    metrics["in_motion_matches"] += 1
                if k in per_id:
                    j, old, oldzone, time = per_id[k]
                    if f == j + 1:
                        metrics["adjacent"] += 1
                        metrics["kept"] += int(old == marker)
                        if z == "flight" or oldzone == "flight":
                            metrics["flight_pairs"] += 1
                            metrics["flight_kept"] += int(old == marker)
                        if t["surface"] == "face" and face[t["code"]] >= 2:
                            metrics["equal_pairs"] += 1
                            metrics["equal_kept"] += int(old == marker)
                    elif row["t_ms"] - time <= 3500:
                        metrics["reappeared"] += 1
                        metrics["reconnected"] += int(old == marker)
                per_id[k] = (f, marker, z, row["t_ms"])
                if z in ("hand", "wall", "river", "meld") and t["visible"] >= 48:
                    if k in standing:
                        prev, tid, frame = standing[k]
                        if prev != z:
                            transitions.append(
                                {
                                    "before": prev,
                                    "after": z,
                                    "entity": k,
                                    "start": frame,
                                    "end": f,
                                    "id_before": tid[1],
                                    "id_after": marker[1],
                                    "kept": tid == marker,
                                }
                            )
                            metrics["transfers"] += 1
                            metrics["transfer_kept"] += int(tid == marker)
                    standing[k] = (z, marker, f)
    clear = [r for r in references(job) if r["seen"] >= 2]
    used = set()
    for event in candidates:
        options = [
            (abs(ref["time"] - event["t_ms"] / 1000), i)
            for i, ref in enumerate(clear)
            if ref["code"] == event["code"]
            and event["seat"] == (ref["seat"] - seat) % 4
            and i not in used
        ]
        if options and min(options)[0] <= 1.5:
            _, j = min(options)
            used.add(j)
            event["matched"] = True
        else:
            event["matched"] = False
    metrics.update(
        clear_discards=len(clear),
        discard_candidates=len(candidates),
        correct_discards=len(used),
    )
    return {
        "wall": wall,
        "rule": meta["config"]["rule"],
        "viewer": seat,
        "metrics": metrics,
        "zones": counts,
        "transitions": transitions,
        "discards": candidates,
        "missed": [
            {"time": r["time"], "seat": (r["seat"] - seat) % 4, "code": r["code"]}
            for j, r in enumerate(clear)
            if j not in used
        ],
    }


def score(root, pred):
    clips = {}
    totals = Counter()
    zone = defaultdict(Counter)
    for video in sorted(root.glob("*/video.mp4")):
        job = video.parent
        report = score_clip(job, pred / (job.name + ".jsonl"))
        clips[job.name] = report
        totals.update(report["metrics"])
        for k, c in report["zones"].items():
            zone[k].update(c)
    if not clips:
        raise ValueError("未找到录像")
    return {"metrics": totals, "zones": zone, "clips": clips}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--predictions", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = score(a.source, a.predictions) if a.predictions else stills(a.source)
    a.out.write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps({k: v for k, v in r.items() if k != "clips"}, indent=2))

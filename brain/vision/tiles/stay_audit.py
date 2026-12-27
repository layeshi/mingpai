"""Post-score verification for V14 recovered discards, split tracks and long river memory."""

import argparse
import json
from collections import Counter
from pathlib import Path

from action_memory import key
from assessment import read, saved
from blind import digest, profiles_from, verify
from clear_spot import plane, vacant
from evaluate import match
from move_audit import witness
from river_map import project, view
from river_stay import strong
from round_metrics import side
from stay_proof import RiverProof

BASES = {
    "covered_arrival",
    "clear_spot",
    "retried_landing",
    "edge_landing",
    "separate_copies",
}


def tile(rows, frame, i):
    if not 0 <= frame < len(rows) or not rows[frame]:
        raise ValueError("读数超出本段")
    found = next((t for t in rows[frame]["tiles"] if t["id"] == i), None)
    if not found:
        raise ValueError("声明的观测牌不存在")
    return found


def delivery(rows, e):
    row = rows[-1]
    f = row["frame"]
    i = e["id"]
    before = e["support_frame"]
    if (
        before != f - 1
        or not 90 <= row["t_ms"] - rows[before]["t_ms"] <= 450
        or e["reported_ms"] != row["t_ms"]
        or e["t_ms"] != row["t_ms"]
    ):
        raise ValueError("复核出牌时刻与观察不符")
    for n in (before, f):
        t = tile(rows, n, i)
        if not strong(t, 0.85) or key(t) != ("river", e["seat"], e["code"]):
            raise ValueError("两帧没有独立的公开区读数")
    if e["basis"] == "retried_landing":
        d = e["departure"]
        old = witness(rows, d)
        hand = tile(rows, d["held_frame"], d["id"])
        if (
            not old.get("pending_landing")
            or old["code"] != e["code"]
            or not d["held_frame"] < d["frame"] < before
            or key(hand) != ("hand", 0, e["code"])
            or d["id"] == i
            or tile(rows, f, i).get("landing_retry") != d
            or any(
                c["kind"] == "discard"
                for r in rows[d["frame"] : f]
                for c in r["changes"]
            )
        ):
            raise ValueError("原候选已经报出或缺少本人手牌证据")
    if e["basis"] in ("edge_landing", "separate_copies"):
        a = witness(rows, e["origin"])
        if key(a) != ("hand", 0, e["code"]) or e["origin"]["frame"] >= before:
            raise ValueError("未看见本人手牌")
    if e["basis"] == "edge_landing":
        edge = tile(rows, e["edge_frame"], i)
        if edge["state"] != "truncated" or edge["code"] or e["edge_frame"] >= before:
            raise ValueError("未看到截断边缘")
    if e["basis"] == "separate_copies":
        v = e["sibling"]
        witness(rows, e["former"])
        witness(rows, v)
        if (
            v["id"] != e["former"]["id"]
            or v["id"] == i
            or v["seat"] == 0
            or v["code"] != e["code"]
            or key(v) != key(e["former"])
            or e["former"]["frame"] >= before
            or key(tile(rows, before, v["id"])) != key(v)
        ):
            raise ValueError("缺少在原座位同时可见的另一张")
    if e["basis"] == "covered_arrival":
        back = tile(rows, e["back_frame"], i)
        hidden = tile(rows, e["mask_frame"], i)
        if (
            not e["back_frame"] < e["mask_frame"] < before
            or back["surface"] != "back"
            or back["zone"] != "wall"
            or hidden["state"] != "occluded"
            or hidden["code"]
            or hidden["seat"] != e["seat"]
        ):
            raise ValueError("遮挡解除前的公开区依据不符")
    if e["basis"] == "clear_spot":
        if len({v["first"]["frame"] for v in e["empty_views"]}) < 3:
            raise ValueError("此前空位不足三帧")
        for u in e["empty_views"]:
            n = u["first"]["frame"]
            if not 0 <= n < before or rows[n]["t_ms"] != u["ms"]:
                raise ValueError("空位时间不符")
            for name, at in (("first", before), ("second", f)):
                if vacant(plane(rows[n]), plane(rows[at]), i) != u[name]:
                    raise ValueError("空位投影不符")


def verify_round(job, pred, folder):
    r = read(folder / "report.json")
    receipt = verify(job / "video.mp4", pred)
    hashes = read(folder / "checksums.json")
    if (
        receipt.get("profile") not in profiles_from("v14")
        or receipt != read(folder / "receipt.json")
        or digest(folder / "report.json") != hashes["results"]["report.json"]
        or any(digest(job / n) != v for n, v in hashes["source"].items())
    ):
        raise ValueError("需提供配套的 V14 输入、预测和报告")
    outcomes = {
        (v["pred"]["frame"], v["pred"]["id"]): v["outcome"]
        for v in r["discards"]["rows"]
        if v.get("pred")
    }
    points = {p["frame"] for p in r["state"]["positions"]}
    rows = []
    matched = {}
    events = []
    runs = []
    active = {}
    evidence = RiverProof()
    counts = Counter()
    with (
        (job / "frames.jsonl").open() as truth,
        (pred / "tracks.jsonl").open() as stream,
    ):
        for f, (a, b) in enumerate(zip(truth, stream, strict=True)):
            gt, row = json.loads(a), json.loads(b)
            if gt["frame"] != f or row["frame"] != f:
                raise ValueError("帧次错位")
            if row["reset"]:
                rows = [None] * f
                matched.clear()
                active = {}
            rows.append(row)
            refs = [
                dict(t, quad=t["quad_px"])
                for t in gt["tiles"]
                if t["visible"] and t["surface"] != "edge"
            ]
            for k, j in match(refs, row["tiles"]).items():
                t = row["tiles"][j]
                if t["code"]:
                    matched[f, t["id"]] = refs[k]["id"]
            for t in row["tiles"]:
                source = t.get("river_relabel")
                if not source or source.get("restored"):
                    continue
                i, j = source["previous_id"], t["id"]
                old = source["origin"]
                witness(rows, old)
                sibling = tile(rows, f, i)
                if not (
                    i != j
                    and sibling.get("river_relabel")
                    == {"previous_id": j, "restored": True}
                    and old["id"] == i
                    and key(sibling) == key(old)
                    and t["seat"] == 0
                    and strong(t)
                    and strong(sibling)
                    and t["code"] == old["code"]
                    and len(source["references"]) == 2
                    and source["references"][0]["ms"] - source["references"][1]["ms"]
                    >= 150
                ):
                    raise ValueError("同名换号没有两个独立的在场位置")
                for ref in source["references"]:
                    n = ref["frame"]
                    if (
                        not 0 <= n < f
                        or not rows[n]
                        or rows[n]["t_ms"] != ref["ms"]
                        or row["t_ms"] - ref["ms"] > 1800
                    ):
                        raise ValueError("同名换号的历史位置失效")
                    start, end = view(rows[n]), view(row)
                    if project(start, i, end, i) != {
                        k: ref[k] for k in ("markers", "distance")
                    } or project(start, i, end, j):
                        raise ValueError("同名牌归位缺少唯一的投影位置")
                counts["river_relabel"] += 1
                events.append(dict(kind="river_relabel", frame=f, new_id=j, **source))
            for e in row["changes"]:
                if e.get("basis") not in BASES:
                    continue
                delivery(rows, e)
                counts[e["basis"]] += 1
                events.append(
                    dict(
                        e,
                        frame=f,
                        outcome=outcomes[f, e["id"]],
                        support_entity=matched.get((e["support_frame"], e["id"])),
                        reported_entity=matched.get((f, e["id"])),
                    )
                )
            state = row["memory"]
            for note in state["updates"]:
                k = note["kind"]
                if k not in (
                    "river_split",
                    "hand_return",
                    "river_retained",
                    "river_released",
                ):
                    continue
                counts[k] += 1
                detail = note.copy()
                if k == "river_split":
                    for name in ("origin", "current", "sibling"):
                        witness(rows, note[name])
                    old, now, sib = [
                        matched.get((note[n]["frame"], note[n]["id"]))
                        for n in ("origin", "current", "sibling")
                    ]
                    detail["entities"] = [old, now, sib]
                    detail["outcome"] = (
                        "unmatched"
                        if None in (old, now, sib)
                        else ("split" if old == sib != now else "check")
                    )
                if k == "hand_return":
                    for name in ("source", "current"):
                        witness(rows, note[name])
                    if key(
                        tile(rows, note["support_frame"], note["current"]["id"])
                    ) != key(note["current"]):
                        raise ValueError("本人手牌缺少两次确认")
                events.append(detail)
            expected = Counter(
                (t["zone"], side(t["seat"], r["viewer"]), t["code"])
                for t in gt["tiles"]
            )
            kept = evidence.step(row, dict(state, frame=f, t_ms=row["t_ms"]))
            prior = Counter(key(t) for t in state["items"] if t["id"] not in kept)
            for i, t in kept.items():
                if i not in active:
                    active[i] = {
                        "id": i,
                        "source_frame": t["frame"],
                        "code": t["code"],
                        "seat": t["seat"],
                        "start": f,
                        "points": 0,
                        "entity": matched.get((t["frame"], i)),
                        "excess_frames": 0,
                    }
                    runs.append(active[i])
                v = active[i]
                v["end"] = f
                v["age_ms"] = row["t_ms"] - t["ms"]
                k = key(t)
                available = expected[k] > prior[k]
                prior[k] += 1
                v["excess_frames"] += int(not available)
                v["points"] += int(f in points)
                counts["retained_observations"] += 1
                counts["excess_observations"] += int(not available)
                counts["missing_without_retention"] += int(f in points and available)
                true = next((q for q in gt["tiles"] if q["id"] == v["entity"]), None)
                if not true:
                    counts["unmatched"] += 1
                elif (true["zone"], side(true["seat"], r["viewer"]), true["code"]) != k:
                    counts["different_location"] += 1
                else:
                    counts["verified_location"] += 1
            active = {i: v for i, v in active.items() if i in kept}
    return {"seed": r["seed"], "counts": counts, "events": events, "runs": runs}


def audit(jobs, predictions, scores):
    results = []
    for n in range(read(scores / "summary.json")["games"]):
        folder = scores / str(n + 1)
        clip = read(folder / "report.json")["clip"]
        results.append(verify_round(jobs / clip, predictions / clip, folder))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("jobs", "predictions", "scores", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    saved(args.output, audit(args.jobs, args.predictions, args.scores))

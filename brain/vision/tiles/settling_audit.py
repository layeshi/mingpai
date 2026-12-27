"""Verify V11 decision evidence after both prediction streams have been sealed."""

import argparse
import json
from collections import deque
from pathlib import Path

from assessment import read, saved
from blind import digest, profiles_from, verify
from evaluate import match
from round_metrics import side


def seat_evidence(row, e, history):
    i, seat = e["id"], e["seat"]
    frames = e["vote_frames"]
    first = history.get((e["proposal_frame"], i))
    if (
        not first
        or first[0].get("seat_pending") != e["review_reason"]
        or len(frames) not in (2, 3)
        or sorted(set(frames)) != frames
        or frames[-1] != row["frame"]
        or e["proposal_frame"] >= row["frame"]
        or row["t_ms"] != e["reported_ms"]
        or not 0 <= row["t_ms"] - e["t_ms"] <= 950
        or (e["proposal_seat"] != seat and e["t_ms"] != row["t_ms"])
    ):
        raise ValueError("座位复核缺少原候选、有效票或实际报出帧")
    evidence = []
    for f in frames:
        tile, hit, ms = history.get((f, i), ({}, None, None))
        scores = tile.get("river_scores") or []
        if (
            len(scores) != 4
            or scores[seat] < 0.88
            or tile.get("code") != e["code"]
            or tile["zone"] != "river"
            or tile["surface"] != "face"
        ):
            raise ValueError("支持帧没有相同弃牌或分座证据不足")
        evidence.append(
            {"frame": f, "ms": ms, "scores": scores, "entity": hit and hit["id"]}
        )
    if row["t_ms"] - evidence[0]["ms"] < 90 or tile["seat"] != seat:
        raise ValueError("复核时间过短或座位不符")
    return dict(e, frame=row["frame"], votes=evidence)


def probe_evidence(row, t, history, viewer):
    first = history.get((t["probe_frame"], t["probe_id"]))
    if not first or not 90 <= row["t_ms"] - first[2] <= 650:
        raise ValueError("局部复查缺少时间相符的来源")
    a, old, _ = first
    _, new, _ = history[row["frame"], t["id"]]
    if (
        not a.get("probe_match")
        or not t.get("probe_match")
        or not t.get("zoom_repeat")
        or t["seat"] != a["seat"]
        or not t["code"]
        or any(u["surface"] != "face" or u["zone"] != "meld" for u in (t, a))
    ):
        raise ValueError("局部复查缺少同一座位的两次副露观测")
    if not old or not new:
        verdict = "unverified"
    elif old["id"] != new["id"]:
        verdict = "different"
    elif any(
        x["zone"] != "meld"
        or side(x["seat"], viewer) != t["seat"]
        or x["code"] != t["code"]
        for x in (old, new)
    ):
        verdict = "wrong_label"
    else:
        verdict = "same"
    return {
        "id": t["id"],
        "code": t["code"],
        "seat": t["seat"],
        "frame": row["frame"],
        "first": t["probe_frame"],
        "probe_id": t["probe_id"],
        "source": old and old["id"],
        "target": new and new["id"],
        "outcome": verdict,
    }


def verify_round(job, pred, folder):
    report = read(folder / "report.json")
    receipt = verify(job / "video.mp4", pred)
    checks = read(folder / "checksums.json")
    if (
        receipt.get("profile") not in profiles_from("v11")
        or receipt != read(folder / "receipt.json")
        or digest(folder / "report.json") != checks["results"]["report.json"]
        or any(digest(job / name) != sha for name, sha in checks["source"].items())
    ):
        raise ValueError("复核需要配套的 V11 至 V15C 录像、预测和评分")
    marks = {
        (x["pred"]["frame"], x["pred"]["id"]): x["outcome"]
        for x in report["discards"]["rows"]
        if x.get("pred")
    }
    reviews = []
    replaced = []
    withheld = []
    probes = []
    queue = deque()
    history = {}
    last = None
    with (
        (job / "frames.jsonl").open() as truth,
        (pred / "tracks.jsonl").open() as stream,
    ):
        for f, (a, b) in enumerate(zip(truth, stream, strict=True)):
            frame, row = json.loads(a), json.loads(b)
            if frame["frame"] != f or row["frame"] != f:
                raise ValueError("帧次错位")
            if row["reset"]:
                history.clear()
                queue.clear()
                last = None
            while queue and row["t_ms"] - queue[0][0] > 4000:
                for key in queue.popleft()[1]:
                    history.pop(key)
            refs = [
                dict(t, quad=t["quad_px"])
                for t in frame["tiles"]
                if t["visible"] and t["surface"] != "edge"
            ]
            hits = {
                row["tiles"][j]["id"]: refs[k]
                for k, j in match(refs, row["tiles"]).items()
            }
            keys = []
            for t in row["tiles"]:
                key = (f, t["id"])
                keys.append(key)
                history[key] = (t, hits.get(t["id"]), row["t_ms"])
                if "probe_frame" in t:
                    probes.append(probe_evidence(row, t, history, report["viewer"]))
            queue.append((row["t_ms"], keys))
            for note in row["reviews"]:
                if note["reason"] != "unconfirmed_source":
                    continue
                i = note["id"]
                tile, ref, _ = history[f, i]
                if (
                    not last
                    or last["id"] != note["after_id"]
                    or last["seat"] != 0
                    or not tile.get("event_uncertain")
                    or any(t["id"] == i for t in row["memory"]["items"])
                    or (f, i) in marks
                ):
                    raise ValueError("来源存疑的牌已报出或记入局面")
                withheld.append(
                    dict(note, entity=ref and ref["id"], zone=ref and ref["zone"])
                )
            for e in row["changes"]:
                if e["kind"] != "discard":
                    continue
                last = e
                if e.get("basis") == "seat_review":
                    reviews.append(
                        dict(seat_evidence(row, e, history), outcome=marks[f, e["id"]])
                    )
                if "superseded_id" in e:
                    j = e["superseded_id"]
                    prior = history.get((e["superseded_frame"], j))
                    if (
                        not prior
                        or not prior[0].get("pending_landing")
                        or (f, j) in history
                        or prior[0]["code"] == e["code"]
                        or row["t_ms"] - prior[2] < 250
                    ):
                        raise ValueError("旧候选未消失或与新牌重复")
                    replaced.append(dict(e, frame=f, outcome=marks[f, e["id"]]))
    return {
        "seed": report["seed"],
        "seat_reviews": reviews,
        "replaced": replaced,
        "withheld": withheld,
        "probes": probes,
    }


def audit(jobs, predictions, root):
    result = []
    for n in range(read(root / "summary.json")["games"]):
        folder = root / str(n + 1)
        clip = read(folder / "report.json")["clip"]
        result.append(verify_round(jobs / clip, predictions / clip, folder))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("jobs", "predictions", "scores", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    saved(args.output, audit(args.jobs, args.predictions, args.scores))

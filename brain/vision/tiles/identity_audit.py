"""After scoring only. Audit rapid discard evidence, track renames and conflict runs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from assessment import read, saved
from blind import digest, verify
from evaluate import match
from round_metrics import side


def rapid(row, event, witnesses):
    """Both face readings must be present in the exported observation stream."""
    i = event["id"]
    f = event["support_frame"]
    before = witnesses.get((f, i))
    after = witnesses.get((row["frame"], i))
    if (
        not before
        or not after
        or f >= row["frame"]
        or before["code"] != event["code"]
        or after["code"] != event["code"]
        or after["seat"] != event["seat"]
        or not 0 < row["t_ms"] - before["ms"] <= 450
        or event["reported_ms"] != row["t_ms"]
        or event["t_ms"] > row["t_ms"]
    ):
        raise ValueError("快速报牌缺少两帧牌面证据或报出时间有误")
    return dict(
        event,
        frame=row["frame"],
        support_ms=before["ms"],
        support_entity=before["entity"],
        reported_entity=after["entity"],
    )


def link(row, t, witnesses, target, viewer):
    src = witnesses.get((t["origin_frame"], t["id"]))
    if (
        not src
        or src["seat"] != t["origin_seat"]
        or row["t_ms"] - src["ms"] != t["gap_ms"]
        or not 300 <= t["gap_ms"] <= 2100
        or t["zone"] != "meld"
        or t["old_id"] == t["id"]
    ):
        raise ValueError("换号缺少可见牌河来源或时间有误")
    start = src["truth"]
    if not start or not target:
        outcome = "unverified"
    elif start["id"] != target["id"]:
        outcome = "different"
    elif (
        start["zone"] != "river"
        or target["zone"] != "meld"
        or side(start["seat"], viewer) != src["seat"]
        or side(target["seat"], viewer) != t["seat"]
        or start["code"] != src["code"]
        or t["code"] not in (None, start["code"])
    ):
        outcome = "wrong_label"
    else:
        outcome = "same"
    return dict(
        frame=row["frame"],
        **{
            k: t[k]
            for k in (
                "id",
                "old_id",
                "link_reason",
                "seat",
                "origin_seat",
                "origin_frame",
                "gap_ms",
            )
        },
        code=src["code"],
        origin_id=src["entity"],
        destination_id=target and target["id"],
        outcome=outcome,
    )


def conflicts(row, current, runs, entities):
    items = row["memory"]["items"]
    counts = Counter(t["code"] for t in items)
    active = {k: n for k, n in counts.items() if n > 4}
    if bool(active) != row["memory"]["conflict"]:
        raise ValueError("同种超量标记与记忆不一致")
    for k in current.keys() - active.keys():
        del current[k]
    for k, n in active.items():
        if k not in current:
            current[k] = {
                "code": k,
                "first": row["frame"],
                "max_count": n,
                "evidence": [
                    dict(t, entity=entities.get((t["frame"], t["id"])))
                    for t in items
                    if t["code"] == k
                ],
            }
            runs.append(current[k])
        run = current[k]
        run.update(last=row["frame"], max_count=max(n, run["max_count"]))
    return bool(active)


def verify_round(job, pred, folder):
    report = read(folder / "report.json")
    receipt = verify(job / "video.mp4", pred)
    checks = read(folder / "checksums.json")
    if (
        receipt != read(folder / "receipt.json")
        or digest(folder / "report.json") != checks["results"]["report.json"]
        or any(digest(job / name) != sha for name, sha in checks["source"].items())
    ):
        raise ValueError("评分文件与录像来源不符")
    fast, links, runs, counts = [], [], [], []
    witnesses, entities, current = {}, {}, {}
    conflict_frames = 0
    with (
        (job / "frames.jsonl").open() as truth,
        (pred / "tracks.jsonl").open() as prediction,
    ):
        for f, (a, b) in enumerate(zip(truth, prediction, strict=True)):
            frame, row = json.loads(a), json.loads(b)
            if frame["frame"] != f or row["frame"] != f:
                raise ValueError("帧次错位")
            if row["reset"]:
                witnesses.clear()
                entities.clear()
                current.clear()
            refs = [
                dict(t, quad=t["quad_px"])
                for t in frame["tiles"]
                if t["visible"] and t["surface"] != "edge"
            ]
            hits = {
                row["tiles"][j]["id"]: refs[i]
                for i, j in match(refs, row["tiles"]).items()
            }
            for t in row["tiles"]:
                target = hits.get(t["id"])
                entity = target and target["id"]
                entities[f, t["id"]] = entity
                if (
                    t["zone"] == "river"
                    and t["surface"] == "face"
                    and t["code"]
                    and not t.get("event_uncertain")
                ):
                    witnesses[f, t["id"]] = {
                        "ms": row["t_ms"],
                        "code": t["code"],
                        "seat": t["seat"],
                        "entity": entity,
                        "truth": target,
                    }
                if t.get("link_reason") in ("river_gap", "slot_swap"):
                    links.append(link(row, t, witnesses, target, report["viewer"]))
            for e in row["changes"]:
                if e.get("basis") in (
                    "short_landing",
                    "observed_vacancy",
                    "after_claim",
                    "interrupted_landing",
                    "pan_landing",
                    "hand_reappeared",
                    "masked_landing",
                    "retried_landing",
                    "separate_copies",
                    "covered_arrival",
                    "edge_landing",
                    "clear_spot",
                ):
                    fast.append(rapid(row, e, witnesses))
            counts.extend(
                u for u in row["memory"]["updates"] if u["kind"] == "hand_to_meld_count"
            )
            conflict_frames += conflicts(row, current, runs, entities)
    if conflict_frames != report["state"]["counts"].get("conflict_frames", 0):
        raise ValueError("同种超量帧数与评分不一致")
    return {
        "seed": report["seed"],
        "rule": report["rule"],
        "rapid": fast,
        "links": links,
        "count_adjustments": counts,
        "conflict_frames": conflict_frames,
        "conflict_runs": runs,
    }


def audit(jobs, predictions, root):
    games = []
    for n in range(read(root / "summary.json")["games"]):
        folder = root / str(n + 1)
        clip = read(folder / "report.json")["clip"]
        games.append(verify_round(jobs / clip, predictions / clip, folder))
    return games


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("jobs", "predictions", "scores", "output"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    saved(args.output, audit(args.jobs, args.predictions, args.scores))

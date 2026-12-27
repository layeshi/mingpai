"""Score V12 pack claims and second reads after sealing the prediction streams."""

import argparse
import json
from collections import Counter
from pathlib import Path

from assessment import read, saved
from blind import digest, profiles_from, verify
from evaluate import match
from round_metrics import side


def verify_round(job, pred, folder):
    report = read(folder / "report.json")
    receipt = verify(job / "video.mp4", pred)
    checks = read(folder / "checksums.json")
    if (
        receipt.get("profile") not in profiles_from("v12")
        or receipt != read(folder / "receipt.json")
        or digest(folder / "report.json") != checks["results"]["report.json"]
        or any(digest(job / name) != sha for name, sha in checks["source"].items())
    ):
        raise ValueError("副露复核需要配套的 V12 至 V15C 录像、预测和评分")
    marks = {
        (x["pred"]["frame"], x["pred"]["id"]): x["outcome"]
        for x in report["discards"]["rows"]
        if x.get("pred")
    }
    viewer = report["viewer"]
    stats = Counter()
    reads = {k: Counter() for k in ("distant_read", "strip_read", "replacement")}
    changes = []
    reports = []
    errors = []
    recent = {}
    calls = {}
    with (
        (job / "frames.jsonl").open() as truth,
        (pred / "tracks.jsonl").open() as tracks,
    ):
        for f, (a, b) in enumerate(zip(truth, tracks, strict=True)):
            actual, row = json.loads(a), json.loads(b)
            if row["frame"] != f or actual["frame"] != f:
                raise ValueError("帧次错位")
            state = row["memory"]
            now = row["t_ms"]
            if row["reset"]:
                recent.clear()
                calls.clear()
            recent = {k: v for k, v in recent.items() if now - v[0] <= 1800}
            refs = [
                dict(t, quad=t["quad_px"])
                for t in actual["tiles"]
                if t["visible"] and t["surface"] != "edge"
            ]
            special = [
                (idx, t)
                for idx, t in enumerate(row["tiles"])
                if t.get("distant_read") or t.get("strip_read")
            ]
            hits = (
                {idx: refs[i] for i, idx in match(refs, row["tiles"]).items()}
                if special
                else {}
            )
            for t in row["tiles"]:
                recent[f, t["id"]] = (now, t)
            for idx, t in special:
                if (
                    t["zone"] != "meld"
                    or not t["code"]
                    or t["surface"] != "face"
                    or not t["seat"]
                ):
                    raise ValueError("远端复读缺少可见的公开牌面")
                if t.get("distant_read"):
                    frames = t["read_frames"]
                    if (
                        not frames
                        or frames[-1] != f
                        or frames != sorted(set(frames))
                        or any((i, t["id"]) not in recent for i in frames)
                        or "previous_code" in t
                        and len(frames) < 2
                    ):
                        raise ValueError("复读帧缺失或覆盖旧值的依据不足")
                if t.get("strip_read") and (
                    len(set(t["between"])) != 2
                    or any(
                        (f, i) not in recent or recent[f, i][1]["seat"] != t["seat"]
                        for i in t["between"]
                    )
                ):
                    raise ValueError("条带定位缺少两端证据")
                ref = hits.get(idx)
                category = (
                    "unmatched"
                    if not ref
                    else (
                        "correct"
                        if ref["code"] == t["code"]
                        and ref["zone"] == "meld"
                        and side(ref["seat"], viewer) == t["seat"]
                        else "wrong"
                    )
                )
                key = "strip_read" if t.get("strip_read") else "distant_read"
                reads[key][category] += 1
                if "previous_code" in t:
                    reads["replacement"][category] += 1
                    if ref and ref["code"] == t["previous_code"]:
                        reads["replacement"]["old_correct"] += 1
            expected = Counter(
                (side(t["seat"], viewer), t["code"])
                for t in actual["tiles"]
                if t["zone"] == "meld"
            )
            declared = Counter(
                (g["seat"], code) for g in state["packs"] for code in g["codes"]
            )
            extra = declared - expected
            if extra:
                stats["wrong_frames"] += 1
                if len(errors) < 20:
                    errors.append([f, sorted(extra.elements())])
            if declared:
                stats["pack_frames"] += 1
            if state["conflict"]:
                stats["conflicts"] += 1
            stats["frames"] += 1
            for g in state["packs"]:
                stats["pack_observations"] += 1
                stats["max_age_ms"] = max(stats["max_age_ms"], now - g["ms"])
                stats["disputed_frames"] += int(g["disputed"])
            for u in state["updates"]:
                if u["kind"] == "river_to_meld":
                    calls[(f, u["id"])] = u
                if u["kind"].startswith("pack_"):
                    changes.append(
                        dict(u, within_visible_and_hidden_truth=not bool(extra))
                    )
                    stats[u["kind"]] += 1
                if u["kind"] == "hand_confirmed":
                    stats[u["kind"]] += 1
            for e in row["changes"]:
                if e.get("basis") not in ("after_claim", "interrupted_landing"):
                    continue
                if e["basis"] == "after_claim":
                    origin = calls.get((e["claim_frame"], e["claim_id"]))
                    if (
                        not origin
                        or origin["seat"] != e["seat"]
                        or not origin["frame"] < e["support_frame"]
                    ):
                        raise ValueError("缺少同侧先前移牌")
                elif not any(
                    i == e["prior_id"]
                    and k < e["support_frame"]
                    and t["seat"] == e["seat"]
                    and t["code"]
                    and t["code"] != e["code"]
                    for (k, i), (_, t) in recent.items()
                ):
                    raise ValueError("找不到更换编号前的短读")
                reports.append(dict(e, frame=f, outcome=marks[f, e["id"]]))
    return {
        "seed": report["seed"],
        "counts": stats,
        "reads": reads,
        "events": changes,
        "errors": errors,
        "landings": reports,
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

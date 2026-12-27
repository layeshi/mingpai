"""Post-score checks for V13 decisions. Never loaded by the observer."""

import argparse
import json
from collections import Counter
from pathlib import Path

from action_memory import key, readable
from assessment import read, saved
from blind import digest, profiles_from, verify
from evaluate import match
from river_map import project, view
from round_metrics import side


def witness(rows, v):
    f = v["frame"]
    if not 0 <= f < len(rows) or not rows[f] or rows[f]["t_ms"] != v["ms"]:
        raise ValueError("来源不属于本连续段或来自未来")
    t = next((t for t in rows[f]["tiles"] if t["id"] == v["id"]), None)
    if not t or not readable(t) or key(t) != key(v):
        raise ValueError(f"来源帧、编号或牌面不一致 #{f}")
    return t


def check_update(rows, u):
    row = rows[-1]
    state = row["memory"]
    if (u["frame"], u["ms"]) != (row["frame"], row["t_ms"]):
        raise ValueError("更新时刻不符")
    if u["kind"] == "river_seat_kept":
        start, obs = u["origin"], u["observation"]
        for v in start, obs:
            witness(rows, v)
        if (
            start["id"] != obs["id"]
            or start["code"] != obs["code"]
            or start["seat"] == obs["seat"]
            or obs["frame"] != row["frame"]
            or start["zone"] != "river"
            or not any(
                e["kind"] == "discard"
                and e["id"] == start["id"]
                and e["code"] == start["code"]
                and e["seat"] == start["seat"]
                for e in rows[start["play_frame"]]["changes"]
            )
        ):
            raise ValueError("座位复核缺少原出牌记录")
        return
    pack = next((p for p in state["packs"] if p["pack"] == u["pack"]), None)
    if not pack or pack["seat"] != u["seat"] or pack["frame"] != row["frame"]:
        raise ValueError("缺少对应的成组记录")
    prev = rows[-2]["memory"] if len(rows) > 1 else {"items": [], "packs": []}
    members = {t["id"] for t in state["items"]}
    if u["kind"] == "hand_to_pack":
        if not u["removed"] or u["seat"] != 0 or u["codes"] != pack["codes"]:
            raise ValueError("本人移牌张数不符")
        if not any(
            e["kind"] in ("river_taken", "river_to_meld")
            and e["seat"] == 0
            and (e.get("origin", e)["frame"], e.get("origin", e)["code"])
            == (u["call_frame"], u["called"])
            for r in rows[u["call_frame"] :]
            for e in r["memory"]["updates"]
        ):
            raise ValueError("手牌变化缺少对应移牌")
        required = Counter(pack["codes"]) - Counter([u["called"]])
        if not Counter(v["code"] for v in u["removed"]) <= required:
            raise ValueError("扣除了牌河提供的那张")
        for v in u["removed"]:
            witness(rows, v)
            if (
                v["zone"] != "hand"
                or v not in prev["items"]
                or v["id"] in members
                or any(
                    t["id"] == v["id"] and t["zone"] == "hand" and t["seat"] == 0
                    for t in row["tiles"]
                )
            ):
                raise ValueError("手牌扣减重复或当前仍在手中")
        return
    old = u["removed"]
    if old["id"] in members or u["ids"] != pack["ids"]:
        raise ValueError("旧编号重复存在或新位置不符")
    if u["kind"] == "pack_reacquired":
        group = next((g for g in prev["packs"] if g["pack"] == u["pack"]), None)
        if (
            not group
            or old["id"] not in group["ids"]
            or len(set(pack["ids"]) - set(group["ids"])) < 2
            or any(t["id"] == old["id"] for t in row["tiles"])
            or not any(
                key(t) == key(old) and t["id"] == old["id"] for t in prev["items"]
            )
        ):
            raise ValueError("缺少旧组或重复编号仍在场")
        return
    start, arrival = u["origin"], u["arrival"]
    for v in old, start, arrival:
        witness(rows, v)
    if (
        old["id"] != start["id"]
        or key(old) != key(start)
        or old["zone"] != "river"
        or arrival["id"] not in u["ids"]
        or key(arrival) != ("meld", u["seat"], old["code"])
        or old["seat"] == u["seat"]
        or u["codes"] != pack["codes"]
        or old["code"] not in pack["codes"]
        or not start["frame"] <= old["frame"] < row["frame"]
        or not start["frame"] < arrival["frame"] <= row["frame"]
        or not any(t["id"] == old["id"] and key(t) == key(old) for t in prev["items"])
    ):
        raise ValueError("按张数撤销缺少牌河来源或副露证据")
    if u["reported"]:
        if not any(
            e["kind"] == "discard"
            and (e["id"], e["seat"], e["code"])
            == (start["id"], start["seat"], start["code"])
            for e in rows[start["frame"]]["changes"]
        ):
            raise ValueError("找不到原报出事件")
    else:
        if u["seat"] != 0 or u["support_frame"] != start["frame"] - 1:
            raise ValueError("未报出牌不具备连续观测")
        witness(
            rows,
            dict(start, frame=u["support_frame"], ms=rows[u["support_frame"]]["t_ms"]),
        )


def verify_round(job, pred, folder):
    r = read(folder / "report.json")
    receipt = verify(job / "video.mp4", pred)
    hashes = read(folder / "checksums.json")
    if (
        receipt.get("profile") not in profiles_from("v13")
        or receipt != read(folder / "receipt.json")
        or digest(folder / "report.json") != hashes["results"]["report.json"]
        or any(digest(job / n) != v for n, v in hashes["source"].items())
    ):
        raise ValueError("需提供配套的 V13 或 V14 输入、预测和报告")
    marks = {
        (v["pred"]["frame"], v["pred"]["id"]): v["outcome"]
        for v in r["discards"]["rows"]
        if v.get("pred")
    }
    rows = []
    refs = {}
    changes = []
    reviews = []
    deliveries = []
    counts = Counter()
    viewer = r["viewer"]
    with (job / "frames.jsonl").open() as gt, (pred / "tracks.jsonl").open() as records:
        for f, (a, b) in enumerate(zip(gt, records, strict=True)):
            actual, row = json.loads(a), json.loads(b)
            if row["frame"] != f or actual["frame"] != f:
                raise ValueError("帧次错位")
            if row["reset"]:
                rows = [None] * f
                refs.clear()
            rows.append(row)
            truth = [
                dict(v, quad=v["quad_px"])
                for v in actual["tiles"]
                if v["visible"] and v["surface"] != "edge"
            ]
            for i, j in match(truth, row["tiles"]).items():
                t = row["tiles"][j]
                if t["code"]:
                    refs[f, t["id"]] = truth[i]["id"]
            expected = Counter(
                (t["zone"], side(t["seat"], viewer), t["code"]) for t in actual["tiles"]
            )
            observed = Counter(map(key, row["memory"]["items"]))
            deficits = expected - observed
            for u in row["memory"]["updates"]:
                kind = u["kind"]
                if kind not in (
                    "pack_reacquired",
                    "hand_to_pack",
                    "river_taken",
                    "river_seat_kept",
                ):
                    continue
                check_update(rows, u)
                counts[kind] += 1
                if kind == "river_seat_kept":
                    v = u["origin"]
                    now = u["observation"]
                    entity = refs.get((v["frame"], v["id"]))
                    latest = refs.get((f, now["id"]))
                    outcome = (
                        "unmatched"
                        if entity is None or latest is None
                        else (
                            "same"
                            if entity == latest and expected[key(v)] > 0
                            else "check"
                        )
                    )
                    counts["seat_" + outcome] += 1
                    changes.append(dict(u, outcome=outcome))
                    continue
                removed = u["removed"] if kind == "hand_to_pack" else [u["removed"]]
                # Would restoring a withdrawn copy have filled a real deficit?
                missing = deficits & Counter(map(key, removed))
                deficits -= missing
                counts["withdrawn"] += len(removed)
                counts["under_count"] += missing.total()
                item = dict(u, missing=missing.total())
                if kind == "river_taken":
                    src = u["origin"]
                    entity = refs.get((src["frame"], src["id"]))
                    target = next(
                        (t for t in actual["tiles"] if t["id"] == entity), None
                    )
                    item["source_entity"] = entity
                    item["outcome"] = (
                        "unmatched"
                        if target is None
                        else (
                            "moved"
                            if target["zone"] == "meld"
                            and side(target["seat"], viewer) == u["seat"]
                            and target["code"] == src["code"]
                            else "check"
                        )
                    )
                    counts["taken_" + item["outcome"]] += 1
                changes.append(item)
            for note in row["reviews"]:
                reason = note["reason"]
                if reason not in (
                    "successive_flips",
                    "paired_flips",
                    "lost_proposal",
                    "same_spot",
                ):
                    continue
                counts[reason] += 1
                if (f, note["id"]) in marks:
                    raise ValueError("待核验候选在同帧报出")
                entity = refs.get((f, note["id"]))
                target = next((t for t in actual["tiles"] if t["id"] == entity), None)
                outcome = target["zone"] if target else "unmatched"
                if reason == "same_spot":
                    p = note["prior"]
                    src = view(rows[p["frame"]])
                    for idx, name in ((p["support_frame"], "before"), (f, "after")):
                        if (
                            project(src, p["id"], view(rows[idx]), note["id"])
                            != p[name]
                        ):
                            raise ValueError("原位复核的投影不符")
                    old = refs.get((p["frame"], p["id"]))
                    outcome = (
                        "unmatched"
                        if entity is None or old is None
                        else ("same" if old == entity else "different")
                    )
                reviews.append(dict(note, outcome=outcome))
            for e in row["changes"]:
                if e.get("basis") not in (
                    "hand_reappeared",
                    "pan_landing",
                    "masked_landing",
                    "source_rechecked",
                ):
                    continue
                if e["reported_ms"] != row["t_ms"]:
                    raise ValueError("报出时间不符")
                if e.get("departure"):
                    d = e["departure"]
                    witness(rows, d)
                    witness(
                        rows,
                        dict(
                            d,
                            zone="hand",
                            frame=d["held_frame"],
                            ms=rows[d["held_frame"]]["t_ms"],
                        ),
                    )
                if e.get("mask_frame") is not None and not any(
                    t["id"] == e["id"] and t["state"] == "occluded" and not t["code"]
                    for t in rows[e["mask_frame"]]["tiles"]
                ):
                    raise ValueError("缺少遮挡依据")
                counts[e["basis"]] += 1
                deliveries.append(dict(e, frame=f, outcome=marks[f, e["id"]]))
    return {
        "seed": r["seed"],
        "counts": counts,
        "updates": changes,
        "reviews": reviews,
        "deliveries": deliveries,
    }


def audit(jobs, predictions, scores):
    result = []
    for n in range(read(scores / "summary.json")["games"]):
        folder = scores / str(n + 1)
        clip = read(folder / "report.json")["clip"]
        result.append(verify_round(jobs / clip, predictions / clip, folder))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("jobs", "predictions", "scores", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    saved(args.output, audit(args.jobs, args.predictions, args.scores))

"""Independent scoring of captured predictions against a virtual table render."""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from blind import digest, predict, verify
from dataset import ROOT, split, wall_id
from discards import score_discards
from evaluate import ratio
from ledger import replay
from regions import SEATS
from round_metrics import (
    LABELS,
    MELDS,
    Cases,
    Vision,
    bag,
    checkpoints,
    claim,
    name,
    score_state,
    show,
    side,
)

sys.path.insert(0, str(ROOT / "brain/virtual"))
from audit import references, validate
from trajectory import Performance


def read(path):
    return json.loads(path.read_text())


def saved(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def prior_walls():
    base = ROOT / "brain/evidence"
    seen = set()
    for stem in ("manifest", "confirm-manifest"):
        seen.update(
            r["wall"] for r in read(base / "vision-tiles" / (stem + ".json"))["walls"]
        )
    for stem in ("development", "test", "verified"):
        seen.update(
            r["wall"]
            for r in read(base / "tracking" / ("clips-" + stem + ".json"))[
                "clips"
            ].values()
        )
    return seen


def check_meta(job, development=False):
    if not __debug__:
        raise RuntimeError("请在启用断言的 Python 下核对摄影台输出")
    spec = read(job / "settings.json")
    plan = read(job / "plan.json")
    record = read(job / "record.json")
    meta = read(job / "events.json")
    start = spec["start"]
    stop = start + spec["length"]
    fps = spec["format"][2]
    events = [
        dict(
            a,
            time=round(a["time"] - start, 6),
            end=round(a["end"] - start, 6),
            game_time=a["time"],
        )
        for a in plan["events"]
        if a["time"] < stop and a["end"] >= start
    ]
    if (
        meta["events"] != events
        or meta["source_start"] != start
        or meta["game_id"] != record["id"]
        or plan["config"] != meta["config"]
        or plan["record"] != record
        or meta["video"] != spec
        or abs(spec["length"] * fps - spec["frames"]) > 1e-5
    ):
        raise ValueError("动作窗口、牌谱、时长或机位配置不一致")
    key = wall_id(record["wall"])
    if not development and split(key) != "test":
        raise ValueError("该牌墙不在测试分组，练习和回归可使用 --development")
    if not development and key in prior_walls():
        raise ValueError("与以往 V01–V05 样本重合，请标为 --development 开发回归")
    full = start == 0 and spec["frames"] == round(plan["duration"] * fps)
    return plan, spec, events, key, full


def validate_pair(performance, frame, row, spec):
    if (
        frame["frame"] != row["frame"]
        or abs(row["t_ms"] - frame["t_ms"]) > 1
        or spec["format"][:2] != row["size"]
    ):
        raise ValueError(f"预测与录像错位 #{frame['frame']}")
    for t in frame["tiles"]:
        s, z, pos = performance.state(t["id"], frame["game_time"])
        q = np.asarray(t["quad_px"])
        if (
            (s, z) != (t["seat"], t["zone"])
            or not np.allclose(pos[:3], t["xyz_cm"], atol=0.001, rtol=0)
            or q.shape != (4, 2)
            or not np.isfinite(q).all()
        ):
            raise ValueError(f"实体轨迹或标注异常 #{frame['frame']} · {t['id']}")


def play_text(a):
    return (
        (SEATS[a["seat"]] if a["seat"] is not None else "座位未知")
        + " · "
        + name(a["code"])
    )


def record_evidence(ref, f, truth, links, examples):
    """Diagnose misses using exactly the witness window in virtual/audit.py."""
    t = truth[ref["id"]]
    if t["surface"] != "face" or not t["visible"]:
        return
    readable = t["visible"] >= 64 and cv2.contourArea(np.float32(t["quad_px"])) >= 320
    previous = examples.get(t["id"])
    priority = (readable, t["visible"])
    if not previous or priority > previous[0]:
        examples[t["id"]] = (priority, f, t)
    if not readable:
        return
    ref["evidence"]["clear"] += 1
    p = links.get(t["id"])
    if not p:
        return
    ref["evidence"]["detected"] += 1
    if p["code"] == t["code"]:
        ref["evidence"]["named"] += 1
        if p["zone"] == "river" and t["seat"] == p["seat"]:
            ref["evidence"]["located"] += 1


def discard_cases(rows, cases, examples, boxes, fps):
    for r in rows:
        a = r.get("ref")
        p = r.get("pred")
        v = r.get("visibility")
        before = play_text(a) if a else "无对应弃牌"
        after = play_text(p) if p else "未报告"
        if p:
            after += f" · 第 {p['frame']} 帧报出"
        if a:
            _, f, t = examples.get(a["id"], (None, math.ceil(a["time"] * fps), None))
            r["reference_frame"] = f
            steps = a["evidence"]
            if steps["clear"] != a["seen"]:
                raise ValueError("弃牌可见性统计不一致")
            if v == "visible":
                after += f"。可读 {a['seen']} 帧，检出 {steps['detected']} 帧，牌种正确 {steps['named']} 帧，牌种与牌河均正确 {steps['located']} 帧"
        else:
            f, t = p["frame"], None
        b = boxes.get((p["frame"], p["id"])) if p else None

        # Boxes at different instants must not be superimposed.
        if v in ("review", "unseen"):
            kind = "play_" + v + ("_reported" if p else "")
        else:
            kind = "play_" + r["outcome"]
        for category in [kind, "play_order"] if r.get("out_of_order") else [kind]:
            if p and p["frame"] != f:
                cases.add(
                    category,
                    f,
                    before,
                    after,
                    t,
                    reported=p["frame"],
                    reportedBox=b["quad"] if b else None,
                )
            else:
                cases.add(category, f, before, after, t, b)


def copy_video(src, dst):
    # On APFS each offline report can keep its own file without allocating
    # another copy of the entire video. Ordinary copies work on other volumes.
    if sys.platform == "darwin":
        result = subprocess.run(
            ["/bin/cp", "-c", src.resolve(), dst.resolve()], check=False
        )
        if result.returncode == 0 and digest(src) == digest(dst):
            return
    shutil.copyfile(src, dst)


def assess(job, pred, folder, require_full=False, development=False):
    receipt = verify(job / "video.mp4", pred)
    folder.mkdir()
    tracks = pred / "tracks.jsonl"
    ledger = folder / "ledger.jsonl"
    replay(tracks, ledger, receipt.get("profile", "v06"))
    plan, spec, events, key, full = check_meta(job, development)
    if require_full and not full:
        raise ValueError("整盘评测拒收截取片段")
    checked = validate(job)
    config = plan["config"]
    viewer = config["seat"]
    w, h, fps = spec["format"]
    n = spec["frames"]
    points = checkpoints(events, fps, n)
    plays = references(job)
    selected = []
    for a in plays:
        if a["time"] > (n - 1) / fps or (a["until"] > n / fps and a["seen"] < 2):
            continue
        selected.append(
            dict(
                a,
                seat=side(a["seat"], viewer),
                evidence=Counter(clear=0, detected=0, named=0, located=0),
            )
        )
    cases = Cases()
    visual = Vision(cases)
    state = Counter(
        checkpoints=0,
        exact=0,
        public_points=0,
        public_exact=0,
        hand_points=0,
        hand_exact=0,
        river_points=0,
        river_exact=0,
        meld_points=0,
        meld_exact=0,
    )
    positions = []
    claims = []
    emitted = []
    examples = {}
    boxes = {}
    performance = Performance(plan)
    with (
        (job / "frames.jsonl").open() as src,
        tracks.open() as tr,
        ledger.open() as memo,
    ):
        for frame, observation, memory in zip(src, tr, memo, strict=True):
            frame = json.loads(frame)
            row = json.loads(observation)
            m = json.loads(memory)
            validate_pair(performance, frame, row, spec)
            f = frame["frame"]
            truth = [dict(t, seat=side(t["seat"], viewer)) for t in frame["tiles"]]
            links = visual.step(truth, row)
            for a in selected:
                if a["time"] <= f / fps < a["until"]:
                    record_evidence(a, f, truth, links, examples)
            for e in m["changes"]:
                if e["kind"] == "discard":
                    emitted.append(dict(e, frame=f, segment=m["segment"]))
                    boxes[f, e["id"]] = next(
                        p for p in row["tiles"] if p["id"] == e["id"]
                    )
            state["conflict_frames"] += int(m["conflict"])
            if f not in points:
                continue
            a = points[f]
            expected = bag(truth)
            observed = bag(m["items"])
            counts = score_state(expected, observed)
            state.update(counts)
            positions.append(
                {
                    "frame": f,
                    "action": a["action"],
                    "missing": show(expected - observed),
                    "excess": show(observed - expected),
                    "stale": m["stale"],
                    "pending": m["pending"],
                    "counts": counts,
                }
            )
            if expected != observed:
                cases.add(
                    "state",
                    f,
                    "缺少 · " + show(expected - observed),
                    "多记 · " + show(observed - expected),
                    action=LABELS[a["action"]],
                )
            if a["action"] in MELDS and a.get("source", a["seat"]) != a["seat"]:
                result = claim(a, viewer, truth, expected, observed, visual.known)
                claims.append(dict(result, frame=f))
                status = "副露齐全" if result["meld_complete"] else "副露不符"
                status += " · " + (
                    "编号接续" if result["identity_linked"] else "来源未证实"
                )
                status += f" · 原牌河多记 {result['extra_in_river']} 张"
                cases.add(
                    "claim",
                    f,
                    SEATS[result["seat"]]
                    + LABELS[a["action"]]
                    + SEATS[result["source"]]
                    + "的"
                    + name(result["code"]),
                    status,
                    truth[a["tiles"][0]],
                )
    d, rows = score_discards(selected, emitted)
    d["clipped"] = len(plays) - len(selected)
    discard_cases(rows, cases, examples, boxes, fps)
    visual_report = visual.result()
    actions = Counter(a["action"] for a in events)
    overview = {
        "clip": job.name,
        "split": split(key),
        "development": development,
        "wall": key,
        "rule": config["rule"],
        "seed": config["seed"],
        "viewer": viewer,
        "light": config["light"],
        "blur_radius": None,
        "full": full,
        "format": [w, h, fps],
        "frames": n,
        "seconds": n / fps,
        "actions": actions,
        "action_coverage": {
            op: (
                "discard"
                if op == "PLAY"
                else "layout_only"
                if op in MELDS
                else "not_recognized"
            )
            for op in actions
        },
        "checked": checked,
        "vision": visual_report,
        "discards": {
            "counts": d,
            "recall": ratio(d["visible_correct"], d["visible"]),
            "verified_per_report": ratio(d["visible_correct"], d["reported"]),
            "rows": rows,
        },
        "state": {"counts": state, "claims": claims, "positions": positions},
        "categories": Counter(c["kind"] for c in cases.rows),
    }
    saved(folder / "report.json", overview)
    with (folder / "cases.jsonl").open("x") as fp:
        for c in cases.rows:
            if not 0 <= c["frame"] < n:
                raise ValueError("回看帧超出录像")
            print(
                json.dumps(
                    c, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                ),
                file=fp,
            )
    copy_video(job / "video.mp4", folder / "video.mp4")
    shutil.copyfile(pred / "receipt.json", folder / "receipt.json")
    saved(
        folder / "checksums.json",
        {
            "source": {
                x: digest(job / x)
                for x in (
                    "frames.jsonl",
                    "settings.json",
                    "record.json",
                    "events.json",
                    "plan.json",
                )
            },
            "results": {p.name: digest(p) for p in sorted(folder.iterdir())},
        },
    )
    return overview


def combine(reports):
    if not reports or len({r["wall"] for r in reports}) != len(reports):
        raise ValueError("需要至少一局，每副牌墙只能计一次")
    if len({r["full"] for r in reports}) != 1:
        raise ValueError("整盘与片段须分开报告")
    summary = {
        "games": len(reports),
        "development": any(r["development"] for r in reports),
        "full": reports[0]["full"],
        "frames": sum(r["frames"] for r in reports),
    }
    for group in ("vision", "discards", "state"):
        counts = Counter()
        for r in reports:
            counts.update(r[group]["counts"])
        summary[group] = counts
    return summary


def run(jobs, predictions, out, require_full=False, development=False):
    from review import render

    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if len({j.name for j in jobs}) != len(jobs):
        raise ValueError("录像目录名重复")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp) / "bundle"
        root.mkdir()
        reports = [
            assess(
                job,
                predictions / job.name,
                root / str(i + 1),
                require_full,
                development,
            )
            for i, job in enumerate(jobs)
        ]
        summary = combine(reports)
        saved(root / "summary.json", summary)
        render(root, reports, summary)
        root.rename(out)
    print("评测完成", out / "index.html", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+", type=Path, help="摄影台录像目录，一个或多个")
    p.add_argument(
        "--predictions", required=True, type=Path, help="独立预测目录，按录像目录名保存"
    )
    p.add_argument("--out", required=True, type=Path, help="新的评测结果目录")
    p.add_argument("--full", action="store_true", help="只接受整盘")
    p.add_argument(
        "--infer", action="store_true", help="从录像开始，先在新目录生成全部预测"
    )
    p.add_argument(
        "--development", action="store_true", help="接受任意分组，标为开发回归"
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("请指定全新的评测结果目录")
    if args.infer:
        for job in args.jobs:
            predict(job / "video.mp4", args.predictions / job.name)
    run(args.jobs, args.predictions, args.out, args.full, args.development)

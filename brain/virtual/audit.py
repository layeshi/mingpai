"""Checks for the generated movies; optional matching of externally predicted public discards."""

from pathlib import Path
import argparse, json, subprocess
from collections import Counter
import numpy as np
import cv2
from trajectory import Performance
from generate import read, check


def check_back_visibility(candidates, visible):
    """Fail closed on old renders where a whole game has self-occluded backs."""
    if candidates and not visible:
        raise ValueError("整盘牌背均不可见，请检查标注。旧蓝背录像可用 relabel_backs.py 在新目录重新标注")


def validate(job):
    settings = read(job / "settings.json")
    plan = read(job / "plan.json")
    p = Performance(plan)
    width, height, fps = settings["format"]
    video = job / "video.mp4"
    total = settings["frames"]
    assert check(video, total, [width, height, fps])
    timestamps = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "json",
            video,
        ]
    )
    pts = [
        float(f["best_effort_timestamp_time"]) for f in json.loads(timestamps)["frames"]
    ]
    assert (
        len(pts) == total
        and np.max(np.abs(np.array(pts) - np.arange(total) / fps)) < 0.00001
    )
    reader = cv2.VideoCapture(str(video))
    hidden = 0
    back_candidates = visible_backs = 0
    cnt = 0
    med = []
    events = read(job / "events.json")["events"]
    assert Counter(plan["record"]["wall"]) == Counter(list(range(27)) * 4)
    with (job / "frames.jsonl").open() as fp:
        for i, line in enumerate(fp):
            row = json.loads(line)
            assert i == row["frame"] and abs(row["t_ms"] - i * 1000 / fps) < 0.001
            assert abs(row["game_time"] - settings["start"] - i / fps) < 0.00001
            ok, im = reader.read()
            assert ok and im.shape[:2] == (height, width)
            assert [v["id"] for v in row["tiles"]] == list(range(108))
            for q in row["tiles"]:
                k = q["id"]
                kind = plan["record"]["wall"][k]
                assert q["code"] == "WBT"[kind // 9] + str(kind % 9 + 1)
                assert 0 <= q["visible"] <= q["in_frame"] <= 80
                if q["surface"] == "back":
                    back_candidates += int(q["in_frame"] == 80)
                    visible_backs += int(q["visible"] > 0)
                if q["zone"] == "wall" and q["surface"] == "face" and q["visible"]:
                    hidden += 1
                if q["surface"] == "face" and q["visible"] == 80:
                    center = np.mean(q["quad_px"], axis=0).round().astype(int)
                    x, y = center
                    if 0 < x < width and 0 < y < height:
                        med.append(int(im[y, x].mean()))
            # Confirm the stored trajectory was used at the requested offset.
            for k in [
                0,
                50,
                107,
                *[
                    e["tiles"][0]
                    for e in events
                    if e["tiles"] and e["time"] <= i / fps <= e["end"]
                ],
            ]:
                seat, zone, xyz = p.state(k, settings["start"] + i / fps)
                q = row["tiles"][k]
                assert (seat, zone) == (q["seat"], q["zone"]) and np.max(
                    abs(xyz[:3] - q["xyz_cm"])
                ) < 0.001
            cnt += 1
    reader.release()
    assert cnt == total and hidden == 0
    if settings["start"] == 0 and total == round(plan["duration"] * fps):
        check_back_visibility(back_candidates, visible_backs)
    return dict(
        frames=total,
        tiles=108 * cnt,
        rule=plan["config"]["rule"],
        seconds=total / fps,
        public_actions=[e["action"] for e in events],
        wall_faces=hidden,
        clear_centers=len(med),
        median_center_value=float(np.median(med)) if med else None,
    )


def references(job):
    """Separate witnessed face-up discards from off-camera and ambiguous intervals."""
    fps = read(job / "settings.json")["format"][2]
    actions = read(job / "events.json")["events"]
    plays = [e for e in actions if e["action"] == "PLAY" and e["end"] >= 0]
    ref = []
    for e in plays:
        k = e["tiles"][0]
        stop = min(
            [a["time"] for a in actions if a["time"] > e["end"] and k in a["tiles"]]
            + [e["end"] + 1.5]
        )
        ref.append(
            dict(
                seat=e["seat"],
                code=e["code"],
                time=e["end"],
                id=k,
                until=stop,
                seen=0,
                partial=0,
            )
        )
    with (job / "frames.jsonl").open() as fp:
        for line in fp:
            f = json.loads(line)
            t = f["frame"] / fps
            for a in ref:
                if not a["time"] <= t < a["until"]:
                    continue
                q = f["tiles"][a["id"]]
                if q["surface"] == "face" and q["visible"]:
                    a["partial"] += 1
                    if (
                        q["visible"] >= 64
                        and cv2.contourArea(np.float32(q["quad_px"])) >= 320
                    ):
                        a["seen"] += 1
    return ref


def score(ref, pred):
    # Predictions arrive in the order the observer emitted them, time is the estimated event time.
    used = set()
    tally = Counter()
    prev = -1
    for obj in pred:
        cand = [
            (abs(obj["time"] - a["time"]), i)
            for i, a in enumerate(ref)
            if a["seat"] == obj["seat"] and abs(obj["time"] - a["time"]) <= 1.5
        ]
        if not cand:
            tally["extra"] += 1
            continue
        _, i = min(cand)
        a = ref[i]
        if i in used:
            tally["duplicate"] += 1
            continue
        used.add(i)
        if i < prev:
            tally["out_of_order"] += 1
        prev = max(i, prev)
        if not obj.get("code"):
            tally["unknown"] += 1
            continue
        clear = a["seen"] >= 2
        if obj["code"] != a["code"]:
            tally["wrong"] += 1
        elif clear:
            tally["correct_visible"] += 1
        else:
            tally["recovered_or_inferred"] += 1
    clear = sum(a["seen"] >= 2 for a in ref)
    return dict(
        total=len(ref),
        visible=clear,
        unseen=sum(not a["partial"] for a in ref),
        review=sum(a["seen"] < 2 and a["partial"] > 0 for a in ref),
        missed_visible=sum(i not in used and a["seen"] >= 2 for i, a in enumerate(ref)),
        correct_fraction=tally["correct_visible"] / clear if clear else None,
        counts=dict(tally),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("job", type=Path)
    cli.add_argument("--predictions", type=Path)
    a = cli.parse_args()
    report = validate(a.job)
    if a.predictions:
        report["discards"] = score(references(a.job), read(a.predictions))
    print(json.dumps(report, ensure_ascii=False))

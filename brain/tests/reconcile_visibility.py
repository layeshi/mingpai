"""Measure which planned stress events were actually visible, independently of inference."""

import argparse
import json
import sys
from itertools import groupby, pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read, saved
from blind import verify
from reconcile_audit import require
from reconcile_report import batches, check_split, observers, seal
from round_metrics import bag, checkpoints, side


def longest(ids):
    return max((sum(1 for _ in g) for value, g in groupby(ids) if value), default=0)


def measure(index, job, root, current="v15"):
    plan = read(job / "plan.json")
    fps = read(job / "settings.json")["format"][2]
    viewer = plan["config"]["seat"]
    seed = plan["config"]["seed"]
    events = plan["events"]
    calls = [e for e in events if e["action"] in ("CHI", "PENG")]
    shots = plan.get("glances", [])
    fields = {"seed": seed, "index": index, "glances": shots}
    with (job / "frames.jsonl").open() as f:
        frames = [json.loads(line)["tiles"] for line in f]
    points = checkpoints(events, fps, len(frames))

    def table(f):
        return [dict(t, seat=side(t["seat"], viewer)) for t in frames[f]]

    def gap(i, a, b):
        obs = [row[i] for f, row in enumerate(frames) if a <= f / fps <= b]
        return {
            "frames": len(obs),
            "clear": sum(t["visible"] >= 64 and t["in_frame"] == 80 for t in obs),
            "offscreen": sum(not t["in_frame"] for t in obs),
            "partly_hidden": sum(0 <= t["visible"] < t["in_frame"] for t in obs),
            "max_offscreen_s": longest(not t["in_frame"] for t in obs) / fps,
        }

    if index <= 1:
        e = next(e for e in calls if abs(e["end"] - shots[0][0] - 1.2) < 0.01)
        fields.update(
            case="own_pung",
            arrival=[gap(i, e["end"], shots[0][1]) for i in e["tiles"]],
            away=[gap(i, shots[1][0], shots[1][1]) for i in e["tiles"]],
            return_view=[gap(i, shots[2][0], shots[2][1]) for i in e["tiles"]],
        )
    elif index <= 3:
        candidates = []
        for f, e in points.items():
            if e["action"] not in ("CHI", "PENG") or e["end"] + 4 > plan["duration"]:
                continue
            tiles = table(f)
            src = tiles[e["tiles"][0]]
            for t in tiles:
                if t["id"] in e["tiles"] or t["code"] != src["code"]:
                    continue
                if not (
                    t["zone"] == "river"
                    if index == 2
                    else t["zone"] == "hand" and t["seat"] == 0
                ):
                    continue
                track = plan["tracks"][t["id"]]
                if not any(
                    b <= e["end"]
                    and (n + 1 == len(track) or track[n + 1][0] > e["end"] + 2)
                    and z == t["zone"]
                    and side(s, viewer) == t["seat"]
                    for n, (_, b, s, z, *_) in enumerate(track)
                ):
                    continue
                candidates.append((e, t))
        require(candidates, "未找到约定的另一张同名牌")
        e, copy = candidates[0]
        fields.update(
            case="distinct_copy",
            other_id=copy["id"],
            other_zone=copy["zone"],
            other_seat=copy["seat"],
            copy_visibility=gap(copy["id"], e["end"] - 2, e["end"] + 2),
        )
    elif index <= 5:
        e = next(e for e in calls if abs(e["time"] - shots[0][0] - 0.1) < 0.01)
        i = e["tiles"][0]
        fields.update(
            case="turn_during_claim",
            source_before=gap(i, e["time"] - 1, e["time"]),
            transfer=gap(i, e["time"], e["time"] + 1),
            receiver=gap(i, e["time"] + 1, e["end"] + 1),
        )
    elif index == 6:
        a, b = shots[0][:2]
        plays = [e for e in events if e["action"] == "PLAY"]
        e = next(x for x, y in pairwise(plays) if abs(y["end"] + 1 - a) < 0.01)
        i = e["tiles"][0]
        fields.update(
            case="long_absence",
            before=gap(i, e["end"], a),
            away=gap(i, a, b),
            return_view=gap(i, b, plan["duration"]),
        )
    else:
        e = next(e for e in events if e["action"] == "SWAP")

        def hand(f):
            return sum(
                t["zone"] == "hand"
                and t["seat"] == viewer
                and t["in_frame"] == 80
                and t["visible"] >= 64
                for t in frames[f]
            )

        fields.update(
            case="exchange",
            most_clear_on_return=max(
                hand(f)
                for f in range(len(frames))
                if shots[1][0] <= f / fps < shots[1][1]
            ),
        )
    f = next(n for n, action in points.items() if e == action)
    expected = bag(table(f))
    fields.update(action=e["action"], end=e["end"], checkpoint=f, entities=e["tiles"])
    for d, v in observers(current):
        p = root / d / job.name
        require(verify(job / "video.mp4", p)["profile"] == v, "预测版本不符")
        with (p / "tracks.jsonl").open() as fp:
            stream = [json.loads(l)["memory"] for l in fp]
        actual = bag(stream[f]["items"])
        result = {
            "exact": expected == actual,
            "updates": sorted({u["kind"] for row in stream for u in row["updates"]}),
        }
        if index in (2, 3):
            key = copy["zone"], copy["seat"], copy["code"]
            result.update(other_expected=expected[key], other_observed=actual[key])
        if index == 6:
            src = table(f)[i]
            code = src["code"]
            result["extended_frames"] = sum(
                any(
                    t.get("retained_river")
                    and t["code"] == code
                    and t["seat"] == src["seat"]
                    for t in row["items"]
                )
                for row in stream
            )
        if index == 7:
            result["hand_exact"] = all(
                expected[k] == actual[k]
                for k in expected.keys() | actual.keys()
                if k[0] == "hand"
            )
        fields[v] = result
    return fields


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    phase = p.add_mutually_exclusive_group()
    phase.add_argument("--final", action="store_true")
    phase.add_argument("--recheck", action="store_true")
    a = p.parse_args()
    current = "v15c" if a.final else "v15b" if a.recheck else "v15"
    jobs = batches(a.root)
    seal(a.root, jobs, current)
    check_split(jobs, current)
    tests = sorted(
        jobs["stress"], key=lambda j: read(j / "plan.json")["config"]["seed"]
    )
    saved(a.out, [measure(i, j, a.root, current) for i, j in enumerate(tests)])

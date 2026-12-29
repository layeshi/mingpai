"""Offline paired diagnostics. Candidate snapshots are computed before opening labels."""

from collections import Counter
import gzip
import json
import subprocess
import time

import cv2
import numpy as np

from public_audit import checked_inputs, tracks, HOME, read, observations
from public_evidence import ARCHIVE, packed
from public_observer import ENABLED, transforms
from replay_score import bag, decisions, hand, match_plays, public, side
from resume_score import first_gap
from assessment import saved


def fields(cards):
    return [[z, s, c, n] for (z, s, c), n in sorted(cards.items())]


def candidates(job, data, states, game, branch):
    plan = read(job / "plan.json")
    viewer = game["viewer"]
    events = plan["events"]
    moves = decisions(events, viewer, 5)
    mapped = match_plays(moves, data["plays"])
    lack = next(
        (e["code"] for e in events if e["action"] == "LACK" and e["seat"] == viewer), ""
    )
    before = [
        events[i - 1]["action"]
        for i, e in enumerate(events)
        if e["action"] == "PLAY" and e["seat"] == viewer
    ]
    claims = []
    for i, e in enumerate(events):
        if e["action"] not in ("CHI", "PENG"):
            continue
        prev = events[i - 1]
        assert (
            prev["action"] == "PLAY"
            and prev["seat"] == e["source"]
            and prev["tiles"][0] in e["tiles"]
        )
        claims.append(
            (("river", side(prev["seat"], viewer), prev["code"]), e["end"] * 5, i)
        )
    frames = {t["frame"] for t in moves} | {t[branch]["source"] for t in game["turns"]}
    with (job / "frames.jsonl").open("rb") as src:
        true = {
            n: bag(
                dict(t, seat=side(t["seat"], viewer)) for t in json.loads(line)["tiles"]
            )
            for n, line in enumerate(src)
            if n in frames
        }
    rows = []
    for move, t, last in zip(moves, game["turns"], before, strict=True):
        f = move["frame"]
        assert f == t["frame"]
        info = t[branch]
        row = dict(
            frame=f,
            previous=last,
            status=info["status"],
            eligible=info["ok"],
            reported=info["reported"],
            source=info["source"],
        )
        rows.append(row)
        if f not in mapped:
            assert info["status"] == "未定位"
            continue
        p = data["plays"][mapped[f]]
        d = p["candidates"][lack]
        row.update(first_seen_ms=p["ms"], reported_frame=p["frame"])
        assert info["source"] == d.get("frame")
        if not d.get("raw"):
            continue
        at = d["frame"]
        target = true[f] - hand(true[f])
        record = public(d["raw"])
        memory = states[at] - hand(states[at])
        extra = record - target
        missing = target - record
        row.update(
            same_state=true[at] == true[f],
            memory_missing=fields(target - memory),
            memory_extra=fields(memory - target),
            record_missing=fields(missing),
            record_extra=fields(extra),
            correct_hand=Counter(("hand", 0, c) for c in d["raw"]["hand"])
            == hand(true[f]),
            claim_candidates=[
                index for key, end, index in claims if extra[key] and end <= at
            ],
        )
        if row["eligible"]:
            assert row["correct_hand"] and not (missing or extra) and at <= f
    return rows


def run():
    cv2.setNumThreads(1)
    archive = {g["wall"]: g for g in json.load(gzip.open(ARCHIVE / "recent.json.gz"))}
    control = json.load(gzip.open(ARCHIVE.parent / "vision-joint/blind-games.json.gz"))
    ref = {g["wall"]: g for g in control}
    details = []
    times = {k: [] for k in ENABLED}
    durations = Counter()
    for g, item in checked_inputs(False):
        raw, job = tracks(g, item)
        stages = transforms(ENABLED)
        enhanced = bytearray()
        for line in raw.splitlines():
            row = json.loads(line)
            for name, stage in zip(ENABLED, stages, strict=True):
                start = time.perf_counter_ns()
                row = stage.step(row)
                times[name].append((time.perf_counter_ns() - start) / 1e6)
            enhanced.extend(
                json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
            )
        group = dict(
            seed=g["seed"], wall=g["wall"], group=g["group"], viewer=g["viewer"]
        )
        for branch, data, name in (
            ("joint", raw, "control"),
            ("source", bytes(enhanced), "source"),
        ):
            start = time.perf_counter()
            b = json.loads(
                subprocess.check_output(
                    ["node", HOME / "public_stream.cjs", name], input=data
                )
            )[name]
            durations[name] += time.perf_counter() - start
            _, states, _, _, conflict = observations(data, ())
            game = ref[g["wall"]] if name == "control" else archive[g["wall"]]
            group[name] = dict(
                steps=candidates(job, b, states, game, branch),
                issues=first_gap(dict(game, batch=g["batch"]), branch),
                conflicts=conflict,
                frames=len(states),
            )
        details.append(group)
    packed(ARCHIVE / "diagnostics.json.gz", details)
    status = {}
    for name in ("control", "source"):
        regs = [g for g in details if g["group"] == "regular"]
        steps = [(g["seed"], t) for g in regs for t in g[name]["steps"]]
        hints = [(seed, t["frame"]) for seed, t in steps if t.get("claim_candidates")]
        status[name] = dict(
            suspected_unremoved=hints,
            affected_games=len({s for s, _ in hints}),
            no_snapshot=Counter(
                t["previous"] for _, t in steps if t["status"] == "无候选"
            ),
            changed_state=sum(not t.get("same_state", True) for _, t in steps),
            by_viewer={
                str(v): {
                    field: sum(g[name][field] for g in regs if g["viewer"] == v)
                    for field in ("conflicts", "frames")
                }
                for v in range(4)
            },
        )
    perf = {
        k: dict(
            frames=len(v),
            mean_ms=float(np.mean(v)),
            p95_ms=float(np.percentile(v, 95)),
            max_ms=float(max(v)),
            total_seconds=sum(v) / 1000,
        )
        for k, v in times.items()
    }
    output = dict(regular=status, postprocess=perf, book_seconds=dict(durations))
    saved(ARCHIVE / "diagnostics.json", output)
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    run()

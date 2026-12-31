"""Companion replays. Use --ablation --workers 6 for the paired C4 audit."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import resource
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "brain.vision.companion"

from . import manifest, metrics, vision_v24
from .engine import WINDOW, CompanionEngine, smooth_offline, vision

OUT = manifest.ROOT / "build/companion/c2-engine"
BASE = OUT.parent / "c1-baseline/summary.json"
C4 = OUT.parent / "c4-ablation"
WEIGHTS = OUT.parent / "weights"
FULL, FACES = "c4_full_v24", "c4_faces_v24"
THREADS = 2
V24 = {name: WEIGHTS / (name + ".onnx") for name in ("finder_v24", "faces_v24")}
V23 = {name: vision.WEIGHTS / (name + ".onnx") for name in (vision.STRIP, vision.ACTION)}
LEGACY_ROI = vision.HOME / "weights/finder.onnx"


def games(dataset):
    """Use C1's unlocked inputs only. load_manifest also opens locked metadata."""
    if dataset not in ("TRAIN_CAL_CS", "DEV_CS"):
        raise ValueError("unavailable split")
    ref = manifest.event_audit.load_baseline()
    cache = manifest.event_audit.read(manifest.BASELINE)["by_wall"]
    split, _ = manifest.v23_trials.partitions(ref)
    for g in ref:
        row = cache[g["wall"]]
        if any(row[k] != g[k] for k in ("group", "viewer", "clip", "rule", "cohort")) or row[
            "deadlines"
        ] != [t["frame"] for t in g["turns"]]:
            raise ValueError("C1 metadata drift")
        g["observations"] = row["observations"]
    sources = manifest.v23_trials.d.sources(ref)
    entries = []
    for g in ref:
        train = g["wall"] in split["C_train_cal"]
        if g["rule"] != "cs-v1" or train != (dataset == "TRAIN_CAL_CS"):
            continue
        video, tracks, _ = sources[g["clip"]]
        folder = video.parent
        labels = folder / "frames.jsonl"
        if not labels.is_file():
            labels = folder / "frames.jsonl.gz"
        cohort = g["cohort"]
        if cohort == "C":
            cohort = "C_train_cal" if train else "C_heldout_24"
            if g["wall"] not in split[cohort]:
                raise ValueError("unexpected C partition")
        entry = {
            "wall": g["wall"],
            "clip": g["clip"],
            "cohort": cohort,
            "rule": g["rule"],
            "viewer": g["viewer"],
            "group": g["group"],
            "locked": False,
            "video_path": video,
            "tracks_path": tracks,
            "events_path": folder / "events.json",
            "frames_path": labels,
            "turns": [{"frame": t["frame"]} for t in g["turns"]],
        }
        manifest.require_unlocked(entry)
        entries.append(entry)
    expected = (50, 142) if dataset == "TRAIN_CAL_CS" else (36, 107)
    if (len(entries), sum(len(e["turns"]) for e in entries)) != expected:
        raise ValueError("incomplete split")
    return entries


def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def replay(video, tracks, config, stop=None, frontend=None):
    """frontend is a fresh per-game callable (frame, image, anonymous row) -> row."""
    engine = CompanionEngine(**config)
    for row, image in vision.table.stream(video, tracks, stop=stop):
        f = row["frame"]
        raw = {k: row[k] for k in ("frame", "t_ms", "tiles")}
        engine.step(f, image, raw if frontend is None else frontend(f, image, raw))
    return engine


@contextmanager
def _network_audit(mode):
    """Each worker replays one stream at a time. Block unexpected DNN loads before I/O."""
    allowed = set(V23.values()) | {V24["faces_v24"], V24["finder_v24"] if mode == FULL else LEGACY_ROI}
    loaded = []
    original = cv2.dnn.readNetFromONNX

    def checked(path):
        path = Path(path)
        if path not in allowed:
            raise ValueError(f"out-of-arm ONNX load: {path}")
        loaded.append(path)
        return original(str(path))

    cv2.dnn.readNetFromONNX = checked
    try:
        yield loaded
        if set(loaded) != allowed or len(loaded) != len(allowed):
            raise AssertionError(f"incomplete model receipt: {loaded}")
    finally:
        cv2.dnn.readNetFromONNX = original


class _StripROI:
    """Reproduce C2's small strip proposal on cached tracks without loading old Faces."""

    _detect = vision.Reader._detect

    def __init__(self):
        self.finder = cv2.dnn.readNetFromONNX(str(LEGACY_ROI))


def replay_v24(video, *, mode=FULL, tracks=None, hand_zoom=False, stop=None):
    """Pixel entry point. No deadlines, wall identity, state labels or track path in FULL."""
    if mode not in (FULL, FACES) or (tracks is None) != (mode == FULL):
        raise ValueError("wrong frontend or tracks")
    for path in (video, tracks):
        if path and (Path(os.path.abspath(path)).is_relative_to(manifest.BLIND)
                     or Path(path).resolve().is_relative_to(manifest.BLIND)):
            raise ValueError("locked input")
    engine = CompanionEngine()
    engine.vision.v24 = True
    with _network_audit(mode) as loaded:
        faces = vision_v24.FacesV24Net(V24["faces_v24"])
        if mode == FULL:
            finder = vision_v24.FinderV24Net(V24["finder_v24"], faces,
                                            fast_single_pass=True, hand_zoom=hand_zoom)
            stream = vision_v24.raw_video_stream(video, finder, faces, engine=engine, stop=stop)
        else:
            engine.vision.reader = _StripROI()
            stream = vision_v24.rescore_tracks_stream(video, tracks, faces, stop=stop)
        for f, image, row in stream:
            if mode == FULL:
                if engine.vision.reader is not finder or not isinstance(finder, vision_v24.FinderV24Net):
                    raise AssertionError("raw V24 reader replaced")
                engine.vision.stats["raw_frames"] += 1
                engine.vision.stats["zoomed"] += int(finder.last_stats["zoomed"])
            engine.step(f, image, row)
    engine.onnx_loads = [p.name for p in loaded]
    return engine


def _replay(entry, config, factory, stop=None):
    manifest.require_unlocked(entry)
    if factory in (FULL, FACES):
        cv2.setNumThreads(THREADS)
        return replay_v24(entry["video_path"], mode=factory, stop=stop,
                          tracks=entry["tracks_path"] if factory == FACES else None, **config)
    cv2.setNumThreads(1)
    return replay(entry["video_path"], entry["tracks_path"], config, stop=stop,
                  frontend=factory() if factory else None)


def _bytes(engine, stop):
    return json.dumps(
        [
            [engine.trace[i]["live"] for i in range(stop + 1)],
            [a for a in engine.live_calls if a["frame"] <= stop],
        ],
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def _windows(entry):
    events = json.loads(entry["events_path"].read_bytes())["events"]
    return [
        (math.ceil(events[i - 1]["time"] * 5), math.ceil(events[i - 1]["end"] * 5))
        for i, a in enumerate(events)
        if a["action"] == "PLAY" and a["seat"] == entry["viewer"]
    ]


def _autonomous(engine, truth, windows):
    # One-to-one onset matching, never sampling an already stale recommendation.
    matches = []
    for alert in engine.autonomous_turns:
        start = alert["start_frame"]
        target = next(
            (
                t
                for t, (lo, _) in zip(truth["turns"], windows)
                if lo <= start <= t["deadline_frame"]
                and not any(m["deadline"] == t["deadline_frame"] for m in matches)
            ),
            None,
        )
        matches.append(
            dict(
                **alert,
                deadline=target["deadline_frame"] if target else None,
                legal=bool(target and alert["discard"] in target["gt_view"]["hand"]),
                lead=target["deadline_frame"] - start if target else None,
            )
        )
    return matches


def autonomous_turn_metrics(results):
    alerts = [a for game in results for a in game["autonomous"]]
    lead = [a["lead"] for a in alerts if a["lead"] is not None]
    n = sum(g["score"]["total_turns"] for g in results)
    return {
        "triggers": len(alerts),
        "checked_at_onset": sum("in_hand_at_onset" in a for a in alerts),
        "absent_at_onset": sum(a.get("in_hand_at_onset") is False for a in alerts),
        "matched": len(lead),
        "turns": n,
        "legal": sum(a["legal"] for a in alerts),
        "precision": len(lead) / max(1, len(alerts)),
        "recall": len(lead) / max(1, n),
        "mean_lead_frames": sum(lead) / max(1, len(lead)),
        "lead_frames": lead,
    }


def _diff(a, b):
    def items(v):
        return Counter(
            [f"R{s}:{c}" for s, side in enumerate(v["rivers"]) for c in side]
            + [f"M{s}:{''.join(sorted(g))}" for s, side in enumerate(v["melds"]) for g in side]
        )

    x, y = items(a), items(b)
    return {"missing": sorted((y - x).elements()), "extra": sorted((x - y).elements())}


def _diagnostics(engine, truth, score, offline, windows):
    turns = []
    for i, (t, (lo, ready)) in enumerate(zip(truth["turns"], windows, strict=True)):
        f = t["deadline_frame"]
        snapshot = engine.trace[f]
        live = snapshot["live"]
        window = [engine.trace[j] for j in range(ready, f + 1)]
        row = score["turns"][i]
        visible = [w["visible"] for w in window]
        seen = max((len(v) for v in visible), default=0)
        n = max((w["detections"] for w in window), default=0)
        why = row["root_cause"]
        states = Counter()
        for w in window:
            states.update(w["states"])
        if not row["legal"]:
            if not states:
                why = "no hand detections in draw window"
            elif not n:
                why = "no readable hand candidates after action"
            elif t["previous_action"] == "DRAW" and row["missing_tiles"]:
                why = (
                    "occluded draw without strong face evidence"
                    if states["occluded"] and n > seen
                    else "hand detection shortfall"
                    if n < len(t["gt_view"]["hand"])
                    else "face confidence shortfall"
                    if seen < n
                    else "hand reconciliation"
                )
            else:
                why = live["reason"]
        turns.append(
            {
                "frame": f,
                "onset": lo,
                "ready": ready,
                "action": t["previous_action"],
                "diagnosis": why,
                "max_candidates": n,
                "max_confirmed": seen,
                "states": dict(states),
                "previous_code": t["previous_code"],
                "hand_at_deadline": snapshot["visible"],
                "standing": snapshot["resting"],
                "public": _diff(live["view"], t["gt_view"]),
                "offline_public": _diff(offline[i]["view"], t["gt_view"]),
                "healed": any(
                    (truth["turns"][i - 1]["deadline_frame"] if i else -1) < h <= f
                    for h in engine.hand.heals
                ),
            }
        )
    calls = []
    for opp, row in zip(truth["call_opportunities"], score["calls"], strict=True):
        f = opp["landing_frame"]
        slots = [
            s for s in engine.table.plays if f - 2 <= s.confirmed <= opp["window_end_frame"] + WINDOW
        ]
        match = next((s for s in slots if s.code == opp["tile"] and s.seat == opp["from_seat"]), None)
        cause = None
        if row["legal_calls"] and not row["hit"] or row["fp"]:
            if match is None:
                cause = (
                    "seat mismatch"
                    if any(s.code == opp["tile"] for s in slots)
                    else "landing unconfirmed"
                )
            elif match.confirmed < f - 1:
                cause = "premature landing"
            elif match.confirmed > opp["window_end_frame"]:
                cause = "late landing"
            elif sorted(match.hand_at_landing) != opp["gt_viewer_hand"]:
                cause = "standing hand mismatch"
            else:
                cause = "call gate or meld mismatch"
        calls.append(
            dict(
                frame=f,
                end=opp["window_end_frame"],
                seat=opp["from_seat"],
                tile=opp["tile"],
                cause=cause,
                confirmed=match.confirmed if match else None,
                hand=list(match.hand_at_landing) if match else None,
                expected_hand=opp["gt_viewer_hand"],
                **row,
            )
        )
    return turns, calls


def evaluate(job):
    entry, config, factory = job
    start = time.perf_counter()
    engine = _replay(entry, config, factory)
    live_s = time.perf_counter() - start
    # Freeze all live decisions before loading any labels.
    frames = [t["frame"] for t in entry["turns"]]
    prefixes = {f: _bytes(engine, f) for f in frames}
    start = time.perf_counter()
    offline = smooth_offline(engine, frames)
    offline_s = time.perf_counter() - start
    truth = metrics.extract_game_truth(entry)
    if truth["frames"] != len(engine.trace):
        raise ValueError("incomplete replay")
    pred = {
        "live_turns": [engine.trace[f]["live"] for f in frames],
        "live_calls": engine.live_calls,
        "offline_turns": offline,
    }
    score = metrics.score_game(truth, pred)
    # The offline responses have no causal timestamp. Use C1's turn
    # comparison only for scoring their final reconstructed views.
    offline_turns = [
        dict(
            status="play" if p["discard"] else "glimpse_request",
            decision_frame=p["deadline_frame"],
            source_frame=p["deadline_frame"],
            reason="offline only",
            confidence=0.0,
            **p,
        )
        for p in offline
    ]
    offline_score = metrics.score_game(
        dict(truth, call_opportunities=[]), {"live_turns": offline_turns, "live_calls": []}
    )
    windows = _windows(entry)
    diagnostics, audit = _diagnostics(engine, truth, score, offline, windows)
    return {
        "clip": entry["clip"],
        "score": score,
        "prediction": pred,
        "diagnostics": diagnostics,
        "call_audit": audit,
        "autonomous": _autonomous(engine, truth, windows),
        "prefixes": prefixes,
        "offline_score": offline_score,
        "plays": [
            {
                "first": s.first,
                "frame": s.confirmed,
                "code": s.code,
                "seat": s.seat,
                "empty": s.empty,
                "taken": s.taken,
            }
            for s in engine.table.plays
        ],
        "packs": [
            {"seat": p.seat, "group": p.group, "start": p.start, "confirmed": p.confirmed,
             "corrected": p.corrected, "provisional": p.provisional}
            for p in engine.packs
        ],
        "runtime": {
            "reader": type(engine.vision.reader).__name__,
            "onnx_loads": getattr(engine, "onnx_loads", []),
            "child_peak_rss_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss /
                                 (2**20 if sys.platform == "darwin" else 1024),
            "pid": os.getpid(),
            "frames": len(engine.trace),
            "live_s": live_s,
            "offline_s": offline_s,
            "peak_rss_mb": _rss(),
            "samples": dict(engine.vision.stats),
            "actions": len(engine.vision.action.ms) if engine.vision.action else 0,
        },
    }


def _prefix(job):
    entry, config, factory, turn, expected = job
    f = turn["frame"]
    engine = _replay(entry, config, factory, stop=f)
    actual = _bytes(engine, f)
    if engine.last != f or actual != expected:
        raise AssertionError(f"noncausal prefix {entry['clip']} at {f}")
    return {
        "clip": entry["clip"],
        "frame": f,
        "action": turn["action"],
        "healed": turn["healed"],
        "frames": f + 1,
        "calls": len(engine.live_calls),
        "identical": True,
        "sha256": hashlib.sha256(actual).hexdigest(),
        "expected_sha256": hashlib.sha256(expected).hexdigest(),
        "reader": type(engine.vision.reader).__name__,
        "onnx_loads": getattr(engine, "onnx_loads", []),
        "rescued": turn.get("rescued", False),
        "pid": os.getpid(),
        "peak_rss_mb": _rss(),
    }


def _checks(entries, results, config, factory):
    options = [(e, r, t) for e, r in zip(entries, results) for t in r["diagnostics"]]
    selected = []
    if factory == FULL:
        # Cover all rescues, then guarantee a claim and a repair even if
        # they occurred at different deadlines in the same game.
        def add(entry, result, turn):
            selected.append((entry, config, factory, turn, result["prefixes"][turn["frame"]]))

        for e, r, t in options:
            if t.get("rescued"):
                add(e, r, t)
        for predicate in (lambda t: t["action"] == "CHI", lambda t: t["healed"]):
            if not any(predicate(job[3]) for job in selected):
                match = next((opt for opt in options if predicate(opt[2])), None)
                if match:
                    add(*match)
    for check, limit in (
        (lambda t: t["action"] == "CHI", 3),
        (lambda t: t["healed"], 6),
        (lambda t: t["action"] == "PENG", 9),
        (lambda t: True, 12),
    ):
        for entry, result, turn in options:
            if check(turn) and not any(entry == job[0] for job in selected):
                selected.append((entry, config, factory, turn, result["prefixes"][turn["frame"]]))
                if len({job[0]["clip"] for job in selected}) >= 12:
                    return selected
                if len({job[0]["clip"] for job in selected}) >= limit:
                    break
    return selected


def _runtime(results, proofs, workers, elapsed):
    rows = [r["runtime"] for r in results]
    peaks, samples = {}, Counter()
    for r in rows + proofs:
        key = str(r["pid"])
        peaks[key] = max(peaks.get(key, 0), r["peak_rss_mb"])
        samples.update(r.get("samples", {}))
    frames = sum(r["frames"] for r in rows)
    live = sum(r["live_s"] for r in rows)
    offline = sum(r["offline_s"] for r in rows)
    return {
        "workers": workers,
        "elapsed_s": elapsed,
        "frames": frames,
        "live_s": live,
        "offline_s": offline,
        "ms_per_frame": live * 1000 / frames,
        "offline_ms_per_frame": offline * 1000 / frames,
        "peak_rss_mb": max(peaks.values()),
        "child_peak_rss_mb": max(r["child_peak_rss_mb"] for r in rows),
        "worker_peak_rss_mb": peaks,
        "samples": dict(samples),
        "action_samples": sum(r["actions"] for r in rows),
    }


def _offline_scores(results):
    # Reuse exactly the same C1 legal / B10 / shanten denominators.
    return metrics.aggregate_scores(r["offline_score"] for r in results)


def report(summary, results):
    rt, auto = summary["runtime"], summary["autonomous_turns"]
    rows = [
        f"# Companion C2 · {summary['dataset']}",
        "",
        (
            "Live samples use the last frame before discard motion. Offline uses future observations. "
            "Only v23_unpaused emitted calls in C1. Dashes mark silent controls and offline replay."
        ),
        "",
        (
            "| Mode | Legal | Illegal | Optimal / playable | Optimal / all | No shanten loss | "
            "Mean outs lost | Hand | Board | Public F1 | Persistence | Calls | FP | Spurious | Frames |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, arm in summary["arms"].items():
        a = arm["all"]
        line = (
            f"| {name} | {a['legal_plays']}/{a['total_turns']} ({a['legal_playable_coverage']:.2%}) "
            f"| {a['illegal_plays']} | {a['conditional_optimal_rate']:.2%} "
            f"| {a['unconditional_optimal_rate']:.2%} | {a['conditional_zero_shanten_rate']:.2%} "
            f"| {a['mean_ukeire_loss']:.3f} | {a['hand_exact_rate']:.2%} "
            f"| {a['board_exact_rate']:.2%} | {a['mean_public_f1']:.4f} "
            f"| {a['mean_persistence_turns']:.2f} |"
        )
        if name not in ("c2_live", "v23_unpaused"):
            line += " — | — | — | — |"
        else:
            line += (
                f" {a['call_hits']}/{a['positive_opps']} | {a['call_fp_on_negative']}/{a['negative_opps']} "
                f"| {a['spurious_calls']} | {a['mean_call_latency_frames'] or 0:.2f} |"
            )
        rows.append(line)
    rows += [
        "",
        "## Cohorts",
        "",
        "| Cohort | Games | Turns | Legal | Illegal | Optimal | Board | Calls | Offline board |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, a in summary["arms"]["c2_live"].items():
        if not a["games"]:
            continue
        rows.append(
            f"| {key} | {a['games']} | {a['total_turns']} | {a['legal_plays']} | {a['illegal_plays']} "
            f"| {a['optimal_matches']} | {a['board_exact_rate']:.2%} | {a['call_hits']}/{a['positive_opps']} "
            f"| {a['offline_board_exact_rate']:.2%} |"
        )
    rows += [
        "",
        "## Turn audit",
        "",
        (
            "Each row shows a live or offline error. R denotes a river and M a meld. "
            "The counts cover action completion through the deadline."
        ),
        "",
        (
            "| Game / frame | Action | Max candidates / confirmed | Live diagnosis | Hand missing / extra | "
            "Public missing / extra | Offline hand / public |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        for d, t, o in zip(r["diagnostics"], r["score"]["turns"], r["score"]["offline"]):
            if t["board_exact"] and t["optimal"] and o["board_exact"] and o["b10_optimal"]:
                continue
            diff, od = d["public"], d["offline_public"]
            rows.append(
                f"| {r['clip']} / {d['frame']} | {d['action']} {d['previous_code']} [{d['ready']}, {d['frame']}] | {d['max_candidates']} / {d['max_confirmed']} "
                f"| {d['diagnosis'] or 'see board'} | {t['missing_tiles']} / {t['extra_tiles']} "
                f"| {diff['missing']} / {diff['extra']} | "
                f"{o['missing_tiles']} +{o['extra_tiles']} / {od['missing']} +{od['extra']} |"
            )
    a = summary["arms"]["c2_live"]["all"]
    off = summary["arms"]["c2_offline"]["all"]
    rows += [
        "",
        "## Offline reconstruction",
        "",
        (
            f"Reconstructed {off['total_turns'] - off['board_errors']}/{off['total_turns']} exact boards. "
            f"Offline B10 matched {off['optimal_matches']}/{off['b10_applicable_turns']}. "
            "Reverse track votes and post-discard hands are isolated from the live responses."
        ),
        "",
        "## Live call audit",
        "",
        f"Exact sets {a['call_exact_hits']}/{a['positive_opps']}. "
        + ", ".join(f"{k} {v['hits']}/{v['opportunities']}" for k, v in a["call_by_type"].items()),
        "",
        (
            "The audit below lists missed or incomplete sets, false positives and unmatched alerts. "
            "All opportunities and timestamps are in details.json."
        ),
        "",
    ]
    for r in results:
        for c in r["call_audit"]:
            if c["fp"] or (c["legal_calls"] and not c["exact"]):
                rows.append(
                    f"- {r['clip']} [{c['frame']}, {c['end']}] seat {c['seat']} {c['tile']} "
                    f"{c['legal_calls']} · {c['cause'] or 'partial'} · confirmed {c['confirmed']}"
                )
        for c in r["score"]["spurious_alerts"]:
            rows.append(f"- {r['clip']} unmatched {c}")
    proofs = summary["prefix_checks"]
    rows += [
        "",
        "## Autonomous turns",
        "",
        (
            f"{auto['matched']}/{auto['triggers']} precision ({auto['precision']:.2%}), "
            f"{auto['matched']}/{auto['turns']} recall ({auto['recall']:.2%}), "
            f"{auto['legal']} legal initial suggestions among matches. "
            f"Mean lead {auto['mean_lead_frames']:.2f} frames at 5 Hz. "
            "One onset per viewer draw or claim, from action start through the pre-motion deadline."
        ),
        "",
        "## Causality and cost",
        "",
        (
            f"{len(proofs)} independent truncated replays. Every frame's entire live response and the "
            "ordered alert stream were byte-compared as canonical JSON. Digests are in summary.json."
        ),
        "",
    ]
    for p in proofs:
        rows.append(
            f"- {p['clip']} through {p['frame']} · {p['action']} · healed {p['healed']} · identical"
        )
    rows += [
        "",
        (
            f"{rt['frames']} frames, {rt['workers']} workers. Summed replay time per frame "
            f"{rt['ms_per_frame']:.2f} ms including video decode and cached track I/O, plus "
            f"{rt['offline_ms_per_frame']:.3f} ms offline. Frontend detection cost is excluded. "
            f"Elapsed including scoring and prefix replays {rt['elapsed_s']:.1f} s."
        ),
        "",
        "Peak worker RSS in MiB",
        "",
    ]
    rows.extend(f"- PID {k} · {v:.1f}" for k, v in rt["worker_peak_rss_mb"].items())
    return "\n".join(rows) + "\n"


def run(dataset="DEV_CS", workers=6, config=None, factory=None, name=""):
    config = config or {}
    entries = games(dataset)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(evaluate, [(e, config, factory) for e in entries]))
        checks = _checks(entries, results, config, factory)
        proofs = list(pool.map(_prefix, checks))
    if (
        len(proofs) < 10
        or not any(p["action"] == "CHI" for p in proofs)
        or not any(p["healed"] for p in proofs)
    ):
        raise AssertionError("insufficient prefix coverage")
    for r in results:
        del r["prefixes"]
    runtime = _runtime(results, proofs, workers, time.perf_counter() - start)
    arms = {}
    if dataset == "DEV_CS":
        baseline = json.loads(BASE.read_bytes())
        if baseline["dataset"] != dataset:
            raise ValueError("baseline split mismatch")
        arms.update(baseline["arms"])
    arms["c2_live"] = metrics.aggregate_scores(r["score"] for r in results)
    arms["c2_offline"] = _offline_scores(results)
    summary = {
        "dataset": dataset,
        "arms": arms,
        "runtime": runtime,
        "opencv": cv2.__version__,
        "config": config,
        "engine_sha256": _sha(Path(__file__).with_name("engine.py")),
        "prefix_checks": proofs,
        "autonomous_turns": autonomous_turn_metrics(results),
    }
    folder = (C4 / "c2-replay" / name).resolve()
    if not folder.is_relative_to((C4 / "c2-replay").resolve()):
        raise ValueError("out of scope")
    folder.mkdir(parents=True, exist_ok=True)
    for key, data in (("details", results), ("summary", summary)):
        (folder / (key + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (folder / "report.md").write_text(report(summary, results))
    print(
        json.dumps(
            {
                "live": arms["c2_live"]["all"],
                "runtime": runtime,
                "autonomous": summary["autonomous_turns"],
                "prefixes": len(proofs),
            },
            indent=2,
        )
    )
    return summary


LIVE = ("v21_strict", "v21_unpaused", "v23_strict", "v23_unpaused", "c2_live", FACES, FULL)
DEV_LIMITS = {
    "legal_playable_coverage": (">=", 0.92),
    "illegal_play_rate": ("<=", 0.01),
    "conditional_optimal_rate": (">=", 0.90),
    "unconditional_optimal_rate": (">=", 0.84),
    "conditional_zero_shanten_rate": (">=", 0.96),
    "call_recall": (">=", 0.85),
    "call_fp_rate": ("<=", 0.03),
    "mean_persistence_turns": ("<=", 1.2),
}


def dev_gates(score):
    """The eight live criteria. Memory and offline reconstruction are reported separately."""
    gates = {}
    for key, (op, limit) in DEV_LIMITS.items():
        value = score[key]
        if not math.isfinite(value) or value < 0 or (key != "mean_persistence_turns" and value > 1):
            raise ValueError(f"invalid metric {key}")
        passed = value >= limit if op == ">=" else value <= limit
        gates[key] = dict(value=value, comparison=op, threshold=limit, passed=passed)
    return gates


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipts(entries):
    protected = [g["wall"] for g in entries if g["cohort"] in manifest.COHORTS]
    for model, path in V24.items():
        meta = vision_v24.verify_weight_receipt(path, model)
        vision_v24.validate_partitions(meta, protected)
    for name in V23:
        vision.metadata(name)
    return dict(onnx_sha256={k: _sha(p) for k, p in {**V24, **V23}.items()},
                b10_sha256=_sha(metrics.lesson.BINARY),
                regions_sha256=_sha(vision_v24.regions.WEIGHTS),
                calibration={k: json.loads(p.with_suffix(".meta.json").read_bytes())[field]
                             for k, p, field in (("temperature", V24["faces_v24"], "temperature"),
                                                 ("threshold", V24["finder_v24"], "threshold"))})


def verify_pairing(entries, rows):
    if len({g["clip"] for g in entries}) != len(entries):
        raise ValueError("duplicate input game")
    for game, r in zip(entries, rows, strict=True):
        score = r["score"]
        if (game["clip"] != r["clip"] or
                any(game[k] != score[k] for k in ("clip", "cohort", "group")) or
                [t["frame"] for t in game["turns"]] != [t["deadline_frame"] for t in score["turns"]]):
            raise ValueError("mismatched paired replay")


def _controls(entries, receipt):
    """Verify the frozen summaries by re-scoring every archived prediction on C1 truth."""
    paths = [BASE, BASE.with_name("details.json"), OUT / "summary.json", OUT / "details.json"]
    c1, games1, c2, games2 = [json.loads(p.read_bytes()) for p in paths]
    if (c1["dataset"] != "DEV_CS" or c2["dataset"] != "DEV_CS"
            or c1["b10_sha256"] != receipt["b10_sha256"]
            or c1["onnx_sha256"] != {k: receipt["onnx_sha256"][k] for k in V23}
            or any(c2["arms"][k] != c1["arms"][k] for k in LIVE[:4])):
        raise ValueError("control receipt mismatch")
    verify_pairing(entries, games2)
    arms = {k: c1["arms"][k] for k in LIVE[:4]}
    arms["c2_live"] = c2["arms"]["c2_live"]
    for key, summary in arms.items():
        scores = []
        for a, b in zip(games1, games2, strict=True):
            truth = a["truth"]
            run = b if key == "c2_live" else a["arms"][key]
            score = metrics.score_game(truth, run["prediction"])
            if truth["clip"] != b["clip"] or score["turns"] != run["score"]["turns"]:
                raise ValueError("historical prediction drift")
            scores.append(score)
        if metrics.aggregate_scores(scores) != summary:
            raise ValueError(f"control summary drift: {key}")
    return arms, games2, [g["truth"] for g in games1], {
        str(p.relative_to(manifest.ROOT)): _sha(p) for p in paths
    }


def _visibility(entry, result):
    """Post-score evidence from physical IDs, never inferred from detector absence."""
    events = json.loads(entry["events_path"].read_bytes())["events"]
    actions = [events[i-1] for i, a in enumerate(events)
               if a["action"] == "PLAY" and a["seat"] == entry["viewer"]]
    windows = {}
    onsets = {a["start_frame"]: a for a in result["autonomous"]}
    for d, action in zip(result["diagnostics"], actions, strict=True):
        for i in range(d["onset"], d["frame"] + 1):
            windows[i] = (d, action)
    path = entry["frames_path"]
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        for i, line in enumerate(stream):
            if i not in windows and i not in onsets:
                continue
            row = json.loads(line)
            if row["frame"] != i:
                raise ValueError("misaligned visibility audit")
            hand = [t for t in row["tiles"] if t["seat"] == entry["viewer"] and t["zone"] == "hand"]
            if i in onsets:
                alert = onsets[i]
                alert["physical_hand"] = sorted(t["code"] for t in hand)
                alert["in_hand_at_onset"] = alert["discard"] in alert["physical_hand"]
            if i not in windows:
                continue
            d, action = windows[i]
            target = ([t for t in row["tiles"] if t["id"] in action["tiles"]]
                      if action["action"] == "DRAW" else hand)
            if action["action"] == "DRAW" and len(target) != 1:
                raise ValueError("missing physical draw")
            d.setdefault("physical", []).append(dict(
                frame=i, hand_in_frame=sum(t["in_frame"] > 0 for t in hand),
                hand_visible=sum(t["visible"] > 0 for t in hand),
                target_in_frame=max((t["in_frame"] for t in target), default=0),
                target_visible=max((t["visible"] for t in target), default=0)))
    if any("in_hand_at_onset" not in a for a in result["autonomous"]):
        raise ValueError("missing autonomous trigger frame")
    for d in result["diagnostics"]:
        rows = d["physical"]
        if len(rows) != d["frame"] - d["onset"] + 1:
            raise ValueError("incomplete visibility audit")
        for label, subset in (("action", rows), ("settled", [r for r in rows if r["frame"] >= d["ready"]])):
            inside = max((r["target_in_frame"] for r in subset), default=0)
            visible = max((r["target_visible"] for r in subset), default=0)
            status = ("no frames" if not subset else "out of FOV" if not inside else
                      "fully occluded" if not visible else "in frame")
            d[label + "_visibility"] = dict(status=status, peak_in_frame=inside, peak_visible=visible)


def run_arm(entries, mode, workers, hand_zoom=False, *, controls=None, prove=False):
    """Fresh models for each game and prefix. Only the evaluator sees paired reference turns."""
    if mode not in (FULL, FACES) or (mode == FACES and hand_zoom) or (prove and mode != FULL):
        raise ValueError("incompatible arm options")
    if controls is not None:
        verify_pairing(entries, controls)
    config = {"hand_zoom": hand_zoom}
    start = time.perf_counter()
    proofs = []
    results = [None] * len(entries)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(evaluate, (entry, config, mode)): i for i, entry in enumerate(entries)}
        for count, future in enumerate(as_completed(tasks), 1):
            i = tasks[future]
            r = results[i] = future.result()
            if controls is not None:
                for d, t, old in zip(r["diagnostics"], r["score"]["turns"],
                                     controls[i]["score"]["turns"], strict=True):
                    d["rescued"] = t["legal"] and not old["legal"]
            print(f"{mode} {count}/{len(entries)} {r['clip']} "
                  f"{r['runtime']['frames']} frames in {r['runtime']['live_s']:.2f}s", flush=True)
        batch_s = time.perf_counter() - start
        verify_pairing(entries, results)
        if prove:
            checks = _checks(entries, results, config, mode)
            for proof in pool.map(_prefix, checks):
                proofs.append(proof)
                print(f"Raw prefixes {len(proofs)}/{len(checks)} identical", flush=True)
            if (len(proofs) < 10 or not any(p["action"] == "CHI" for p in proofs)
                    or (any(d["healed"] for r in results for d in r["diagnostics"])
                        and not any(p["healed"] for p in proofs))
                    or (any(d.get("rescued") for r in results for d in r["diagnostics"])
                        and not any(p["rescued"] for p in proofs))):
                raise AssertionError("insufficient raw prefix coverage")
    runtime = _runtime(results, proofs, workers, time.perf_counter() - start)
    runtime["batch_with_scoring_s"] = batch_s
    runtime["batch_fps"] = runtime["frames"] / batch_s
    for e, r in zip(entries, results, strict=True):
        del r["prefixes"]
        _visibility(e, r)
    if mode == FULL and (runtime["samples"]["raw_frames"] != runtime["frames"] or
                         any(x["reader"] != "FinderV24Net"
                             for x in [r["runtime"] for r in results] + proofs)):
        raise AssertionError("raw reader coverage")
    return results, runtime, proofs


def _save(folder, summary, details):
    if not folder.resolve().is_relative_to(C4.resolve()):
        raise ValueError("out of scope")
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (("details", details), ("summary", summary)):
        (folder / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    (folder / "report.md").write_text(c4_report(summary, details))


def _arm_summary(arms, name, results):
    arms[name] = metrics.aggregate_scores(r["score"] for r in results)
    arms[name + "_offline"] = _offline_scores(results)


def run_c4(dataset="DEV_CS", workers=6, mode="ablation", hand_zoom=False, *, sample=False):
    if mode not in (FULL, FACES, "ablation") or dataset not in ("DEV_CS", "TRAIN_CAL_CS"):
        raise ValueError("C4 supports unlocked splits only")
    dev = dataset == "DEV_CS"
    if sample and (dev or mode != FULL):
        raise ValueError("training sample requires TRAIN_CAL_CS raw mode")
    entries = games(dataset)
    receipt = receipts(entries)
    source_paths = (Path(__file__), Path(vision_v24.__file__), Path(__file__).with_name("engine.py"))
    source_hashes = {p.name: _sha(p) for p in source_paths}
    controls, truths = None, None
    arms, details, runtimes, auto, proofs, sources = {}, {}, {}, {}, [], {}
    if dev:
        arms, controls, truths, sources = _controls(entries, receipt)
    else:
        controls = json.loads((OUT / "train/details.json").read_bytes())
        verify_pairing(entries, controls)
        if sample:
            pairs = training_sample()
            # Include one previously clean regular opening claim for a sanity check.
            pairs.append(next((g, r) for g, r in zip(entries, controls, strict=True)
                              if g["group"] == "regular" and (g, r) not in pairs
                              and r["diagnostics"] and r["diagnostics"][0]["action"] == "CHI"))
            entries, controls = zip(*pairs, strict=True)
        arms["c2_live"] = metrics.aggregate_scores(r["score"] for r in controls)
    modes = (FULL, FACES) if mode == "ablation" and dev else (FULL,) if mode == "ablation" else (mode,)
    if FACES in modes:
        sources[str(LEGACY_ROI.relative_to(manifest.ROOT))] = _sha(LEGACY_ROI)
    for name in modes:
        results, runtime, checks = run_arm(entries, name, workers, name == FULL and hand_zoom,
                                           controls=controls, prove=dev and name == FULL)
        if truths is not None:
            for truth, r in zip(truths, results, strict=True):
                if (truth["frames"] != r["runtime"]["frames"] or
                        metrics.score_game(truth, r["prediction"]) != r["score"]):
                    raise ValueError("C1 truth or denominator mismatch")
        _arm_summary(arms, name, results)
        runtimes[name], details[name] = runtime, results
        auto[name] = autonomous_turn_metrics(results)
        proofs.extend(checks)
        if dev and mode == "ablation":
            checkpoint = C4 / "runs"
            checkpoint.mkdir(parents=True, exist_ok=True)
            (checkpoint / (name + ".json")).write_text(json.dumps(
                dict(runtime=runtime, results=results, proofs=checks, **receipt), allow_nan=False))
        print(name, json.dumps(arms[name]["all"]), flush=True)
    if receipts(entries) != receipt:
        raise ValueError("weights changed during evaluation")
    if dev and mode == "ablation":
        arms = {k: arms[k] for k in (*LIVE, FACES + "_offline", FULL + "_offline")}
        for k in LIVE:
            a = arms[k]["all"]
            if (a["games"], a["total_turns"], a["total_opponent_discards"]) != (36, 107, 282):
                raise ValueError("incomplete paired ablation")
    gates = dev_gates(arms[FULL]["all"]) if dev and FULL in modes else {}
    primary = modes[0]
    memory_ok = max(r["peak_rss_mb"] + r["child_peak_rss_mb"] for r in runtimes.values()) <= 4096
    summary = dict(dataset=dataset, mode=mode, opencv=cv2.__version__, arms=arms,
                   config=dict(fast_single_pass=True, hand_zoom=hand_zoom, opencv_threads=THREADS,
                               strip=True, action=True, soft=True, window=WINDOW),
                   runtime=runtimes[primary], runtime_by_arm=runtimes, prefix_checks=proofs,
                   autonomous_turns=auto[primary], autonomous_by_arm=auto, sources_sha256=sources,
                   gates=gates, memory_pass=memory_ok, **receipt)
    if source_hashes != {p.name: _sha(p) for p in source_paths}:
        raise ValueError("source files changed during evaluation")
    summary["source_sha256"] = source_hashes
    if gates:
        summary["dev_pass"] = all(g["passed"] for g in gates.values())
        summary["ready_for_freeze_review"] = (mode == "ablation" and summary["dev_pass"] and memory_ok
                                              and len(proofs) >= 10 and not auto[FULL]["absent_at_onset"])
    folder = C4 if dev else C4 / "train"
    if sample:
        folder = C4 / "train-sample"
        summary["selection"] = "C2 board errors or call misses plus first clean regular opening CHI"
    if mode != "ablation":
        folder /= mode + ("-zoom" if hand_zoom else "")
    if dev and mode == "ablation":
        validate_ablation(summary, details)
        _context(summary, entries, truths)
    _save(folder, summary, details)
    return summary


def _scores_table(arms):
    lines = [
        "| Arm | Legal | Illegal / issued | B10 / issued | B10 / all | No loss / issued | "
        "Mean outs lost | Exact hand | Exact board | Public F1 | Persistence | Calls | FP | Unmatched |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in arms.items():
        a = data["all"]
        calls = (f"{a['call_hits']}/{a['positive_opps']} | "
                 f"{a['call_fp_on_negative']}/{a['negative_opps']} | {a['spurious_calls']}"
                 if name in ("v23_unpaused", "c2_live", FULL, FACES) else "— | — | —")
        lines.append(
            f"| {name} | {a['legal_plays']}/{a['total_turns']} ({a['legal_playable_coverage']:.2%}) "
            f"| {a['illegal_plays']}/{a['playable_turns']} | {a['conditional_optimal_rate']:.2%} "
            f"| {a['unconditional_optimal_rate']:.2%} | {a['conditional_zero_shanten_rate']:.2%} "
            f"| {a['mean_ukeire_loss']:.3f} | {a['hand_exact_rate']:.2%} | {a['board_exact_rate']:.2%} "
            f"| {a['mean_public_f1']:.4f} | {a['mean_persistence_turns']:.3f} | {calls} |")
    return lines


def _audit_rows(summary, name, results):
    a = summary["arms"][name]["all"]
    auto = summary["autonomous_by_arm"][name]
    lines = [
        f"### {name}", "",
        f"Autonomous onsets matched {auto['matched']}/{auto['triggers']} triggers "
        f"({auto['precision']:.2%} precision) and {auto['matched']}/{auto['turns']} turns "
        f"({auto['recall']:.2%} recall). {auto['legal']} matched first suggestions were legal. "
        f"Mean lead was {auto['mean_lead_frames']:.2f} frames at 5 Hz. "
        f"At the actual trigger frames, {auto['absent_at_onset']}/{auto['checked_at_onset']} "
        "suggestions were absent from the physical viewer hand. This additional check includes "
        "unmatched triggers.", "",
        f"Live alerts matched {a['call_hits']}/{a['positive_opps']} opportunities, "
        f"including {a['call_exact_hits']} exact sets. Negative-window FP "
        f"{a['call_fp_on_negative']}/{a['negative_opps']}. Unmatched alerts {a['spurious_calls']}. "
        f"Mean latency {(a['mean_call_latency_frames'] or 0):.2f} frames. "
        + ", ".join(f"{k} {v['hits']}/{v['opportunities']}" for k, v in a["call_by_type"].items())
        + ". A 0/0 type has no test cases.", "",
        "| Clip / deadline | Action | Candidates / confirmed | Target visibility, action → settled | "
        "Live discard / best | Diagnosis | Hand missing / extra | Public missing / extra | Offline exact |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]
    alerts = []
    for r in results:
        for d, t, o in zip(r["diagnostics"], r["score"]["turns"], r["score"]["offline"], strict=True):
            if (t["board_exact"] and t["optimal"] and o["board_exact"] and o["b10_optimal"]
                    and not d.get("rescued")):
                continue
            vis = " → ".join(f"{v['status']} ({v['peak_visible']}/80)"
                             for v in (d["action_visibility"], d["settled_visibility"]))
            reason = "rescued vs C2" if d.get("rescued") else d["diagnosis"] or "board or offline error"
            lines.append(
                f"| {r['clip']} / {d['frame']} | {d['action']} {d['previous_code']} "
                f"| {d['max_candidates']} / {d['max_confirmed']} | {vis} "
                f"| {t['discard'] or 'glimpse'} / {t['best']} | {reason} "
                f"| {t['missing_tiles']} / {t['extra_tiles']} "
                f"| {d['public']['missing']} / {d['public']['extra']} | {o['board_exact']} |")
        for c in r["call_audit"]:
            if c["fp"] or (c["legal_calls"] and not c["exact"]):
                alerts.append(f"- {r['clip']} [{c['frame']}, {c['end']}] seat {c['seat']} {c['tile']} "
                              f"expected {c['legal_calls']}, got {[a['calls'] for a in c['alerts']]}, "
                              f"{c['cause'] or 'partial set'}, confirmed {c['confirmed']}.")
        for c in r["score"]["spurious_alerts"]:
            alerts.append(f"- {r['clip']} unmatched alert at {c['frame']}, seat {c['from_seat']} "
                          f"{c['tile']} {c['calls']}.")
        for t in r["autonomous"]:
            if not t["legal"] or not t["in_hand_at_onset"]:
                alerts.append(f"- {r['clip']} onset {t['start_frame']} suggested {t['discard']}, "
                              f"matched deadline {t['deadline']}, physically held {t['in_hand_at_onset']}.")
    return lines + ["", "Call and onset exceptions", ""] + (alerts or ["None."]) + [""]


def c4_report(summary, details):
    arms, gates, proofs = summary["arms"], summary["gates"], summary["prefix_checks"]
    live = {k: v for k, v in arms.items() if k in LIVE}
    offline = {k: v for k, v in arms.items() if k not in LIVE}
    lines = [f"# Companion C4 · {summary['dataset']}", ""]
    if "selection" in summary:
        lines += [f"Selection includes {summary['selection']}. This is a training subset.", ""]
    if gates:
        lines += [f"**DEV_CS {'PASS' if summary['dev_pass'] else 'FAIL'}** · "
                  f"{sum(g['passed'] for g in gates.values())}/8 live gates. "
                  f"Memory {'PASS' if summary['memory_pass'] else 'FAIL'}. "
                  "Blind evaluation remains locked.", ""]
    lines += ["## Paired live decisions", "",
              "C1 and C2 use archived predictions. C4 Faces reclassifies cached geometry, retaining "
              "C2’s small strip detector. C4 Full starts from MP4 pixels. Both use the updated engine, "
              "so the C2 to Faces delta also includes engine changes. Silent arms have dashes. "
              "Decision quality uses the frozen C1 denominators. Persistence counts consecutive "
              "hand or public board errors from each wrong turn.", ""]
    lines += _scores_table(live)
    if "engine_control" in summary:
        c = summary["engine_control"]
        lines += ["", "### Separate matched-engine check", "",
                  f"The current engine on unchanged legacy tracks produced {c['legal_plays']} legal "
                  f"plays and {c['call_hits']} call hits. {c['equal_scores']}/{c['games']} per-game "
                  "scores matched archived C2. Relative to this control, Faces changed legal plays by "
                  f"{live[FACES]['all']['legal_plays'] - c['legal_plays']:+d} and call hits by "
                  f"{live[FACES]['all']['call_hits'] - c['call_hits']:+d}. "
                  "This control is outside the seven live arms."]
    if gates:
        lines += ["", "### Paired changes in legal coverage", ""]
        for name, rows in details.items():
            recoveries = [(r["clip"], d["frame"]) for r in rows for d in r["diagnostics"]
                          if d.get("rescued")]
            lost = len(recoveries) + live["c2_live"]["all"]["legal_plays"] - live[name]["all"]["legal_plays"]
            lines.append(f"- {name} recovered {len(recoveries)} C2 misses and lost {lost} C2 legal turns.")
    lines += ["", "## Bidirectional reconstruction", "",
              "The smoother may use later frames. No offline decision contributes to a live score.", ""]
    lines += _scores_table(offline)
    if gates:
        lines += ["", "## DEV_CS gates for the raw pipeline", "",
                  "| Metric | Value | Required | Verdict |", "|---|---:|---:|---|"]
        for k, g in gates.items():
            fmt = ".3f" if k == "mean_persistence_turns" else ".2%"
            lines.append(f"| {k} | {g['value']:{fmt}} | {g['comparison']} {g['threshold']:{fmt}} "
                         f"| {'PASS' if g['passed'] else 'FAIL'} |")
    lines += ["", "## Cohorts", "",
              "| Slice | Games | Turns | " + " | ".join(live) + " |",
              "|---|---:|---:|" + "---:|" * len(live)]
    for key, a in next(iter(live.values())).items():
        if a["games"]:
            lines.append(f"| {key} | {a['games']} | {a['total_turns']} | " +
                         " | ".join(f"{v[key]['legal_plays']} / {v[key]['optimal_matches']} / "
                                    f"{v[key]['call_hits']}" for v in live.values()) + " |")
    lines += ["", "Cells show legal plays / optimal matches / live call hits. "
              "Detailed denominators for each slice are in summary.json.", "",
              "## Turn and call audit", "",
              "Rows include misses, board errors, offline errors and rescues over C2. "
              "Visibility uses the physical draw ID, or any viewer hand tile after a claim. "
              "Values show peak visible samples from action onset and from completion to the deadline. "
              "Out of FOV requires zero in-frame samples. Full occlusion requires in-frame samples "
              "and zero visible samples. Physical labels are read only after live replay.", ""]
    for name, results in details.items():
        lines.extend(_audit_rows(summary, name, results))
    if proofs:
        lines += ["## Raw prefix replay", "",
                  f"{len(proofs)}/{len(proofs)} exact canonical byte matches. Fresh models decode "
                  "frames 0 through the listed deadline, comparing every live response and all ordered "
                  "alerts. Full and truncated SHA-256 digests are in summary.json.", "",
                  "| Clip | Deadline | Action | Healed | Rescued | Alerts | Identical |",
                  "|---|---:|---|---|---|---:|---|"]
        for p in proofs:
            lines.append(f"| {p['clip']} | {p['frame']} | {p['action']} | {p['healed']} "
                         f"| {p['rescued']} | {p['calls']} | {p['identical']} |")
        lines.append("")
    if "training" in summary:
        tr = summary["training"]
        lines += ["## Separate TRAIN_CAL_CS validation", "",
                  "Training observations do not enter DEV_CS metrics. In the preliminary "
                  f"[zoom study](train-zoom/report.md), zoom off/on produced {tr['off_legal']}/"
                  f"{tr['on_legal']} legal plays respectively across {tr['zoom_turns']} turns, "
                  f"with {tr['off_hits']}/{tr['on_hits']} hits across {tr['zoom_positive']} "
                  f"opportunities. Live cost off/on was {tr['off_ms']:.2f}/{tr['on_ms']:.2f} ms/frame. "
                  "The final engine uses the faster single pass.", "",
                  f"The [final training sample](train-sample/{FULL}/report.md) includes "
                  f"{tr['games']} games and {tr['total_turns']} turns. Legal plays changed from "
                  f"{tr['old_legal']} to {tr['legal_plays']}, with {tr['illegal_plays']} illegal, "
                  f"{tr['call_hits']}/{tr['positive_opps']} calls and {tr['spurious_calls']} unmatched "
                  "alerts. This subset concentrates prior errors.", ""]
        if "solo" in tr:
            s = tr["solo"]
            lines += [f"One isolated TRAIN_CAL_CS run ({s['clip']}, {s['frames']} frames) took "
                      f"{s['ms_per_frame']:.3f} ms/frame, peak {s['peak_rss_mb']:.2f} MiB. "
                      "Its predictions matched the six-worker replay. This single game does not "
                      "establish a latency bound for DEV_CS.", ""]
    lines += ["## Resource audit", "",
              f"OpenCV {summary['opencv']}, {summary['config']['opencv_threads']} threads per worker. "
              f"Single pass with hand zoom {summary['config']['hand_zoom']}. Timings divide summed "
              "live wall time by decoded frames, including model setup, decode, all visual and state "
              "processing and synchronous B10 calls. Scoring, smoothing and prefix replay are excluded "
              "from live timing. RSS uses process high-water marks. The memory check conservatively "
              "adds the largest child peak to the largest worker peak.", ""]
    for name, rt in summary["runtime_by_arm"].items():
        lines += [f"- {name} · {rt['workers']} workers, {rt['frames']} frames, "
                  f"{rt['ms_per_frame']:.3f} ms/frame live and {rt['offline_ms_per_frame']:.3f} offline. "
                  f"Batch throughput with scoring and without prefixes {rt['batch_fps']:.2f} fps. "
                  f"Peak worker {rt['peak_rss_mb']:.2f} MiB, child {rt['child_peak_rss_mb']:.2f} MiB. "
                  f"Elapsed with scoring and checks {rt['elapsed_s']:.1f} s.",
                  "  - Worker peaks in MiB, " + ", ".join(f"{pid} = {v:.2f}"
                        for pid, v in rt["worker_peak_rss_mb"].items()) + "."]
        if name == FULL:
            lines.append(f"  - FinderV24Net identity checked on {rt['samples']['raw_frames']} frames. "
                         "No track input. The worker rejects any ONNX load outside the four listed models.")
    lines += ["", "## SHA-256 receipts", ""]
    for key, digest in {**summary["onnx_sha256"], "mingju_review": summary["b10_sha256"],
                        "regions.npz": summary["regions_sha256"]}.items():
        lines.append(f"- {key} `{digest}`")
    return "\n".join(lines) + "\n"


def training_sample():
    """Select paired hard cases on C2 train failures only, without DEV or clip lists."""
    entries = games("TRAIN_CAL_CS")
    old = json.loads((OUT / "train/details.json").read_bytes())
    verify_pairing(entries, old)
    return [(g, r) for g, r in zip(entries, old, strict=True)
            if r["score"]["board_errors"] or r["score"]["call_hits"] != r["score"]["positive_opps"]]


def zoom_study(workers=6, *, collect=False):
    """Paired TRAIN_CAL stress and regular games. collect reads completed per-game C4 results."""
    pairs = training_sample()
    entries, old = zip(*pairs, strict=True)
    jobs = [(g, {"hand_zoom": zoom}, FULL) for g in entries for zoom in (False, True)]
    if not collect:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for (g, config, _), r in zip(jobs, pool.map(evaluate, jobs), strict=True):
                del r["prefixes"]
                folder = C4 / ("pilot-zoom" if config["hand_zoom"] else "pilot")
                folder.mkdir(parents=True, exist_ok=True)
                (folder / (g["clip"] + ".json")).write_text(json.dumps(r, allow_nan=False))
    study = dict(dataset="TRAIN_CAL_CS", workers=workers, opencv_threads=THREADS,
                 selection="C2 board error or missed legal call", clips=[g["clip"] for g in entries],
                 c2_live=metrics.aggregate_scores(r["score"] for r in old), **receipts(entries))
    details = {}
    for key in ("pilot", "pilot-zoom"):
        rows = [json.loads((C4 / key / (g["clip"] + ".json")).read_bytes()) for g in entries]
        verify_pairing(entries, rows)
        for g, r in zip(entries, rows, strict=True):
            if (r["runtime"]["reader"] != "FinderV24Net" or
                    r["runtime"]["frames"] != r["runtime"]["samples"]["raw_frames"] or
                    r["score"] != metrics.score_game(metrics.extract_game_truth(g), r["prediction"])):
                raise ValueError("unverified training replay")
            _visibility(g, r)
        rt = _runtime(rows, [], workers, None)
        study[key] = dict(hand_zoom=key.endswith("zoom"), runtime=rt,
                          live=metrics.aggregate_scores(r["score"] for r in rows),
                          offline=_offline_scores(rows), autonomous_turns=autonomous_turn_metrics(rows))
        details[key] = rows
    folder = C4 / "train-zoom"
    folder.mkdir(parents=True, exist_ok=True)
    for key, data in (("summary", study), ("details", details)):
        (folder / (key + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    lines = ["# TRAIN_CAL_CS · paired zoom study", "",
             "Selection includes every game with a board error or missed call in archived C2. "
             "Both raw modes use the same six-worker pool. The results describe this difficult "
             "subset only. Elapsed time per frame includes concurrent CPU load.", "",
             "| Slice | Zoom | Games | Legal | Illegal | Exact hands | Calls | FP | Unmatched | ms/frame |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group in ("all", "regular", "stress"):
        for key in ("c2_live", "pilot", "pilot-zoom"):
            a = study[key][group] if key == "c2_live" else study[key]["live"][group]
            speed = "—"
            if key != "c2_live":
                runs = [r["runtime"] for r in details[key] if group in ("all", r["score"]["group"])]
                speed = f"{1000 * sum(x['live_s'] for x in runs) / sum(x['frames'] for x in runs):.2f}"
            lines.append(f"| {group} | {key} | {a['games']} | {a['legal_plays']}/{a['total_turns']} "
                         f"| {a['illegal_plays']} | {a['hand_exact_rate']:.2%} "
                         f"| {a['call_hits']}/{a['positive_opps']} "
                         f"| {a['call_fp_on_negative']}/{a['negative_opps']} | {a['spurious_calls']} | {speed} |")
    lines += ["", "## Per-game live coverage", "",
              "| Clip | Group | First action | Turns | C2 | Zoom off | Zoom on | Illegal off / on |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for base, a, b in zip(old, *details.values(), strict=True):
        s, x, y = base["score"], a["score"], b["score"]
        lines.append(f"| {base['clip']} | {s['group']} | {base['diagnostics'][0]['action']} "
                     f"| {s['total_turns']} | {s['legal_plays']} | {x['legal_plays']} | {y['legal_plays']} "
                     f"| {x['illegal_plays']} / {y['illegal_plays']} |")
    (folder / "report.md").write_text("\n".join(lines) + "\n")
    return study


def validate_ablation(summary, details):
    """Verify saved evidence, including the two correlated offline views."""
    if (summary["dataset"] != "DEV_CS" or summary["mode"] != "ablation"
            or set(summary["arms"]) != {*LIVE, FULL + "_offline", FACES + "_offline"}
            or set(details) != {FULL, FACES}):
        raise ValueError("wrong ablation schema")
    entries = games("DEV_CS")
    receipt = receipts(entries)
    if any(summary[k] != v for k, v in receipt.items()):
        raise ValueError("stale model receipts")
    controls, old, truths, sources = _controls(entries, receipt)
    if (any(summary["sources_sha256"][k] != v for k, v in sources.items())
            or any(summary["arms"][k] != v for k, v in controls.items())):
        raise ValueError("unpaired controls")
    for mode, rows in details.items():
        verify_pairing(entries, rows)
        expected = {p.name for p in V23.values()} | {"faces_v24.onnx",
                    "finder_v24.onnx" if mode == FULL else "finder.onnx"}
        for truth, r in zip(truths, rows, strict=True):
            rt = r["runtime"]
            if (set(rt["onnx_loads"]) != expected or len(rt["onnx_loads"]) != len(expected)
                    or rt["frames"] != truth["frames"] or not rt["actions"]
                    or (mode == FULL and (rt["reader"] != "FinderV24Net"
                                          or rt["samples"]["raw_frames"] != rt["frames"]))
                    or metrics.score_game(truth, r["prediction"]) != r["score"]):
                raise ValueError("invalid replay evidence")
        arms = {}
        _arm_summary(arms, mode, rows)
        if any(summary["arms"][k] != v for k, v in arms.items()):
            raise ValueError("mismatched C4 aggregate")
        recorded = summary["runtime_by_arm"][mode]
        recomputed = _runtime(rows, summary["prefix_checks"] if mode == FULL else [],
                              recorded["workers"], recorded["elapsed_s"])
        if (any(recorded[k] != v for k, v in recomputed.items())
                or recorded["batch_fps"] != recorded["frames"] / recorded["batch_with_scoring_s"]
                or autonomous_turn_metrics(rows) != summary["autonomous_by_arm"][mode]):
            raise ValueError("inconsistent resource or onset audit")
    proofs = summary["prefix_checks"]
    rescued = {(r["clip"], t["deadline_frame"]) for r, b in zip(details[FULL], old, strict=True)
               for t, prev in zip(r["score"]["turns"], b["score"]["turns"], strict=True)
               if t["legal"] and not prev["legal"]}
    turns = {(r["clip"], d["frame"]): d for r in details[FULL] for d in r["diagnostics"]}
    if (len({p["clip"] for p in proofs}) < 10
            or not rescued <= {(p["clip"], p["frame"]) for p in proofs}
            or not any(p["action"] == "CHI" for p in proofs)
            or (any(d["healed"] for d in turns.values()) and not any(p["healed"] for p in proofs))):
        raise ValueError("missing prefix strata")
    for p in proofs:
        d = turns[p["clip"], p["frame"]]
        if (not p["identical"] or p["sha256"] != p["expected_sha256"]
                or p["frames"] != p["frame"] + 1 or p["reader"] != "FinderV24Net"
                or p["action"] != d["action"] or p["healed"] != d["healed"]):
            raise ValueError("invalid prefix evidence")
    gates = dev_gates(summary["arms"][FULL]["all"])
    if gates != summary["gates"] or summary["dev_pass"] != all(g["passed"] for g in gates.values()):
        raise ValueError("invalid gate verdict")
    return True


def _context(summary, entries, truths):
    """Attach separately verified training and control runs when available."""
    legacy = C4 / "c2-replay"
    if (legacy / "summary.json").is_file():
        ref = json.loads((legacy / "summary.json").read_bytes())
        if ref.get("engine_sha256") == summary["source_sha256"]["engine.py"] and all(
                ref["config"].get(k, True) for k in ("strip", "action", "soft")):
            old = json.loads((OUT / "details.json").read_bytes())
            rows = json.loads((legacy / "details.json").read_bytes())
            verify_pairing(entries, rows)
            scores = [metrics.score_game(t, r["prediction"]) for t, r in zip(truths, rows, strict=True)]
            if metrics.aggregate_scores(scores) != ref["arms"]["c2_live"]:
                raise ValueError("matched engine control drift")
            summary["engine_control"] = dict(ref["arms"]["c2_live"]["all"],
                equal_scores=sum(a == b["score"] for a, b in zip(scores, old, strict=True)))
    train = C4 / "train-sample" / FULL
    zoom = C4 / "train-zoom/summary.json"
    if not (train / "summary.json").is_file() or not zoom.is_file():
        return
    sample = json.loads((train / "summary.json").read_bytes())
    study = json.loads(zoom.read_bytes())
    if (sample["source_sha256"] != summary["source_sha256"] or sample["config"] != summary["config"]
            or any(s["onnx_sha256"] != summary["onnx_sha256"] or s["dataset"] != "TRAIN_CAL_CS"
                   for s in (sample, study))):
        return
    off, on = study["pilot"], study["pilot-zoom"]
    data = dict(sample["arms"][FULL]["all"], old_legal=sample["arms"]["c2_live"]["all"]["legal_plays"],
                zoom_turns=off["live"]["all"]["total_turns"], zoom_positive=off["live"]["all"]["positive_opps"])
    for k, r in (("off", off), ("on", on)):
        data[k + "_legal"] = r["live"]["all"]["legal_plays"]
        data[k + "_hits"] = r["live"]["all"]["call_hits"]
        data[k + "_ms"] = r["runtime"]["ms_per_frame"]
    if (C4 / "single-worker.json").is_file():
        solo = json.loads((C4 / "single-worker.json").read_bytes())
        if solo.get("source_sha256") == summary["source_sha256"]:
            rows = json.loads((train / "details.json").read_bytes())[FULL]
            if not any(r["clip"] == solo["clip"] and r["prediction"] == solo["prediction"] for r in rows):
                raise ValueError("standalone prediction drift")
            rt = solo["runtime"]
            data["solo"] = dict(clip=solo["clip"], frames=rt["frames"], peak_rss_mb=rt["peak_rss_mb"],
                                ms_per_frame=1000 * rt["live_s"] / rt["frames"])
    summary["training"] = data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dataset", choices=("DEV_CS", "TRAIN_CAL_CS"), default="DEV_CS")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mode", choices=("c2_live", FACES, FULL, "ablation"), default="c2_live")
    group.add_argument("--ablation", action="store_const", dest="mode", const="ablation")
    parser.add_argument("--hand-zoom", action="store_true")
    parser.add_argument("--training-sample", action="store_true")
    parser.add_argument("--no-strip", action="store_true")
    parser.add_argument("--no-action", action="store_true")
    parser.add_argument("--no-soft", action="store_true")
    args = parser.parse_args()
    settings = {"strip": not args.no_strip, "action": not args.no_action, "soft": not args.no_soft}
    if args.mode == "c2_live":
        if args.hand_zoom or args.training_sample:
            parser.error("hand zoom and training sample require raw V24")
        run(args.dataset, args.workers, settings, name="train" if args.dataset == "TRAIN_CAL_CS" else "")
    else:
        if not all(settings.values()) or (args.hand_zoom and args.mode == FACES):
            parser.error("C4 requires strip, action and soft evidence. Zoom requires raw V24.")
        run_c4(args.dataset, args.workers, args.mode, args.hand_zoom, sample=args.training_sample)

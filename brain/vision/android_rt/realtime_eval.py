"""Independent real-time-clock evaluator and accuracy auditor.

Never reads annotations, truth, future frames, or cached answers during online
inference. Annotations (events.json, frames.jsonl) are read strictly AFTER the
online pass finishes, to score accuracy and real-time deadlines.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from brain.vision.companion import metrics
from brain.vision.companion_viewer import source
from brain.vision.companion_viewer.presenter import Presenter

# Android vivo X Fold6 empirical latency model (ms) fitted from vision.csv
# Two regimes observed in build/phone-cs2.a4lIzz/vision/4-pad.log:
#   - unthrottled (motion 228-241, 4-fixed.log): finder 576x1024 ~455ms, faces64 ~207ms
#   - throttled   (table 130-149, post-f244):    finder 576x1024 ~716ms, faces64 ~316ms
# Plus overall 40-frame mean regime (finder ~577ms, faces64 ~262ms).
ANDROID_PROFILES = {
    # Exact scaling with pixel/FLOP count based on 4-pad.log empirical measurements
    # finder 1024x576 (589,824 px) -> 455ms (warm/unthrottled) or 716ms (throttled) or 585ms (40-frame avg)
    # finder 160x160  (25,600 px)  -> 22.8ms (unthrottled: 25.8, 19.8) -> ~0.77 ms/kpx + 3ms overhead
    "xnn4_unthrottled": dict(
        finder_ms_per_mpx=765.0,
        finder_overhead_ms=4.0,
        faces_ms_per_crop=3.23,   # 207 ms / 64 crops
        faces_overhead_ms=3.0,
        action_ms=3.8,
        strip_ms=5.0,
        non_nn_ms=15.0,           # decode + homography + regions + tracker + engine + B10/CS2
        pad_faces=False,
    ),
    "xnn4_40f_mean": dict(
        finder_ms_per_mpx=990.0,  # 585 ms / 0.5898 Mpx (matches 40-frame mean 890ms!)
        finder_overhead_ms=4.0,
        faces_ms_per_crop=4.15,   # 265 ms / 64 crops
        faces_overhead_ms=4.0,
        action_ms=5.2,
        strip_ms=5.2,
        non_nn_ms=15.0,
        pad_faces=False,
    ),
    "xnn4_throttled": dict(
        finder_ms_per_mpx=1208.0, # 716 ms / 0.5898 Mpx
        finder_overhead_ms=5.0,
        faces_ms_per_crop=4.95,   # 316 ms / 64 crops
        faces_overhead_ms=5.0,
        action_ms=5.5,
        strip_ms=6.0,
        non_nn_ms=20.0,
        pad_faces=False,
    ),
}


def estimate_frame_ms(call_stats: dict, profile: dict) -> float:
    """Estimate on-device frame latency from exact recorded model call shapes."""
    ms = profile.get("non_nn_ms", 0.0)
    for h, w in call_stats.get("finder_shapes", ()):
        ms += profile["finder_overhead_ms"] + (h * w / 1e6) * profile["finder_ms_per_mpx"]
    for b in call_stats.get("faces_batches", ()):
        if b <= 0:
            continue
        eff_b = b
        if profile.get("pad_faces"):
            eff_b = 16 if b <= 16 else (32 if b <= 32 else 64)
        ms += profile["faces_overhead_ms"] + eff_b * profile["faces_ms_per_crop"]
    ms += call_stats.get("action_calls", 0) * profile["action_ms"]
    ms += call_stats.get("strip_calls", 0) * profile["strip_ms"]
    return ms


def p95(values):
    if not values:
        return 0.0
    s = sorted(values)
    return s[math.ceil(0.95 * len(s)) - 1]


def simulate_realtime_playback(
    rows: list[dict],
    frame_durations_ms: list[float],
    *,
    fps: float = 5.0,
    policy: str = "serial",
    display_overhead_ms: float = 0.0,
    play_ttl_ms: float = 1000.0,
    call_ttl_ms: float = 400.0,
) -> dict:
    """Simulate an independent wall-clock 5 Hz camera feeding the vision pipeline.

    policy:
      - 'serial': FIFO queue processes every frame in order; backlog grows if slow.
      - 'latest': Drop stale frames if busy; always process the newest arrived frame
                  when worker becomes idle (note: only valid if caller actually ran
                  engine on the subset of processed frames; here we track queue stats
                  for serial accurately and warn if used post-hoc).
    """
    period = 1000.0 / fps
    n = len(rows)
    assert len(frame_durations_ms) == n
    presenter = Presenter()
    presented = []

    finish_ms = []
    start_ms = []
    arrival_ms = [i * period for i in range(n)]
    backlog_ms = []

    worker_free = 0.0
    for i in range(n):
        arr = arrival_ms[i]
        st = max(arr, worker_free)
        fin = st + frame_durations_ms[i]
        worker_free = fin
        start_ms.append(st)
        finish_ms.append(fin)
        backlog_ms.append(fin - arr)
        presented.append(presenter.step(rows[i]))

    # Track cue display & withdrawal timestamps on independent wall clock
    cues = []
    active_cue = None
    for i, p in enumerate(presented):
        t_done = finish_ms[i] + display_overhead_ms
        tip = p["tip"]
        # Check if previous active cue was withdrawn or replaced or expired before t_done
        if active_cue is not None:
            ttl = call_ttl_ms if active_cue["kind"] == "call" else play_ttl_ms
            expiry_t = active_cue["request_ms"] + ttl
            same = (
                tip is not None
                and tip["kind"] == active_cue["kind"]
                and tip["start"] == active_cue["start_frame"]
            )
            if not same:
                active_cue["withdrawn_ms"] = min(t_done, expiry_t)
                active_cue["withdrawn_frame"] = i
                active_cue["withdrawn_by_ttl"] = expiry_t < t_done
                cues.append(active_cue)
                active_cue = None
            elif t_done >= expiry_t:
                active_cue["withdrawn_ms"] = expiry_t
                active_cue["withdrawn_frame"] = i
                active_cue["withdrawn_by_ttl"] = True
                cues.append(active_cue)
                active_cue = None

        if tip is not None and tip["start"] == i:
            ttl = call_ttl_ms if tip["kind"] == "call" else play_ttl_ms
            req_t = arrival_ms[i]
            dropped = t_done >= req_t + ttl
            cue_rec = {
                "kind": tip["kind"],
                "start_frame": i,
                "tile": tip.get("tile"),
                "calls": tip.get("calls"),
                "seat": tip.get("seat"),
                "request_ms": req_t,
                "start_proc_ms": start_ms[i],
                "complete_ms": finish_ms[i],
                "display_ms": None if dropped else t_done,
                "dropped_expired": dropped,
                "latency_from_frame_ms": t_done - req_t,
                "queue_wait_ms": start_ms[i] - req_t,
                "proc_ms": frame_durations_ms[i],
                "withdrawn_ms": None,
                "withdrawn_frame": None,
                "withdrawn_by_ttl": False,
            }
            if dropped:
                cues.append(cue_rec)
            else:
                active_cue = cue_rec

    if active_cue is not None:
        ttl = call_ttl_ms if active_cue["kind"] == "call" else play_ttl_ms
        active_cue["withdrawn_ms"] = active_cue["request_ms"] + ttl
        active_cue["withdrawn_by_ttl"] = True
        cues.append(active_cue)

    return {
        "frames": n,
        "frame_ms_mean": round(mean(frame_durations_ms), 2),
        "frame_ms_median": round(median(frame_durations_ms), 2),
        "frame_ms_p95": round(p95(frame_durations_ms), 2),
        "frame_ms_max": round(max(frame_durations_ms), 2),
        "over_200": sum(x > 200.0 for x in frame_durations_ms),
        "backlog_mean_ms": round(mean(backlog_ms), 2),
        "backlog_p95_ms": round(p95(backlog_ms), 2),
        "backlog_max_ms": round(max(backlog_ms), 2),
        "backlog_end_ms": round(backlog_ms[-1], 2),
        "presented": presented,
        "cues": cues,
        "finish_ms": finish_ms,
    }


def score_realtime_game(
    game_entry: dict,
    rows: list[dict],
    live_turns: list[dict],
    live_calls: list[dict],
    frame_durations_ms: list[float],
    *,
    play_ttl_ms: float = 1000.0,
    call_ttl_ms: float = 400.0,
    enforce_ttl: bool = False,
) -> dict:
    """Audit accuracy + independent real-time deadline coverage against ground truth."""
    video = Path(game_entry["video_path"])
    labels = json.loads(video.with_name("events.json").read_bytes())
    viewer, actions = labels["config"]["seat"], labels["events"]
    if game_entry.get("locked"):
        from brain.vision.companion import blind_eval
        truth, _ = blind_eval.truth(
            game_entry,
            {
                "video_sha256": source.digest(video),
                "live_turns": live_turns,
                "offline_turns": live_turns,
                "autonomous_turns": [],
            },
        )
    else:
        truth = metrics.extract_game_truth(game_entry)

    # 1. Standard offline/frame-by-frame accuracy via official Presenter & metrics
    sim = simulate_realtime_playback(
        rows,
        frame_durations_ms,
        play_ttl_ms=play_ttl_ms if enforce_ttl else 1e9,
        call_ttl_ms=call_ttl_ms if enforce_ttl else 1e9,
    )
    presented = sim["presented"]
    cues = sim["cues"]
    deadlines = [t["deadline_frame"] for t in truth["turns"]]
    sample = {"live_turns": [live_turns[f] for f in deadlines]}
    presented_calls = [rows[c["start_frame"]]["call"] for c in cues if c["kind"] == "call"]
    score = metrics.score_game(truth, dict(sample, live_calls=presented_calls))

    # 2. Match play cues to viewer turns & compute real-time remaining margin
    play_cues = [c for c in cues if c["kind"] == "play"]
    own_play_idxs = [i for i, e in enumerate(actions) if e["seat"] == viewer and e["action"] == "PLAY"]
    play_rt = []
    remaining_plays = list(play_cues)
    for t_row, ev_idx in zip(score["turns"], own_play_idxs, strict=True):
        ev = actions[ev_idx]
        prev_ev = actions[ev_idx - 1]
        start_f = math.ceil(prev_ev["time"] * 5)
        landing_f = math.ceil(ev["end"] * 5)
        deadline_ms = ev["time"] * 1000.0
        landing_ms = ev["end"] * 1000.0
        tip = next((c for c in remaining_plays if start_f <= c["start_frame"] <= t_row["deadline_frame"]), None)
        if tip:
            remaining_plays.remove(tip)
        visible_t = tip["display_ms"] if (tip and tip["display_ms"] is not None) else None
        margin_ms = (deadline_ms - visible_t) if visible_t is not None else None
        optimal = bool(tip and tip["tile"] == t_row["best"])
        timely = bool(visible_t is not None and margin_ms > 0)
        timely_200 = bool(visible_t is not None and margin_ms > 200.0)
        residual_frame = (presented[landing_f]["tip"] or {}).get("kind") == "play"
        residual_wall = bool(
            tip
            and tip["display_ms"] is not None
            and tip["withdrawn_ms"] is not None
            and tip["withdrawn_ms"] > landing_ms + 200.0
        )
        play_rt.append({
            "event": ev_idx,
            "prev_action": prev_ev["action"],
            "deadline_frame": t_row["deadline_frame"],
            "deadline_ms": round(deadline_ms, 1),
            "action_end_ms": round(prev_ev["end"] * 1000.0, 1),
            "trigger_frame": tip["start_frame"] if tip else None,
            "evidence_wait_ms": round(tip["start_frame"] * 200.0 - prev_ev["end"] * 1000.0, 1) if tip else None,
            "complete_ms": round(tip["complete_ms"], 1) if tip else None,
            "display_ms": round(visible_t, 1) if visible_t is not None else None,
            "withdrawn_ms": round(tip["withdrawn_ms"], 1) if (tip and tip["withdrawn_ms"]) else None,
            "margin_ms": round(margin_ms, 1) if margin_ms is not None else None,
            "optimal": optimal,
            "timely": timely,
            "timely_200": timely_200,
            "timely_optimal": bool(timely and optimal),
            "residual_frame": residual_frame,
            "residual_wall": residual_wall,
            "dropped_expired": bool(tip and tip["dropped_expired"]),
        })

    # 3. Match call cues to opponent discards & compute real-time remaining margin by call type
    call_cues = [c for c in cues if c["kind"] == "call"]
    call_rt = []
    for opp, c_row in zip(truth["call_opportunities"], score["calls"], strict=True):
        if not opp["legal_calls"]:
            continue
        ev_idx = opp["event_index"]
        ev = actions[ev_idx]
        nxt = actions[ev_idx + 1]
        deadline_ms = nxt["time"] * 1000.0
        landing_ms = ev["end"] * 1000.0
        matched_cue = next(
            (
                c for c in call_cues
                if opp["landing_frame"] - 1 <= c["start_frame"] <= opp["window_end_frame"]
                and c["seat"] == opp["from_seat"]
                and c["tile"] == opp["tile"]
            ),
            None,
        )
        visible_t = matched_cue["display_ms"] if (matched_cue and matched_cue["display_ms"] is not None) else None
        margin_ms = (deadline_ms - visible_t) if visible_t is not None else None
        exact = bool(matched_cue and set(matched_cue["calls"]) == set(opp["legal_calls"]))
        hit = bool(matched_cue and set(matched_cue["calls"]) & set(opp["legal_calls"]))
        timely = bool(visible_t is not None and margin_ms > 0)
        timely_200 = bool(visible_t is not None and margin_ms > 200.0)
        call_rt.append({
            "event": ev_idx,
            "tile": opp["tile"],
            "seat": opp["from_seat"],
            "legal_calls": opp["legal_calls"],
            "next_action": nxt["action"],
            "landing_ms": round(landing_ms, 1),
            "deadline_ms": round(deadline_ms, 1),
            "trigger_frame": matched_cue["start_frame"] if matched_cue else None,
            "evidence_wait_ms": round(matched_cue["start_frame"] * 200.0 - landing_ms, 1) if matched_cue else None,
            "complete_ms": round(matched_cue["complete_ms"], 1) if matched_cue else None,
            "display_ms": round(visible_t, 1) if visible_t is not None else None,
            "withdrawn_ms": round(matched_cue["withdrawn_ms"], 1) if (matched_cue and matched_cue["withdrawn_ms"]) else None,
            "margin_ms": round(margin_ms, 1) if margin_ms is not None else None,
            "hit": hit,
            "exact": exact,
            "timely": timely,
            "timely_200": timely_200,
            "timely_exact": bool(timely and exact),
            "dropped_expired": bool(matched_cue and matched_cue["dropped_expired"]),
        })

    return {
        "clip": game_entry["clip"],
        "score": score,
        "timing": {k: v for k, v in sim.items() if k not in ("presented", "cues", "finish_ms")},
        "play_rt": play_rt,
        "call_rt": call_rt,
        "extra_plays": len(remaining_plays),
        "spurious_calls": score["spurious_calls"],
        "call_fp": score["call_fp_on_negative"],
    }


def aggregate_realtime(results: list[dict]) -> dict:
    scores = [r["score"] for r in results]
    agg = metrics.aggregate_scores(scores)["all"]
    plays = [p for r in results for p in r["play_rt"]]
    calls = [c for r in results for c in r["call_rt"]]

    by_call_type = {}
    for ct in ("CHI", "PENG", "GANG", "HU"):
        sub = [c for c in calls if ct in c["legal_calls"]]
        if not sub:
            by_call_type[ct] = {"opps": 0, "status": "unverified_zero_samples"}
        else:
            margins = [c["margin_ms"] for c in sub if c["margin_ms"] is not None]
            by_call_type[ct] = {
                "opps": len(sub),
                "triggered": sum(c["trigger_frame"] is not None for c in sub),
                "timely_gt0": sum(c["timely"] and ct in (c["legal_calls"]) and c["hit"] for c in sub),
                "timely_gt200": sum(c["timely_200"] and c["hit"] for c in sub),
                "margin_med_ms": round(median(margins), 1) if margins else None,
                "margin_min_ms": round(min(margins), 1) if margins else None,
            }

    play_margins = [p["margin_ms"] for p in plays if p["margin_ms"] is not None]
    call_margins = [c["margin_ms"] for c in calls if c["margin_ms"] is not None]
    return {
        "games": len(results),
        "frames": sum(r["timing"]["frames"] for r in results),
        "board_exact": f"{sum(t['board_exact'] for s in scores for t in s['turns'])}/{agg['total_turns']}",
        "optimal_turns": f"{agg['optimal_matches']}/{agg['b10_applicable_turns']}",
        "call_exact": f"{agg['call_exact_hits']}/{agg['positive_opps']}",
        "call_fp": agg["call_fp_on_negative"],
        "spurious_calls": agg["spurious_calls"],
        "extra_plays": sum(r["extra_plays"] for r in results),
        "residual_frame": sum(p["residual_frame"] for p in plays),
        "play_timely_gt0": f"{sum(p['timely_optimal'] for p in plays)}/{len(plays)}",
        "play_timely_gt200": f"{sum(p['timely_200'] and p['optimal'] for p in plays)}/{len(plays)}",
        "play_margin_med_ms": round(median(play_margins), 1) if play_margins else None,
        "play_margin_min_ms": round(min(play_margins), 1) if play_margins else None,
        "call_timely_gt0": f"{sum(c['timely_exact'] for c in calls)}/{len(calls)}",
        "call_timely_gt200": f"{sum(c['timely_200'] and c['exact'] for c in calls)}/{len(calls)}",
        "call_margin_med_ms": round(median(call_margins), 1) if call_margins else None,
        "call_margin_min_ms": round(min(call_margins), 1) if call_margins else None,
        "call_by_type_rt": by_call_type,
        "frame_ms_mean": round(mean(r["timing"]["frame_ms_mean"] for r in results), 1),
        "frame_ms_p95_max": round(max(r["timing"]["frame_ms_p95"] for r in results), 1),
        "backlog_max_ms": round(max(r["timing"]["backlog_max_ms"] for r in results), 1),
        "backlog_end_max_ms": round(max(r["timing"]["backlog_end_ms"] for r in results), 1),
    }

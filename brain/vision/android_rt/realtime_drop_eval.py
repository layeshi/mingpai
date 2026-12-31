"""True real-time-clock closed-loop evaluator comparing Serial FIFO vs Drop-Stale-Frame.

Unlike post-hoc timing replay, when policy='latest' is selected this evaluator
ACTUALLY drops frames that arrived while the worker was busy, feeding only the
processed frames to Tracker and CompanionEngine so we can empirically observe
what frame-dropping does to action_v23's 9-frame window, missed discards/melds,
occlusion recovery, and stale cues!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

import cv2

ROOT = Path("/Users/mac/images/projects/AI-glass")
REPO = ROOT / "build/antigravity-vision/repo"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

from brain.vision.companion import manifest, metrics, vision_v24 as v
from brain.vision.companion.engine import CompanionEngine
from brain.vision.companion_viewer import source
from brain.vision.companion_viewer.presenter import Presenter
from brain.vision.android_rt.mps_runner import OnnxMpsNet
from brain.vision.android_rt.optimized_vision import OptConfig, run_optimized_stream
from brain.vision.android_rt.realtime_eval import ANDROID_PROFILES, estimate_frame_ms, p95


def run_latest_drop_simulation(
    game: dict,
    cfg: OptConfig,
    latency_profile: dict,
    *,
    fps: float = 5.0,
    play_ttl_ms: float = 1000.0,
    call_ttl_ms: float = 400.0,
    use_mps: bool = True,
) -> dict:
    """Actually skip frames on an independent 5 Hz clock whenever processing overruns."""
    period = 1000.0 / fps
    video_path = Path(game["video_path"])
    weights = ROOT / "build/companion/weights"

    # Pre-decode frames into memory? No, stream sequentially and skip frames whose
    # arrival time < worker_free (except always keep the latest arrived frame).
    # First get total frames.
    cap = cv2.VideoCapture(str(video_path))
    total_frames = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # Use a filtered frame generator that mimics an independent real-time camera
    # delivering frames at t = 0, 200, 400, ... ms; when worker finishes at t_free,
    # the next frame grabbed is the latest frame with t_arr <= t_free (or the next
    # upcoming frame if idle).
    orig_frames = v._frames
    clock_state = {
        "worker_free": 0.0,
        "processed_orig_frames": [],
        "dropped_orig_frames": [],
        "arrival_ms": [],
        "start_ms": [],
        "finish_ms": [],
        "step_dur_ms": [],
        "dense_idx": 0,
    }

    def realtime_frames(path, stop):
        all_frames = list(orig_frames(path, stop))
        n = len(all_frames)
        idx = 0
        while idx < n:
            orig_i, im, orig_ms = all_frames[idx]
            arr_t = orig_i * period
            st_t = max(arr_t, clock_state["worker_free"])
            # Wait: if worker finished AFTER multiple newer frames already arrived,
            # jump straight to the latest arrived frame (dropping intermediates)!
            latest_idx = min(n - 1, int(math.floor(st_t / period)))
            if latest_idx > idx:
                for skipped in range(idx, latest_idx):
                    clock_state["dropped_orig_frames"].append(all_frames[skipped][0])
                idx = latest_idx
                orig_i, im, orig_ms = all_frames[idx]
                arr_t = orig_i * period
                st_t = max(arr_t, clock_state["worker_free"])

            clock_state["processed_orig_frames"].append(orig_i)
            clock_state["arrival_ms"].append(arr_t)
            clock_state["start_ms"].append(st_t)
            # Engine requires contiguous 0, 1, 2, ... frame indices; pass dense_idx
            # while preserving real orig_ms timestamp for Tracker!
            d_i = clock_state["dense_idx"]
            clock_state["dense_idx"] += 1
            yield d_i, im, orig_ms
            # After caller yields back, clock_state["worker_free"] was updated!
            idx += 1

    v._frames = realtime_frames
    try:
        engine = CompanionEngine()
        presenter = Presenter()
        be = (lambda p: OnnxMpsNet(p, device="mps")) if use_mps else None
        presented_steps = []
        rows = []
        for row, cstat, _ in run_optimized_stream(
            video_path, weights, engine, cfg, finder_backend=be, faces_backend=be
        ):
            dur = estimate_frame_ms(cstat, latency_profile)
            st_t = clock_state["start_ms"][-1]
            fin_t = st_t + dur
            clock_state["worker_free"] = fin_t
            clock_state["finish_ms"].append(fin_t)
            clock_state["step_dur_ms"].append(dur)
            rows.append(row)
            presented_steps.append(presenter.step(row))
    finally:
        v._frames = orig_frames

    # Map dense cues back to real wall-clock timestamps and score against ground truth!
    truth = metrics.extract_game_truth(game)
    labels = json.loads(video_path.with_name("events.json").read_bytes())
    viewer, actions = labels["config"]["seat"], labels["events"]

    # Extract cues with real wall-clock timestamps
    cues = []
    for dense_i, p in enumerate(presented_steps):
        tip = p["tip"]
        if tip and tip["start"] == dense_i:
            orig_f = clock_state["processed_orig_frames"][dense_i]
            req_t = clock_state["arrival_ms"][dense_i]
            fin_t = clock_state["finish_ms"][dense_i]
            cues.append({
                "kind": tip["kind"],
                "dense_frame": dense_i,
                "orig_frame": orig_f,
                "tile": tip.get("tile"),
                "calls": tip.get("calls"),
                "seat": tip.get("seat"),
                "request_ms": req_t,
                "complete_ms": fin_t,
                "latency_ms": fin_t - req_t,
                "board": p["board"],
            })

    # Measure effective 9-frame action_v23 span (in real seconds, ideal = 1.6s)
    orig_fs = clock_state["processed_orig_frames"]
    span_9f_ms = [
        (orig_fs[k] - orig_fs[k - 8]) * period for k in range(8, len(orig_fs))
    ]

    # Score play turns and call opportunities on independent real-time clock
    own_plays = [i for i, e in enumerate(actions) if e["seat"] == viewer and e["action"] == "PLAY"]
    play_hits, play_opt, play_timely_opt, play_margins = 0, 0, 0, []
    avail_play_cues = [c for c in cues if c["kind"] == "play"]
    for t_gt, ev_idx in zip(truth["turns"], own_plays, strict=True):
        ev = actions[ev_idx]
        prev_ev = actions[ev_idx - 1]
        start_ms = prev_ev["time"] * 1000.0
        deadline_ms = ev["time"] * 1000.0
        best = t_gt["gt_b10"]["best"] if t_gt["b10_applicable"] else None
        matched = next(
            (c for c in avail_play_cues if start_ms <= c["request_ms"] <= deadline_ms), None
        )
        if matched:
            avail_play_cues.remove(matched)
            play_hits += 1
            margin = deadline_ms - matched["complete_ms"]
            play_margins.append(margin)
            if best and matched["tile"] == best:
                play_opt += 1
                if margin > 0:
                    play_timely_opt += 1

    call_hits, call_exact, call_timely_exact, call_margins = 0, 0, 0, []
    call_cues = [c for c in cues if c["kind"] == "call"]
    pos_opps = [o for o in truth["call_opportunities"] if o["legal_calls"]]
    for opp in pos_opps:
        ev = actions[opp["event_index"]]
        nxt = actions[opp["event_index"] + 1]
        land_ms = (opp["landing_frame"] - 1) * period
        deadline_ms = nxt["time"] * 1000.0
        matched = next(
            (
                c for c in call_cues
                if land_ms <= c["request_ms"] <= opp["window_end_frame"] * period
                and c["seat"] == opp["from_seat"]
                and c["tile"] == opp["tile"]
            ),
            None,
        )
        if matched:
            margin = deadline_ms - matched["complete_ms"]
            call_margins.append(margin)
            if set(matched["calls"]) & set(opp["legal_calls"]):
                call_hits += 1
            if set(matched["calls"]) == set(opp["legal_calls"]):
                call_exact += 1
                if margin > 0:
                    call_timely_exact += 1

    return {
        "clip": game["clip"],
        "config": cfg.name,
        "total_frames": total_frames,
        "processed_frames": len(orig_fs),
        "dropped_frames": len(clock_state["dropped_orig_frames"]),
        "drop_rate": round(len(clock_state["dropped_orig_frames"]) / max(1, total_frames), 3),
        "effective_fps": round(len(orig_fs) / (total_frames / fps), 2),
        "action_9f_span_med_ms": round(median(span_9f_ms), 1) if span_9f_ms else None,
        "action_9f_span_max_ms": round(max(span_9f_ms), 1) if span_9f_ms else None,
        "proc_ms_mean": round(mean(clock_state["step_dur_ms"]), 1),
        "proc_ms_p95": round(p95(clock_state["step_dur_ms"]), 1),
        "play_triggered": f"{play_hits}/{len(own_plays)}",
        "play_optimal": f"{play_opt}/{len(own_plays)}",
        "play_timely_optimal": f"{play_timely_opt}/{len(own_plays)}",
        "play_margin_med_ms": round(median(play_margins), 1) if play_margins else None,
        "call_triggered": f"{call_hits}/{len(pos_opps)}",
        "call_exact": f"{call_exact}/{len(pos_opps)}",
        "call_timely_exact": f"{call_timely_exact}/{len(pos_opps)}",
        "call_margin_med_ms": round(median(call_margins), 1) if call_margins else None,
        "extra_play_cues": len(avail_play_cues),
        "total_call_cues": len(call_cues),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(ANDROID_PROFILES), default="xnn4_40f_mean")
    args = ap.parse_args()
    dev = {g["clip"]: g for g in manifest.load_manifest(include_blind_paths=False)["DEV_CS"]}
    for key in ("motion", "table"):
        clip = Path(source.CLIPS[key][1]).name
        res = run_latest_drop_simulation(dev[clip], OptConfig("baseline"), ANDROID_PROFILES[args.profile])
        print(json.dumps(res, ensure_ascii=False), flush=True)

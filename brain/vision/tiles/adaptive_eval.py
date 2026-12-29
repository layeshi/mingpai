"""Independent offline evaluation of adaptive 5->15 vs fixed 5/15/30 sampling.

This module is strictly for evaluation and MUST NOT be imported by inference.
All pixel+timestamp inference completes before any ground-truth files are opened.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import argparse
import hashlib
import json
import resource
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

TILES_DIR = Path(__file__).resolve().parent
if str(TILES_DIR) not in sys.path:
    sys.path.insert(0, str(TILES_DIR))

import cv2
import numpy as np

from adaptive_sample import AdaptiveConfig, AdaptiveSampler, sample as adaptive_sample
from dual_reader import DualReader, layout
from evaluate import match
from moving import Moving
from observe import camera, thumbnail
from v182 import Observer
from v19 import VisionReader, sample as v19_sample

MODES = (
    ("fixed_5", 5, 5),
    ("adaptive_5_15", 5, 15),
    ("fixed_15", 15, 15),
    ("fixed_30", 30, 30),
)


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024, 2)


def _wall_digest(wall: list[int]) -> str:
    return hashlib.sha256(bytes(wall)).hexdigest()


def _side(seat: int | None, viewer: int) -> int | None:
    return None if seat is None else (seat - viewer) % 4


def _run_mode_causal(
    video_path: Path,
    base_fps: int,
    high_fps: int,
    reader,
    areas,
    grip,
    run_observer: bool = True,
    config: AdaptiveConfig | None = None,
) -> dict:
    """Pure pixel+timestamp causal execution. Opens zero ground-truth files."""
    sampler = AdaptiveSampler(
        base_fps=base_fps, high_fps=high_fps, config=config, record_trace=False
    )
    tracker = Observer() if run_observer else None
    prev_thumb = None

    reader_sec = 0.0
    observer_sec = 0.0
    records = []
    observer_rows = []

    t_total_start = time.perf_counter()
    try:
        gen = adaptive_sample(video_path, sampler=sampler)
        while True:
            try:
                idx, t_ms, img = next(gen)
            except StopIteration:
                break

            t_r0 = time.perf_counter()
            raw_tiles = reader.read(img)
            reader_sec += time.perf_counter() - t_r0

            # Keep clean copy for v19_shots-exact frame scoring before observe mutates.
            clean_tiles = [dict(t) for t in raw_tiles]
            records.append(
                {
                    "sample_index": idx,
                    "t_ms": round(float(t_ms), 3),
                    "src_frame": round(t_ms * 30.0 / 1000.0),
                    "tiles": clean_tiles,
                }
            )

            if run_observer and tracker is not None:
                t_o0 = time.perf_counter()
                thumb = thumbnail(img)
                H = camera(prev_thumb, thumb)
                size = list(img.shape[:2][::-1])
                obs_tiles = [dict(t) for t in raw_tiles]
                for tile, (prob, point) in zip(
                    obs_tiles, areas.describe(obs_tiles, size)
                ):
                    tile["prob"] = prob.astype(float).round(6).tolist()
                    tile["xy"] = point.astype(float).round(3).tolist()
                if prev_thumb is not None and H is not None:
                    obs_tiles = grip.combine(obs_tiles, grip.candidates(img), 0.38)
                prev_thumb = thumb
                row = {
                    "frame": idx,
                    "t_ms": t_ms,
                    "size": size,
                    "motion": H.tolist() if H is not None else None,
                    "tiles": obs_tiles,
                }
                step_out = tracker.step(row, img, reader)
                observer_sec += time.perf_counter() - t_o0
                mem = step_out["memory"]
                observer_rows.append(
                    {
                        "sample_index": idx,
                        "t_ms": round(float(t_ms), 3),
                        "src_frame": round(t_ms * 30.0 / 1000.0),
                        "segment": step_out["segment"],
                        "reset": bool(step_out["reset"]),
                        "duplicate": bool(step_out.get("duplicate", False)),
                        "turn": dict(mem["turn"]),
                        "conflict": bool(mem["conflict"]),
                        "hand_codes": sorted(
                            t["code"]
                            for t in mem["items"]
                            if t["zone"] == "hand" and t.get("code")
                        ),
                        "public_items": [
                            (t["zone"], t["seat"], t["code"])
                            for t in mem["items"]
                            if t["zone"] in ("river", "meld") and t.get("code")
                        ],
                        "discards": [
                            {
                                "seat": c["seat"],
                                "code": c["code"],
                                "t_ms": c.get("t_ms", t_ms),
                            }
                            for c in step_out["changes"]
                            if c["kind"] == "discard"
                        ],
                    }
                )
    finally:
        total_sec = time.perf_counter() - t_total_start

    summary = sampler.summary()
    decode_and_motion_sec = max(0.0, total_sec - reader_sec - observer_sec)
    motion_sec = summary["motion_ms"] / 1000.0
    decode_only_sec = max(0.0, decode_and_motion_sec - motion_sec)

    return {
        "sampler": summary,
        "records": records,
        "observer_rows": observer_rows,
        "timing": {
            "decode_only_ms": round(decode_only_sec * 1000.0, 2),
            "motion_ms": round(motion_sec * 1000.0, 2),
            "decode_and_motion_ms": round(decode_and_motion_sec * 1000.0, 2),
            "reader_ms": round(reader_sec * 1000.0, 2),
            "observer_ms": round(observer_sec * 1000.0, 2),
            "reader_total_ms": round((decode_and_motion_sec + reader_sec) * 1000.0, 2),
            "full_pipeline_total_ms": round(total_sec * 1000.0, 2),
        },
        "memory": {
            "process_max_rss_mb": _peak_rss_mb(),
        },
    }


def _score_mode(
    mode_name: str,
    base_fps: int,
    high_fps: int,
    run_data: dict,
    truth: list[list[dict]],
    meta: dict,
    spec: dict,
    v19_fixed_indices: dict[int, list[int]],
) -> dict:
    """Score precomputed causal outputs against ground-truth annotations."""
    seat = meta["config"]["seat"]
    events = meta["events"]
    draw = next(e for e in events if e["seat"] == seat and e["action"] == "DRAW")
    stop = next(
        e["time"]
        for e in events
        if e["seat"] == seat and e["action"] == "PLAY" and e["time"] > draw["time"]
    )

    records = run_data["records"]
    indices = [r["src_frame"] for r in records]
    timestamps = [r["t_ms"] for r in records]
    assert len(timestamps) == len(set(timestamps)), f"重复时间戳: {mode_name}"
    if base_fps == high_fps:
        expected = list(range(0, len(truth), 30 // base_fps))
        assert indices == expected, (mode_name, indices[:10], expected[:10])
        if base_fps in v19_fixed_indices:
            assert indices == v19_fixed_indices[base_fps]

    counts = Counter()
    first_draw_ms = None
    first_draw_frame = None
    draw_advance_ms = None

    for rec in records:
        i = rec["src_frame"]
        if not draw["time"] <= i / 30.0 < stop:
            continue
        tiles = rec["tiles"]
        cards = truth[i]
        links = match([{"quad": t["quad_px"]} for t in cards], tiles)
        matched_pred = set(links.values())

        # Count unmatched named false positives and non-clear named predictions.
        counts["unmatched_named"] += sum(
            1 for j, p in enumerate(tiles) if j not in matched_pred and p["code"]
        )
        for j, t in enumerate(cards):
            pred = tiles[links[j]] if j in links else None
            if pred and pred["code"]:
                if t["surface"] != "face":
                    counts["back_or_edge_named"] += 1
                elif (
                    t["visible"] < 64 or cv2.contourArea(np.float32(t["quad_px"])) < 320
                ):
                    counts["occluded_or_small_named"] += 1

            if t["surface"] != "face" or not t["visible"]:
                continue
            if t["zone"] == "hand" and t["seat"] != seat:
                continue
            if t["id"] == draw["tiles"][0]:
                labels = ("draw",)
            elif t["zone"] == "hand":
                labels = ("standing",)
            elif t["zone"] == "river":
                labels = ("public", "river")
            elif t["zone"] == "meld":
                labels = ("public", "meld")
            else:
                continue

            for lb in labels:
                counts[lb + "_seen"] += 1
            if t["visible"] < 64 or cv2.contourArea(np.float32(t["quad_px"])) < 320:
                continue
            for lb in labels:
                counts[lb + "_clear"] += 1
            if pred is None:
                continue
            for lb in labels:
                counts[lb + "_detected"] += 1
            if pred["code"] == t["code"]:
                for lb in labels:
                    counts[lb + "_correct"] += 1
                if "draw" in labels and first_draw_frame is None:
                    first_draw_frame = i
                    first_draw_ms = rec["t_ms"]
                    draw_advance_ms = round(1000.0 * (stop - i / 30.0), 2)
            elif pred["code"]:
                for lb in labels:
                    counts[lb + "_wrong"] += 1

    # Score observer / whole-hand / discards if present
    obs_rows = run_data["observer_rows"]
    own_hand_f0 = sum(1 for t in truth[0] if t["zone"] == "hand" and t["seat"] == seat)
    own_meld_f0 = sum(1 for t in truth[0] if t["zone"] == "meld" and t["seat"] == seat)
    clip_starts_mid_round = float(spec["start"]) > 0.0
    in_clip_hand_evaluable = own_hand_f0 == 13 and own_meld_f0 == 0

    observer_summary = None
    if obs_rows:
        whole_hand_first_ms = None
        whole_hand_advance_ms = None
        whole_hand_ready_frames = 0
        whole_hand_exact_frames = 0
        whole_hand_wrong_ready_frames = 0
        conflict_frames = 0
        reset_frames = 0
        duplicate_frames = 0
        discards = []
        river_excess_frames = 0
        meld_excess_frames = 0
        river_wrong_code_instances = 0
        meld_wrong_code_instances = 0

        for row in obs_rows:
            i = row["src_frame"]
            conflict_frames += int(row["conflict"])
            reset_frames += int(row["reset"])
            duplicate_frames += int(row["duplicate"])
            discards.extend(row["discards"])

            cards = truth[i]
            # Ground-truth river/meld code multiset by relative seat
            gt_river = Counter(
                (_side(t["seat"], seat), t["code"])
                for t in cards
                if t["zone"] == "river"
            )
            gt_meld = Counter(
                (_side(t["seat"], seat), t["code"])
                for t in cards
                if t["zone"] == "meld"
            )
            obs_river = Counter(
                (s, c) for z, s, c in row["public_items"] if z == "river"
            )
            obs_meld = Counter((s, c) for z, s, c in row["public_items"] if z == "meld")
            r_excess = sum((obs_river - gt_river).values())
            m_excess = sum((obs_meld - gt_meld).values())
            if r_excess > 0:
                river_excess_frames += 1
                river_wrong_code_instances += r_excess
            if m_excess > 0:
                meld_excess_frames += 1
                meld_wrong_code_instances += m_excess

            if not draw["time"] <= i / 30.0 < stop:
                continue
            if row["turn"].get("state") == "ready":
                whole_hand_ready_frames += 1
                gt_hand = sorted(
                    t["code"]
                    for t in cards
                    if t["zone"] == "hand" and t["seat"] == seat
                )
                if row["hand_codes"] == gt_hand:
                    whole_hand_exact_frames += 1
                    if whole_hand_first_ms is None:
                        whole_hand_first_ms = row["t_ms"]
                        whole_hand_advance_ms = round(1000.0 * (stop - i / 30.0), 2)
                else:
                    whole_hand_wrong_ready_frames += 1

        # Truth plays inside clip before stop (short clips only have DRAW and end PLAY)
        gt_plays_before_stop = [
            e for e in events if e["action"] == "PLAY" and e["end"] < stop
        ]
        if not in_clip_hand_evaluable:
            wh_status = "无法评估整手（缺少开局手牌或已有副露前序信息）"
        elif whole_hand_first_ms is not None:
            wh_status = "短片内整手成立（短片缺少前序公开牌，不可等同整盘整手评测）"
        else:
            wh_status = "短片内未形成可用整手"

        observer_summary = {
            "clip_starts_mid_round": clip_starts_mid_round,
            "in_clip_hand_evaluable": in_clip_hand_evaluable,
            "whole_hand_status": wh_status,
            "whole_hand_first_exact_ms": whole_hand_first_ms,
            "whole_hand_advance_ms": whole_hand_advance_ms,
            "whole_hand_ready_frames": whole_hand_ready_frames,
            "whole_hand_exact_frames": whole_hand_exact_frames,
            "whole_hand_wrong_ready_frames": whole_hand_wrong_ready_frames,
            "gt_completed_plays_in_clip": len(gt_plays_before_stop),
            "emitted_discards_count": len(discards),
            "emitted_discards": discards,
            "extra_discards_cold_start": max(
                0, len(discards) - len(gt_plays_before_stop)
            ),
            "river_excess_frames": river_excess_frames,
            "river_excess_instances": river_wrong_code_instances,
            "meld_excess_frames": meld_excess_frames,
            "meld_excess_instances": meld_wrong_code_instances,
            "conflict_frames": conflict_frames,
            "reset_frames": reset_frames,
            "duplicate_frames": duplicate_frames,
        }

    # Build clean counts dict with explicit zeros for key metrics
    keys = [
        "draw_seen",
        "draw_clear",
        "draw_detected",
        "draw_correct",
        "draw_wrong",
        "standing_seen",
        "standing_clear",
        "standing_detected",
        "standing_correct",
        "standing_wrong",
        "public_seen",
        "public_clear",
        "public_detected",
        "public_correct",
        "public_wrong",
        "river_clear",
        "river_correct",
        "river_wrong",
        "meld_clear",
        "meld_correct",
        "meld_wrong",
        "unmatched_named",
        "back_or_edge_named",
        "occluded_or_small_named",
    ]
    clean_counts = {k: int(counts.get(k, 0)) for k in keys}

    return {
        "frames_sampled": len(records),
        "frames_decoded": run_data["sampler"]["raw_frames"],
        "sampled_indices": indices,
        "sampled_t_ms": timestamps,
        "counts": clean_counts,
        "draw_first_frame": first_draw_frame,
        "draw_first_ms": first_draw_ms,
        "draw_advance_ms": draw_advance_ms,
        "draw_missed_despite_clear": bool(
            clean_counts["draw_clear"] > 0 and clean_counts["draw_correct"] == 0
        ),
        "sampler": run_data["sampler"],
        "timing": run_data["timing"],
        "memory": run_data["memory"],
        "observer": observer_summary,
    }


def evaluate_clip(
    job: Path,
    reader,
    areas,
    grip,
    run_observer: bool = True,
    config: AdaptiveConfig | None = None,
) -> dict:
    """Evaluate one native 30fps clip across all 4 sampling modes causally."""
    video_path = job / "video.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    # Step 1: Strictly pixel+timestamp-only inference BEFORE opening any truth files.
    v19_fixed_indices = {
        fps: [round(t * 30.0 / 1000.0) for _, t, _ in v19_sample(video_path, fps)]
        for fps in (5, 15, 30)
    }
    raw_runs = {}
    for mode_name, base_fps, high_fps in MODES:
        raw_runs[mode_name] = _run_mode_causal(
            video_path,
            base_fps,
            high_fps,
            reader,
            areas,
            grip,
            run_observer=run_observer,
            config=config,
        )

    dynamic = {r["src_frame"] for r in raw_runs["adaptive_5_15"]["records"]}
    if not set(v19_fixed_indices[5]) <= dynamic <= set(v19_fixed_indices[15]):
        raise ValueError("动态取帧未保留原始低帧率时点或偏离高帧率时间网格")

    # Step 2: Open ground truth only after all predictions are complete.
    spec = json.loads((job / "settings.json").read_text())
    meta = json.loads((job / "events.json").read_text())
    record = json.loads((job / "record.json").read_text())
    with (job / "frames.jsonl").open() as fp:
        truth = [json.loads(line)["tiles"] for line in fp]

    assert spec["format"] == [1024, 576, 30], spec["format"]
    assert spec["frames"] == len(truth) == len(raw_runs["fixed_30"]["records"])

    seat = meta["config"]["seat"]
    events = meta["events"]
    draw = next(e for e in events if e["seat"] == seat and e["action"] == "DRAW")
    stop = next(
        e["time"]
        for e in events
        if e["seat"] == seat and e["action"] == "PLAY" and e["time"] > draw["time"]
    )
    draw_clear_indices = []
    for k, cards in enumerate(truth):
        if not draw["time"] <= k / 30.0 < stop:
            continue
        for t in cards:
            if (
                t["id"] == draw["tiles"][0]
                and t["surface"] == "face"
                and t["visible"] >= 64
                and cv2.contourArea(np.float32(t["quad_px"])) >= 320
            ):
                draw_clear_indices.append(k)

    modes_report = {}
    for mode_name, base_fps, high_fps in MODES:
        modes_report[mode_name] = _score_mode(
            mode_name,
            base_fps,
            high_fps,
            raw_runs[mode_name],
            truth,
            meta,
            spec,
            v19_fixed_indices,
        )

    profile = meta["config"].get(
        "v19_condition", meta["config"].get("v19_profile", "reference")
    )
    wall = _wall_digest(record["wall"])

    # Same-timeline frame table across all 4 modes
    timeline_table = {
        "native_fps": 30,
        "total_frames": len(truth),
        "draw_start_s": round(draw["time"], 4),
        "play_start_s": round(stop, 4),
        "draw_clear_indices": draw_clear_indices,
        "fixed_5_indices": modes_report["fixed_5"]["sampled_indices"],
        "adaptive_5_15_indices": modes_report["adaptive_5_15"]["sampled_indices"],
        "fixed_15_indices": modes_report["fixed_15"]["sampled_indices"],
        "fixed_30_count": len(truth),
        "adaptive_episodes": modes_report["adaptive_5_15"]["sampler"]["episodes"],
    }

    return {
        "group": job.parent.name,
        "profile": profile,
        "clip": job.name,
        "wall": wall,
        "source_start_s": spec["start"],
        "length_s": spec["length"],
        "native_frames": spec["frames"],
        "draw_code": draw["code"],
        "draw_tile_id": draw["tiles"][0],
        "draw_clear_frames_30fps": len(draw_clear_indices),
        "modes": modes_report,
        "timeline": timeline_table,
    }


def _aggregate(clips: list[dict]) -> dict:
    summary = {}
    for mode_name, _, _ in MODES:
        c = Counter()
        frames_sampled = 0
        frames_decoded = 0
        decode_motion_ms = 0.0
        motion_ms = 0.0
        reader_ms = 0.0
        observer_ms = 0.0
        reader_total_ms = 0.0
        full_total_ms = 0.0
        draw_hit_clips = 0
        draw_clear_clips = 0
        advances = []
        whole_hand_exact_clips = 0
        whole_hand_advances = []
        extra_discards = 0
        obs_conflicts = 0
        obs_resets = 0
        obs_river_excess_frames = 0
        obs_meld_excess_frames = 0
        trigger_ratios = []
        trigger_latencies = []

        for clip in clips:
            m = clip["modes"][mode_name]
            frames_sampled += m["frames_sampled"]
            frames_decoded += m["frames_decoded"]
            decode_motion_ms += m["timing"]["decode_and_motion_ms"]
            motion_ms += m["timing"]["motion_ms"]
            reader_ms += m["timing"]["reader_ms"]
            observer_ms += m["timing"]["observer_ms"]
            reader_total_ms += m["timing"]["reader_total_ms"]
            full_total_ms += m["timing"]["full_pipeline_total_ms"]
            c.update(m["counts"])
            if clip["draw_clear_frames_30fps"] > 0:
                draw_clear_clips += 1
            if m["draw_advance_ms"] is not None:
                draw_hit_clips += 1
                advances.append(m["draw_advance_ms"])
            trigger_ratios.append(m["sampler"]["trigger_time_ratio"])
            for ep in m["sampler"]["episodes"]:
                if ep["trigger_latency_ms"] is not None:
                    trigger_latencies.append(ep["trigger_latency_ms"])
            obs = m["observer"]
            if obs is not None:
                if obs["whole_hand_advance_ms"] is not None:
                    whole_hand_exact_clips += 1
                    whole_hand_advances.append(obs["whole_hand_advance_ms"])
                extra_discards += obs["extra_discards_cold_start"]
                obs_conflicts += obs["conflict_frames"]
                obs_resets += obs["reset_frames"]
                obs_river_excess_frames += obs["river_excess_frames"]
                obs_meld_excess_frames += obs["meld_excess_frames"]

        summary[mode_name] = {
            "clips": len(clips),
            "frames_sampled": frames_sampled,
            "frames_decoded": frames_decoded,
            "draw_clips_with_clear_30fps": draw_clear_clips,
            "draw_clips_read_correct": draw_hit_clips,
            "mean_draw_advance_ms": round(sum(advances) / len(advances), 2)
            if advances
            else None,
            "counts": dict(c),
            "mean_trigger_time_ratio": round(
                sum(trigger_ratios) / len(trigger_ratios), 4
            )
            if trigger_ratios
            else 0.0,
            "mean_trigger_latency_ms": round(
                sum(trigger_latencies) / len(trigger_latencies), 2
            )
            if trigger_latencies
            else None,
            "timing": {
                "motion_ms": round(motion_ms, 2),
                "decode_and_motion_ms": round(decode_motion_ms, 2),
                "reader_ms": round(reader_ms, 2),
                "observer_ms": round(observer_ms, 2),
                "reader_total_ms": round(reader_total_ms, 2),
                "full_pipeline_total_ms": round(full_total_ms, 2),
            },
            "observer": {
                "in_clip_whole_hand_exact_clips": whole_hand_exact_clips,
                "mean_whole_hand_advance_ms": round(
                    sum(whole_hand_advances) / len(whole_hand_advances), 2
                )
                if whole_hand_advances
                else None,
                "extra_discards_cold_start": extra_discards,
                "conflict_frames": obs_conflicts,
                "reset_frames": obs_resets,
                "river_excess_frames": obs_river_excess_frames,
                "meld_excess_frames": obs_meld_excess_frames,
            },
        }
    return summary


def discover_clips(root: Path, groups: list[str]) -> list[Path]:
    """Return clip directories by group order without opening truth metadata."""
    found = []
    for g in groups:
        gdir = root / g
        if not gdir.is_dir():
            continue
        found.extend(video.parent for video in sorted(gdir.glob("*/video.mp4")))
    return found


def run_eval(
    root: Path,
    groups: list[str],
    reader_name: str = "v19",
    run_observer: bool = True,
    max_clips: int = 0,
    config: AdaptiveConfig | None = None,
) -> dict:
    cv2.setNumThreads(2)
    jobs = discover_clips(root, groups)
    if max_clips > 0:
        jobs = jobs[:max_clips]
    if not jobs:
        raise ValueError(f"未在 {root} 找到可评测短片")

    reader = VisionReader() if reader_name == "v19" else DualReader()
    areas = layout() if run_observer else None
    grip = Moving() if run_observer else None
    cfg = config or AdaptiveConfig()

    clips = []
    try:
        for job in jobs:
            entry = evaluate_clip(
                job,
                reader,
                areas,
                grip,
                run_observer=run_observer,
                config=cfg,
            )
            clips.append(entry)
            m5 = entry["modes"]["fixed_5"]
            md = entry["modes"]["adaptive_5_15"]
            m15 = entry["modes"]["fixed_15"]
            m30 = entry["modes"]["fixed_30"]
            print(
                f"{entry['group']:8s} {entry['profile']:14s} "
                f"frames=[5:{m5['frames_sampled']}, dyn:{md['frames_sampled']}, 15:{m15['frames_sampled']}, 30:{m30['frames_sampled']}] "
                f"draw_ok=[{m5['counts']['draw_correct']}/{m5['counts']['draw_clear']}, "
                f"{md['counts']['draw_correct']}/{md['counts']['draw_clear']}, "
                f"{m15['counts']['draw_correct']}/{m15['counts']['draw_clear']}, "
                f"{m30['counts']['draw_correct']}/{m30['counts']['draw_clear']}] "
                f"adv_ms=[{m5['draw_advance_ms']}, {md['draw_advance_ms']}, {m15['draw_advance_ms']}, {m30['draw_advance_ms']}] "
                f"pub_err=[{m5['counts']['public_wrong']}, {md['counts']['public_wrong']}, {m15['counts']['public_wrong']}, {m30['counts']['public_wrong']}]",
                flush=True,
            )
    finally:
        reader.worker.shutdown()

    walls = sorted({c["wall"] for c in clips})
    draw_starts = sorted({c["source_start_s"] for c in clips})
    by_group = {}
    for g in groups:
        g_clips = [c for c in clips if c["group"] == g]
        if g_clips:
            by_group[g] = _aggregate(g_clips)

    return {
        "metadata": {
            "reader": reader_name,
            "run_observer": run_observer,
            "opencv_threads": 2,
            "groups": groups,
            "clip_count": len(clips),
            "unique_walls": len(walls),
            "walls": walls,
            "unique_draw_actions": len(draw_starts),
            "source_starts_s": draw_starts,
            "cross_round_gain_claimable": False,
            "scope_note": (
                "本批原生 30fps 短片全部来自同一副开发验证牌墙的两次摸牌动作，"
                "短片缺少前序整盘信息，不能当作多盘独立评测，也不能据此宣称跨盘增益。"
            ),
            "config": asdict(cfg),
            "process_max_rss_mb": _peak_rss_mb(),
            "reproduce_command": (
                "OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "
                ".venv/bin/python -B "
                "brain/vision/tiles/adaptive_eval.py build/v19 -o report.json"
            ),
        },
        "summary_all": _aggregate(clips),
        "summary_by_group": by_group,
        "clips": clips,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="v19 素材根目录，如 build/v19")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["mid", "shots", "controls"],
        help="分组顺序（默认优先 mid，再 shots、controls）",
    )
    parser.add_argument("--reader", choices=("v19", "v183"), default="v19")
    parser.add_argument(
        "--skip-observer",
        action="store_true",
        help="仅运行 reader 级评测，不跑 Observer/TurnMemory",
    )
    parser.add_argument("--max-clips", type=int, default=0)
    args = parser.parse_args()
    report = run_eval(
        args.root,
        args.groups,
        reader_name=args.reader,
        run_observer=not args.skip_observer,
        max_clips=args.max_clips,
    )
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print("已保存评测报告:", args.output, flush=True)

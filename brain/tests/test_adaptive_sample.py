"""Unit tests for causal adaptive sampling (positive, negative, causality, and edge cases)."""

import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TILES_DIR = ROOT / "brain/vision/tiles"
if str(TILES_DIR) not in sys.path:
    sys.path.insert(0, str(TILES_DIR))

import cv2
import numpy as np

import adaptive_sample as asap
from v19 import sample as v19_sample


def make_table_frame(
    width=320,
    height=180,
    shift_x=0,
    shift_y=0,
    hand_x=None,
    hand_y=None,
    hand_val=235,
    upper_patch_x=None,
    brightness_delta=0,
):
    """Synthesize a deterministic textured table scene for pure-pixel tests."""
    rng = np.random.default_rng(12345)
    # Build a larger canvas so global shifts simulate realistic head panning.
    pad = 80
    canvas = np.full((height + 2 * pad, width + 2 * pad, 3), 48, dtype=np.uint8)
    # Textured table grid + mock tiles in upper and lower regions.
    for y in range(10, height + 2 * pad - 10, 24):
        for x in range(10, width + 2 * pad - 10, 28):
            color = int(rng.integers(70, 175))
            cv2.rectangle(canvas, (x, y), (x + 16, y + 12), (color, color, color), -1)
            cv2.rectangle(canvas, (x, y), (x + 16, y + 12), (25, 25, 25), 1)
    y0 = pad + int(shift_y)
    x0 = pad + int(shift_x)
    img = canvas[y0 : y0 + height, x0 : x0 + width].copy()
    if hand_x is not None and hand_y is not None:
        cv2.rectangle(
            img,
            (int(hand_x), int(hand_y)),
            (int(hand_x) + 46, int(hand_y) + 34),
            (hand_val, hand_val, hand_val),
            -1,
        )
        cv2.rectangle(
            img,
            (int(hand_x), int(hand_y)),
            (int(hand_x) + 46, int(hand_y) + 34),
            (20, 20, 20),
            2,
        )
    if upper_patch_x is not None:
        cv2.rectangle(
            img,
            (int(upper_patch_x), 18),
            (int(upper_patch_x) + 36, 48),
            (240, 240, 240),
            -1,
        )
    if brightness_delta:
        img = np.clip(img.astype(np.int16) + int(brightness_delta), 0, 255).astype(
            np.uint8
        )
    return img


def make_stream(timestamps, frame_fn):
    return [
        (idx, float(t), frame_fn(idx, float(t))) for idx, t in enumerate(timestamps)
    ]


class TestAdaptiveSampleTimestamps(unittest.TestCase):
    def test_burst_does_not_shift_the_original_grid(self):
        from unittest.mock import patch

        for start in (1, 3, 5, 8):
            eng = asap.AdaptiveSampler()
            img = make_table_frame()

            def detect(ms, frame):
                i = round(ms * 30 / 1000)
                return (False, 0.0, 0.0, float(i == start), 0.0)

            with patch.object(eng, "_analyze_motion", side_effect=detect):
                chosen = {i for i in range(90) if eng.step(i * 1000 / 30, img).emit}
            self.assertTrue(set(range(0, 90, 6)) <= chosen)
            self.assertTrue(chosen <= set(range(0, 90, 2)))

    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ValueError):
            asap.AdaptiveSampler(base_fps=0, high_fps=15)
        with self.assertRaises(ValueError):
            asap.AdaptiveSampler(base_fps=15, high_fps=5)
        with self.assertRaises(ValueError):
            asap.AdaptiveSampler(base_fps=5, high_fps=61)
        with self.assertRaises(ValueError):
            asap.AdaptiveSampler(gap_ms=0)

    def test_invalid_timestamp_or_image_rejected(self):
        sampler = asap.AdaptiveSampler()
        img = make_table_frame()
        with self.assertRaises(ValueError):
            sampler.step(float("nan"), img)
        with self.assertRaises(ValueError):
            sampler.step(float("inf"), img)
        with self.assertRaises(ValueError):
            sampler.step(0.0, None)

    def test_native_5fps_matches_baseline_even_with_motion(self):
        ts = [200.0 * k for k in range(20)]
        stream = make_stream(
            ts,
            lambda i, t: make_table_frame(
                hand_x=60 + 14 * i if 3 <= i <= 10 else None, hand_y=120
            ),
        )
        base_out = list(asap.sample_stream(stream, base_fps=5, high_fps=5))
        dyn_out = list(asap.sample_stream(stream, base_fps=5, high_fps=15))
        self.assertEqual([t for _, t, _ in base_out], ts)
        self.assertEqual(
            [(i, t) for i, t, _ in dyn_out], [(i, t) for i, t, _ in base_out]
        )
        for (_, _, a), (_, _, b) in zip(base_out, dyn_out, strict=True):
            self.assertIs(a, b)

    def test_native_15fps_and_30fps_fixed_match_v19_grid(self):
        for src_fps in (15, 30):
            ts = [round(k * 1000.0 / src_fps, 3) for k in range(src_fps * 2)]
            img = make_table_frame()
            stream = [(k, t, img) for k, t in enumerate(ts)]
            for target_fps in (5, 15, 30):
                got = [
                    t
                    for _, t, _ in asap.sample_stream(
                        stream, base_fps=target_fps, high_fps=target_fps
                    )
                ]
                # Expected v19.sample grid without duplicating input frames
                expected = []
                next_ms = 0.0
                for t in ts:
                    if t + 0.01 < next_ms:
                        continue
                    expected.append(t)
                    next_ms = (
                        (int((t + 0.01) * target_fps / 1000.0) + 1)
                        * 1000.0
                        / target_fps
                    )
                self.assertEqual(got, expected, f"src={src_fps} target={target_fps}")

    def test_vfr_sparse_and_irregular_respects_time_not_frame_count(self):
        img = make_table_frame()
        # Sparse stream (>200ms spacing but <=700ms gap): every frame emitted once
        sparse = [(i, t, img) for i, t in enumerate([0.0, 260.0, 540.0, 810.0])]
        got_sparse = [
            t for _, t, _ in asap.sample_stream(sparse, base_fps=5, high_fps=15)
        ]
        self.assertEqual(got_sparse, [0.0, 260.0, 540.0, 810.0])

        # Irregular VFR with late frame near slot edge: [0, 395, 405] must NOT emit 10ms apart!
        vfr = [
            (i, t, img)
            for i, t in enumerate([0.0, 18.0, 55.0, 395.0, 405.0, 590.0, 600.0])
        ]
        got_vfr = [t for _, t, _ in asap.sample_stream(vfr, base_fps=5, high_fps=15)]
        self.assertEqual(got_vfr[0], 0.0)
        self.assertIn(395.0, got_vfr)
        self.assertNotIn(405.0, got_vfr)
        for a, b in zip(got_vfr, got_vfr[1:]):
            self.assertGreaterEqual(b - a, 195.0)

    def test_duplicate_timestamps_skipped_never_double_counted(self):
        img_a = make_table_frame()
        img_b = make_table_frame(hand_x=110, hand_y=120)
        raw = [
            (0, 0.0, img_a),
            (1, 0.0, img_b),
            (2, 66.667, img_a),
            (3, 66.667, img_b),
            (4, 200.0, img_a),
            (5, 200.0, img_b),
            (6, 400.0, img_a),
        ]
        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(asap.sample_stream(raw, sampler=sampler))
        emitted_ts = [t for _, t, _ in out]
        self.assertEqual(len(emitted_ts), len(set(emitted_ts)))
        self.assertEqual(sampler.stats["duplicates_skipped"], 3)
        self.assertEqual([i for i, _, _ in out], list(range(len(out))))

    def test_stream_gap_resets_without_false_burst(self):
        # Scene changes dramatically across a 1.5s dropout, then stays static.
        before = [make_table_frame() for _ in range(5)]
        after = [make_table_frame(hand_x=140, hand_y=120) for _ in range(15)]
        raw = [(i, round(i * 1000.0 / 30, 3), im) for i, im in enumerate(before)]
        raw += [
            (5 + i, round(1500.0 + i * 1000.0 / 30, 3), im)
            for i, im in enumerate(after)
        ]
        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(asap.sample_stream(raw, sampler=sampler))
        emitted_ts = [t for _, t, _ in out]
        self.assertEqual(sampler.stats["gaps"], 1)
        self.assertEqual(sampler.segment, 2)
        self.assertIn(1500.0, emitted_ts)
        # No false burst triggered by the jump across dropout
        self.assertEqual(len(sampler.episodes), 0)

    def test_backward_seek_resets_and_emits_new_target(self):
        img = make_table_frame()
        raw = [
            (0, 0.0, img),
            (1, 200.0, img),
            (2, 400.0, img),
            (3, 100.0, make_table_frame(hand_x=120, hand_y=120)),
            (4, 133.333, make_table_frame(hand_x=120, hand_y=120)),
            (5, 300.0, make_table_frame(hand_x=120, hand_y=120)),
        ]
        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(asap.sample_stream(raw, sampler=sampler))
        emitted_ts = [t for _, t, _ in out]
        self.assertEqual(sampler.stats["seeks"], 1)
        self.assertEqual(sampler.segment, 2)
        self.assertEqual(emitted_ts, [0.0, 200.0, 400.0, 100.0, 300.0])
        self.assertEqual(len(sampler.episodes), 0)

    def test_last_frame_single_frame_and_empty_stream(self):
        img = make_table_frame()
        # Empty stream
        self.assertEqual(list(asap.sample_stream([], base_fps=5, high_fps=15)), [])
        # Single frame
        one = list(asap.sample_stream([(0, 0.0, img)], base_fps=5, high_fps=15))
        self.assertEqual(len(one), 1)
        self.assertEqual((one[0][0], one[0][1]), (0, 0.0))
        # Last frame not due is not duplicated; EOF duplicate timestamp is skipped
        raw = [
            (0, 0.0, img),
            (1, 33.333, img),
            (2, 200.0, img),
            (3, 233.333, img),
            (4, 233.333, img),
        ]
        out = list(asap.sample_stream(raw, base_fps=5, high_fps=15))
        self.assertEqual([t for _, t, _ in out], [0.0, 200.0])
        # Last frame exactly due IS emitted once
        raw_due = [(0, 0.0, img), (1, 100.0, img), (2, 200.0, img)]
        out_due = list(asap.sample_stream(raw_due, base_fps=5, high_fps=15))
        self.assertEqual([t for _, t, _ in out_due], [0.0, 200.0])


class TestAdaptiveTriggerAndSuppression(unittest.TestCase):
    def test_static_scene_stays_at_5fps(self):
        img = make_table_frame()
        ts = [round(k * 1000.0 / 30, 3) for k in range(90)]
        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(
            asap.sample_stream([(i, t, img) for i, t in enumerate(ts)], sampler=sampler)
        )
        self.assertEqual(len(out), 15)
        self.assertEqual(len(sampler.episodes), 0)

    def test_hand_motion_triggers_burst_and_recovers_with_cooldown(self):
        # 0..0.6s static, 0.6..0.95s moving hand in lower band, 0.95..3.0s static
        ts = [round(k * 1000.0 / 30, 3) for k in range(90)]

        def frame_at(i, t):
            if 18 <= i <= 28:
                return make_table_frame(hand_x=40 + (i - 18) * 18, hand_y=122)
            return make_table_frame()

        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(asap.sample_stream(make_stream(ts, frame_at), sampler=sampler))
        self.assertGreaterEqual(len(sampler.episodes), 1)
        ep = sampler.episodes[0]
        self.assertLessEqual(ep["start_ms"], 700.0)
        self.assertIsNotNone(ep["first_emitted_ms"])
        self.assertGreaterEqual(ep["trigger_latency_ms"], 0.0)
        self.assertLessEqual(ep["trigger_latency_ms"], 75.0)
        self.assertIsNotNone(ep["end_ms"])
        self.assertLessEqual(ep["duration_ms"], sampler.config.max_burst_ms + 40.0)
        # More frames than fixed 5fps (15), strictly fewer than fixed 15fps (45)
        self.assertGreater(len(out), 15)
        self.assertLess(len(out), 35)
        # After burst ends, returns to 5fps spacing (~200ms)
        post = [t for _, t, _ in out if t >= ep["end_ms"] + 50.0]
        for a, b in zip(post, post[1:]):
            self.assertGreaterEqual(b - a, 195.0)

    def test_occlusion_uncovering_in_hand_zone_triggers_burst(self):
        # Gradual brightening/uncovering in lower hand zone over ~133ms
        ts = [round(k * 1000.0 / 30, 3) for k in range(75)]

        def frame_at(i, t):
            if i < 15:
                return make_table_frame(hand_x=180, hand_y=120, hand_val=55)
            if 15 <= i <= 20:
                val = 55 + int((i - 15) * 38)
                return make_table_frame(hand_x=180, hand_y=120, hand_val=min(245, val))
            return make_table_frame(hand_x=180, hand_y=120, hand_val=245)

        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(asap.sample_stream(make_stream(ts, frame_at), sampler=sampler))
        self.assertGreaterEqual(len(sampler.episodes), 1)
        self.assertGreater(len(out), 13)
        self.assertLess(len(out), 35)

    def test_slow_occlusion_ramp_triggers_via_horizon(self):
        # Each 33ms step changes by only +10 (< diff_thresh=20), so single-step motion
        # stays below threshold while the 100ms occlusion horizon sees +30..+40!
        ts = [round(k * 1000.0 / 30, 3) for k in range(75)]

        def frame_at(i, t):
            if i < 15:
                val = 60
            elif i <= 27:
                val = min(240, 60 + (i - 14) * 10)
            else:
                val = 240
            return make_table_frame(hand_x=180, hand_y=120, hand_val=val)

        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        list(asap.sample_stream(make_stream(ts, frame_at), sampler=sampler))
        self.assertGreaterEqual(len(sampler.episodes), 1)
        self.assertEqual(sampler.episodes[0]["trigger_reason"], "occlusion_change")

    def test_resolution_change_mid_stream_is_safe(self):
        ts = [round(k * 1000.0 / 30, 3) for k in range(24)]
        raw = [
            (
                i,
                t,
                make_table_frame(width=320, height=180)
                if i < 12
                else make_table_frame(width=480, height=270),
            )
            for i, t in enumerate(ts)
        ]
        out = list(asap.sample_stream(raw, base_fps=5, high_fps=15))
        self.assertGreaterEqual(len(out), 4)

    def test_global_head_turn_suppressed(self):
        # Rapid continuous horizontal pan across whole frame (simulating head turn)
        ts = [round(k * 1000.0 / 30, 3) for k in range(60)]
        stream = make_stream(
            ts, lambda i, t: make_table_frame(shift_x=int(-40 + i * 2))
        )
        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(asap.sample_stream(stream, sampler=sampler))
        self.assertGreater(sampler.stats["head_turn_frames"], 40)
        self.assertEqual(len(sampler.episodes), 0)
        self.assertEqual(len(out), 10)  # stays strictly at 5fps

    def test_global_glare_pulse_suppressed(self):
        # Uniform brightness pulse affecting upper and lower equally
        ts = [round(k * 1000.0 / 30, 3) for k in range(60)]
        stream = make_stream(
            ts,
            lambda i, t: make_table_frame(brightness_delta=40 if 15 <= i <= 25 else 0),
        )
        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(asap.sample_stream(stream, sampler=sampler))
        self.assertEqual(len(sampler.episodes), 0)
        self.assertEqual(len(out), 10)

    def test_upper_table_only_motion_does_not_trigger(self):
        # Motion only in upper opponent band must not trigger hand-zone burst
        ts = [round(k * 1000.0 / 30, 3) for k in range(60)]
        stream = make_stream(
            ts,
            lambda i, t: make_table_frame(
                upper_patch_x=30 + (i - 15) * 14 if 15 <= i <= 28 else None
            ),
        )
        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out = list(asap.sample_stream(stream, sampler=sampler))
        self.assertEqual(len(sampler.episodes), 0)
        self.assertEqual(len(out), 10)

    def test_live_rate_switch_preserves_segment_and_continuity(self):
        ts = [round(k * 1000.0 / 30, 3) for k in range(90)]
        stream = make_stream(
            ts,
            lambda i, t: make_table_frame(
                hand_x=40 + (i - 20) * 16 if 20 <= i <= 32 else None, hand_y=120
            ),
        )
        sampler = asap.AdaptiveSampler(base_fps=5, high_fps=5)
        emitted = []
        for raw_i, t_ms, img in stream:
            if raw_i == 15:
                sampler.set_rates(5, 15)
            elif raw_i == 35:
                sampler.set_rates(15, 15)
            elif raw_i == 55:
                sampler.set_rates(5, 15)
            elif raw_i == 70:
                sampler.set_rates(5, 5)
            dec = sampler.step(t_ms, img)
            if dec.emit:
                emitted.append((dec.index, dec.t_ms))
        sampler.finish()
        self.assertEqual(sampler.segment, 1)
        self.assertEqual([i for i, _ in emitted], list(range(len(emitted))))
        for (_, a), (_, b) in zip(emitted, emitted[1:]):
            self.assertGreater(b, a)
            self.assertLessEqual(b - a, 210.0)  # never causes >700ms tracker reset

    def test_burst_duration_is_time_based_not_frame_count(self):
        # Same physical motion over 0.3s rendered at 30fps vs 15fps
        durations = []
        for fps in (30, 15):
            n = fps * 3
            ts = [round(k * 1000.0 / fps, 3) for k in range(n)]

            def frame_at(i, t):
                if 600.0 <= t <= 900.0:
                    pos = 40 + int((t - 600.0) * 0.5)
                    return make_table_frame(hand_x=pos, hand_y=122)
                return make_table_frame()

            sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
            list(asap.sample_stream(make_stream(ts, frame_at), sampler=sampler))
            self.assertGreaterEqual(len(sampler.episodes), 1)
            durations.append(sampler.episodes[0]["duration_ms"])
        # Burst durations in ms must remain comparable (within 200ms), not 2x different!
        self.assertLess(abs(durations[0] - durations[1]), 200.0)


class TestCausalityAndRealClips(unittest.TestCase):
    def test_strict_causality_on_future_frame_replacement(self):
        # Synthetic stream: replace all frames after cutoff T=1100ms with wild noise
        rng = np.random.default_rng(7)
        ts = [round(k * 1000.0 / 30, 3) for k in range(90)]
        base_frames = [
            make_table_frame(
                hand_x=50 + (i - 18) * 16 if 18 <= i <= 30 else None, hand_y=122
            )
            for i in range(90)
        ]
        cutoff = 1100.0
        perturbed = [
            im if t <= cutoff else rng.integers(0, 256, size=im.shape, dtype=np.uint8)
            for t, im in zip(ts, base_frames)
        ]
        s1 = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out1 = [
            (i, t)
            for i, t, _ in asap.sample_stream(
                [(k, t, im) for k, (t, im) in enumerate(zip(ts, base_frames))],
                sampler=s1,
            )
            if t <= cutoff
        ]
        s2 = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        out2 = [
            (i, t)
            for i, t, _ in asap.sample_stream(
                [(k, t, im) for k, (t, im) in enumerate(zip(ts, perturbed))], sampler=s2
            )
            if t <= cutoff
        ]
        self.assertEqual(out1, out2)
        ep1 = [e["start_ms"] for e in s1.episodes if e["start_ms"] <= cutoff]
        ep2 = [e["start_ms"] for e in s2.episodes if e["start_ms"] <= cutoff]
        self.assertEqual(ep1, ep2)

    def test_adaptive_sample_is_independent_of_eval_and_truth(self):
        src = (TILES_DIR / "adaptive_sample.py").read_text()
        tree = ast.parse(src)
        forbidden = {
            "adaptive_eval",
            "evaluate",
            "assessment",
            "v19_shots",
            "v19_pairs",
            "replay_score",
        }
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported.isdisjoint(forbidden), imported & forbidden)

    def test_real_mid_reference_and_turn_clips(self):
        mid_ref = ROOT / "build/v19/mid/d3af96074a26427f/video.mp4"
        mid_turn = ROOT / "build/v19/mid/1a95969b6a80481f/video.mp4"
        if not mid_ref.is_file() or not mid_turn.is_file():
            self.skipTest("需要本机原生 30 帧中盘样本")

        # Fixed modes match v19.sample timestamps exactly
        for fps in (5, 15, 30):
            v19_ts = [t for _, t, _ in v19_sample(mid_ref, fps)]
            our_ts = [t for _, t, _ in asap.sample(mid_ref, base_fps=fps, high_fps=fps)]
            self.assertEqual(our_ts, v19_ts)

        # Adaptive on mid/reference: fewer frames than 15fps, hits brief clear window (1266..1367ms)
        ref_sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        ref_out = [(i, t) for i, t, _ in asap.sample(mid_ref, sampler=ref_sampler)]
        ref_ts = [t for _, t in ref_out]
        self.assertEqual(len(ref_ts), len(set(ref_ts)))
        self.assertEqual([i for i, _ in ref_out], list(range(len(ref_out))))
        self.assertGreater(len(ref_out), 14)
        self.assertLess(len(ref_out), 35)
        self.assertTrue(any(1260.0 <= t <= 1375.0 for t in ref_ts), ref_ts)

        # Real-clip causality check: perturb frames after 1400ms
        from predict import frames as read_frames

        raw_ref = list(read_frames(mid_ref, 1, 0))
        cutoff = 1400.0
        rng = np.random.default_rng(99)
        pert_ref = [
            (
                k,
                t,
                im
                if t <= cutoff
                else rng.integers(0, 256, size=im.shape, dtype=np.uint8),
            )
            for k, t, im in raw_ref
        ]
        s_pert = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        pert_out = [
            (i, t)
            for i, t, _ in asap.sample_stream(pert_ref, sampler=s_pert)
            if t <= cutoff
        ]
        self.assertEqual([(i, t) for i, t in ref_out if t <= cutoff], pert_out)

        # Adaptive on mid/turn_only: detects head turn & stays well below fixed 15fps
        turn_sampler = asap.AdaptiveSampler(base_fps=5, high_fps=15)
        turn_out = [(i, t) for i, t, _ in asap.sample(mid_turn, sampler=turn_sampler)]
        self.assertGreater(turn_sampler.stats["head_turn_frames"], 35)
        self.assertLess(len(turn_out), 30)

    def test_v19_inference_does_not_import_adaptive_eval(self):
        for fname in ("v19.py", "adaptive_sample.py"):
            tree = ast.parse((TILES_DIR / fname).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertNotIn("adaptive_eval", a.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn("adaptive_eval", node.module)

    def test_downstream_observer_survives_adaptive_rate_switches(self):
        from v182 import Observer

        obs = Observer()
        # Synthetic monotonic adaptive stream switching 200ms -> 66.7ms -> 200ms
        ts = [0.0, 200.0, 266.667, 333.333, 400.0, 600.0, 800.0]
        eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        segments = []
        resets = []
        duplicates = []
        for i, t in enumerate(ts):
            row = {
                "frame": i,
                "t_ms": t,
                "size": [1024, 576],
                "motion": None if i == 0 else eye,
                "tiles": [],
            }
            out = obs.step(row)
            segments.append(out["segment"])
            resets.append(out["reset"])
            duplicates.append(out.get("duplicate", False))
        self.assertEqual(set(segments), {1})
        self.assertFalse(any(resets))
        self.assertFalse(any(duplicates))


if __name__ == "__main__":
    unittest.main()

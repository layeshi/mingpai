"""Boundary and counterexample tests for the separate acquisition probe."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from brain.vision.tiles import capture_probe as probe


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((180, 320, 3), 32, np.uint8)

    def test_native_phases_partition_without_padding(self):
        for n in (0, 1, 5, 6, 69, 84):
            phases = [[i for i in range(n) if probe.fixed(i, 5, p)] for p in range(6)]
            self.assertEqual(sorted(i for phase in phases for i in phase), list(range(n)))
            self.assertEqual(phases[0], list(range(0, n, 6)))
            self.assertEqual([i for i in range(n) if probe.fixed(i, 15)], list(range(0, n, 2)))
        for rate, phase in ((5, 6), (15, -1), (60, 0)):
            with self.assertRaises(ValueError):
                probe.fixed(1, rate, phase)

    def test_cannot_preload_future_or_duplicate(self):
        ring = probe.Ring(15, "motion")
        ring.push(0, self.image, False)
        with self.assertRaises(ValueError):
            ring.push(2, self.image, True)
        with self.assertRaises(ValueError):
            ring.push(0, self.image, True)
        ring.push(1, self.image, False)
        self.assertIsNone(ring.take(1))
        with self.assertRaises(ValueError):
            ring.take(0)
        with self.assertRaises(ValueError):
            ring.take(2)
        ring.push(2, self.image, False)
        self.assertEqual(ring.take(2)[0], 1)
        self.assertIsNone(ring.take(2))

    def test_finite_window_and_no_reread(self):
        for length, method in probe.RINGS.values():
            ring = probe.Ring(length, method)
            emitted = []
            for i in range(139):
                result = ring.push(i, self.image, 67 <= i <= 135)
                if result:
                    index, pixels = result
                    self.assertTrue(i - length < index < i)
                    self.assertFalse(probe.fixed(index))
                    self.assertIs(pixels, self.image)
                    emitted.append(index)
            self.assertTrue(emitted)
            self.assertEqual(len(emitted), len(set(emitted)))

    def test_ranking(self):
        rows = [(1, 1, 1), (2, 2, 4), (3, 3, 3), (4, 4, 5)]
        self.assertEqual(probe.best(rows, "motion")[0], 1)
        self.assertEqual(probe.best(rows, "sharp")[0], 4)
        self.assertEqual(probe.best(rows, "both")[0], 2)

    def test_silent_and_no_trigger_no_extra(self):
        # No audio input. Neither silence nor EOF may flush an unfinished review.
        sampler = probe.AdaptiveSampler()
        ring = probe.Ring(30, "both")
        selected = []
        for i in range(69):
            d = sampler.step(probe.ms(i), self.image)
            self.assertIsNone(ring.push(i, self.image, d.in_burst))
            if d.emit:
                selected.append(i)
        sampler.finish()
        self.assertEqual(selected, list(range(0, 69, 6)))

    def test_prefix_invariance(self):
        def run(end):
            ring = probe.Ring(60, "sharp")
            reviewed = []
            for i in range(end):
                pixels = self.image.copy()
                pixels[95:, ::2] = 32 + i
                item = ring.push(i, pixels, 2 <= i < 21)
                if item:
                    reviewed.append((i, item[0]))
            return reviewed

        self.assertTrue(run(15))
        self.assertEqual(run(15), [x for x in run(28) if x[0] < 15])

    def test_no_retroactive_confirmation_and_queue(self):
        self.assertEqual(probe.complete(200, 900, 5, 75, 20), 1000)
        self.assertEqual(probe.complete(1200, 900, 5, 75, 20), 1300)
        with self.assertRaises(ValueError):
            probe.complete(200, 900, -1)
        q = [[10, 10], [40, 10], [40, 42], [10, 42]]
        truth = [
            [
                {
                    "id": 8,
                    "seat": 0,
                    "zone": "hand",
                    "code": "B1",
                    "quad_px": q,
                    "surface": "face",
                    "visible": 80,
                }
            ]
            for _ in range(30)
        ]
        old = {
            "src": 13,
            "trigger": 27,
            "raw": [{"quad": q, "code": "B1"}],
            "ready": None,
            "direct": ["B1"],
            "public": None,
            "decode": 5,
            "fetch": 20,
            "service": 100,
            "done": probe.complete(0, probe.ms(27), 5, 20, 100),
        }
        result = probe.score((30, [old], {}), truth, 0, 0, 1, 8, 0)
        hit = result["hit"]["draw"]
        self.assertEqual(hit["margin_ms"], -25)
        self.assertEqual(hit["done_ms"], 1025)
        self.assertEqual(hit["trigger_ms"], 900)
        self.assertNotIn("ready", result["hit"])

    def test_budget_in_decimal_bytes(self):
        self.assertTrue(probe.budget(500_000_000)["accept"])
        self.assertFalse(probe.budget(500_000_001)["accept"])
        self.assertEqual(probe.budget(500_000_001)["verdict"], "RED_REJECT")
        payload = probe.yuv420(3840, 2160, 60)
        self.assertEqual(payload, 746_496_000)
        self.assertFalse(probe.budget(payload)["accept"])
        self.assertEqual(2 * probe.yuv420(512, 256, 60), 23_592_960)
        with self.assertRaises(ValueError):
            probe.budget(float("nan"))

    def test_pause_never_changes_original_or_camera_events(self):
        source = {
            "events": [{"time": 3.0}],
            "tracks": [[[0, 0], [3.0, 4.0]]],
            "holds": [[0, 1, 3, 3.0, 4.0]],
        }
        variant = probe.pause(source, 3.0)
        self.assertEqual(source["tracks"][0][1][0], 3.0)
        self.assertEqual(source["holds"][0][3], 3.0)
        self.assertEqual(variant["tracks"][0][1][0], 3.3)
        self.assertEqual(variant["holds"][0][3], 3.3)
        self.assertEqual(variant["events"], source["events"])

    def test_missing_pts_rejected(self):
        cap = SimpleNamespace(
            get=lambda k: {
                probe.cv2.CAP_PROP_FPS: 30,
                probe.cv2.CAP_PROP_FRAME_COUNT: 2,
                probe.cv2.CAP_PROP_POS_MSEC: 0,
            }[k],
            read=lambda: (True, self.image),
            release=lambda: None,
        )
        model = SimpleNamespace(reset=lambda: None, read=lambda i, im, old: {"src": i})
        with (
            patch.object(probe.cv2, "VideoCapture", return_value=cap),
            self.assertRaisesRegex(ValueError, "PTS"),
        ):
            probe.infer("unlabelled.mp4", "30", model)

    def test_hd_never_uses_outside_box_or_hidden_face(self):
        boxes = [
            [[790, 460], [820, 460], [820, 490], [790, 490]],
            [[300, 460], [330, 460], [330, 490], [300, 490]],
            [[760, 460], [790, 460], [790, 490], [760, 490]],
        ]
        raw = [
            {"quad": q, "surface": "face", "state": "clear", "border": False, "code": "W1"} for q in boxes
        ]
        raw.append({**raw[0], "surface": "back", "code": None})

        def predict(crops):
            self.assertEqual(len(crops), 1)
            self.assertTrue(np.all(crops[0] == 31))
            return np.eye(28)[[1]]

        model = SimpleNamespace(
            reader=SimpleNamespace(classify=predict, accept=0.88),
            areas=SimpleNamespace(describe=lambda tiles, size: []),
        )
        image = np.zeros((1152, 2048, 3), np.uint8)
        image[896:, 1536:] = 31
        enhanced, _, n = probe.hd_read(model, raw, image)
        self.assertEqual(n, 1)
        self.assertEqual([t["code"] for t in enhanced], ["W2", "W1", "W1", None])
        self.assertEqual(raw[0]["code"], "W1")

    def test_uniform_service_limit_charges_trigger_queue(self):
        run = {
            "sampled": [0, 6, 3],
            "reviews": [{"frame": 3, "trigger": 6}],
            "hit": {"draw": {"frame": 3}},
        }
        native = {"summary": {"example": {}}, "clips": [{"play_s": 0.3, "modes": {"example": run}}]}
        # Two reads become available at 200 ms, with 100 ms left.
        self.assertEqual(probe.timing_limits(native)["example"]["min"], 50.0)


if __name__ == "__main__":
    unittest.main()

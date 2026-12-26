"""Control inputs for V07. Verify geometry, version separation and causal decisions."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "vision/tiles"
sys.path.insert(0, str(HERE))
import blind
from dual_reader import DualReader
from flow import Flow
from predict import Reader
from region_data import project


def tile(x, slot=9, small=False, code="W5"):
    prob = [0.0] * 14
    prob[slot] = 1.0
    t = {
        "quad": [[x - 10, 55], [x + 10, 55], [x + 10, 68], [x - 10, 68]],
        "score": 0.99,
        "surface": "face" if code else "back",
        "code": None if small else code,
        "state": "small" if small else "clear",
        "prob": prob,
        "confidence": None if small else 0.99,
    }
    if small:
        t["hint"] = [code, 0.997]
    return t


def frame(i, *tiles, cut=False):
    return {
        "size": [640, 360],
        "frame": i,
        "t_ms": i * 200,
        "tiles": list(tiles),
        "motion": None if not i or cut else np.eye(3).tolist(),
    }


class Regression(unittest.TestCase):
    def test_cap_depth_same_for_both_sets(self):
        # Compare projections of unrotated backs with an off-axis observer.
        states = np.array([[[7, 0, 0, 0, 0]]] * 2, dtype=float)
        views = np.array([[0, 50, 0, 0, 180, 0]] * 2, dtype=float)
        q, back = project(states, views, np.array([1.0, 38 / 42]))
        self.assertTrue(back.all())
        np.testing.assert_allclose(q[0, 0].mean(0), q[1, 0].mean(0), atol=0.00001)
        self.assertGreater(np.ptp(q[0, 0, :, 0]), np.ptp(q[1, 0, :, 0]))
        expected = 576 - 7 * 1152 * 0.6 / (50 - 1.11)
        self.assertAlmostEqual(q[1, 0, :, 0].mean(), expected, places=4)

    def test_back_vetoes_conflicting_glyph_but_not_neighbour(self):
        net = DualReader()
        q = np.array(tile(44)["quad"], np.float32)
        back = (q, 260.0, 0.91, 0.99, 0.98)
        face = (q, 260.0, 0.97, 0.01, 0.99)
        adjacent = (q + [21, 0], 260.0, 0.98, 0.01, 0.99)
        adjacent = (adjacent[0].astype(np.float32), *adjacent[1:])
        with (
            patch.object(Reader, "_fused", return_value=[face, adjacent]),
            patch.object(net, "_backs", return_value=[back]),
        ):
            found = list(net._fused(None))
        self.assertEqual(len(found), 2)
        self.assertIs(found[0], back)
        self.assertIs(found[1], adjacent)
        net.worker.shutdown()

    def test_small_meld_needs_repeated_code_and_continuous_segment(self):
        stream = Flow()
        for i in range(4):
            item = stream.step(frame(i, tile(60, small=True)))["tiles"][0]
            self.assertNotIn("hint", item)
            if i < 2:
                self.assertIsNone(item["code"])
        self.assertEqual(item["code"], "W5")
        self.assertTrue(item["multi_frame"])
        other = stream.step(frame(4, tile(60, small=True, code="T8")))["tiles"][0]
        self.assertIsNone(other["code"])
        reset = stream.step(frame(5, tile(60, small=True, code="T8"), cut=True))
        self.assertTrue(reset["reset"])
        self.assertIsNone(reset["tiles"][0]["code"])

    def test_no_small_name_without_agreement_or_on_another_hand(self):
        track = Flow()
        for i in range(12):
            t = tile(75, small=True)
            t["hint"][1] = 0.75
            r = track.step(
                frame(i, tile(20, slot=2, small=True), t, tile(135, slot=4, small=True))
            )
            self.assertFalse(any(p["code"] or "hint" in p for p in r["tiles"]))
            self.assertFalse(r["changes"])

    def test_reveal_cancels_small_meld_votes(self):
        stream = Flow()
        for i in range(5):
            r = stream.step(frame(i, tile(320, small=True)))
        self.assertTrue(r["tiles"][0]["multi_frame"])
        for i in range(5, 9):
            r = stream.step(
                frame(
                    i,
                    tile(320, small=True),
                    *[tile(x, slot=1) for x in (40, 65, 90, 115)],
                )
            )
            self.assertFalse(any(t["code"] or "hint" in t for t in r["tiles"]))

    def test_simultaneous_landings_are_unordered(self):
        track = Flow()
        for i in range(7):
            track.step(frame(i, tile(40, slot=1, code=None)))
        for i in range(7, 11):
            r = track.step(
                frame(
                    i,
                    tile(40, slot=1, code=None),
                    tile(300, slot=7),
                    tile(350, slot=7, code="T8"),
                )
            )
            self.assertFalse(any(e["kind"] == "discard" for e in r["changes"]))
        self.assertEqual(sum(t.get("event_uncertain", False) for t in r["tiles"]), 2)
        self.assertEqual(sum(g["visible"] for g in r["groups"]), 3)
        self.assertNotIn("river", {g["zone"] for g in r["groups"]})

    def test_two_matching_visible_copies_remain_distinct(self):
        track = Flow()
        for i in range(10):
            result = track.step(
                frame(i, tile(40, slot=4), tile(66, slot=4), tile(130, slot=5))
            )
            self.assertEqual(len({o["id"] for o in result["tiles"]}), 3)
            self.assertEqual(sum(g["visible"] for g in result["groups"]), 3)
            self.assertFalse(result["changes"])

    def test_profile_receipt_and_closed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "secret.mp4"
            video.write_bytes(b"test")
            (root / "events.json").write_text("hidden")

            def invoke(cmd, cwd, check):
                self.assertTrue(check)
                self.assertEqual(cmd[3], "v07.py")
                self.assertEqual(
                    {str(p.relative_to(cwd)) for p in cwd.rglob("*") if p.is_file()},
                    set(blind.PROFILES["v07"][1]) | {"clip.mp4"},
                )
                (cwd / "tracks.jsonl").write_text("{}")

            with patch.object(blind.subprocess, "run", invoke):
                blind.predict(video, root / "pred", "v07")
            receipt = blind.verify(video, root / "pred")
            self.assertEqual(receipt["profile"], "v07")
            receipt["profile"] = "v06"
            (root / "pred/receipt.json").write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                blind.verify(video, root / "pred")


if __name__ == "__main__":
    unittest.main()

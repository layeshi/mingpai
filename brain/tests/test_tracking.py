"""Independent causal checks for seat assignment, identity and gap handling."""

import io
import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1] / "vision/tiles"
sys.path.insert(0, str(HERE))
from observe import camera
from regions import geometry, region
from track import run
from tracking import Tracker


def tile(x, slot, code="B5", y=152):
    p = [0.0] * 14
    p[slot] = 1.0
    return {
        "quad": [[x - 9, y - 13], [x + 9, y - 13], [x + 9, y + 13], [x - 9, y + 13]],
        "score": 0.98,
        "prob": p,
        "xy": [0, 0],
        "state": "clear",
        "surface": "face" if code else "back",
        "code": code,
        "confidence": 0.99 if code else None,
    }


def sample(i, tiles, shift=0, cut=False):
    return {
        "size": [640, 360],
        "frame": i,
        "t_ms": i * 100,
        "tiles": tiles,
        "motion": None
        if cut or i == 0
        else [[1.0, 0.0, shift], [0.0, 1.0, 0], [0.0, 0.0, 1.0]],
    }


class Tests(unittest.TestCase):
    def test_relative_seats_and_wall(self):
        for k in range(14):
            z = region(np.eye(14)[k])
            self.assertEqual(z["seat"], k % 4 if k < 12 else None)
            self.assertEqual(
                z["zone"],
                ("hand", "river", "meld", "wall", "moving")[k // 4 if k < 13 else 4],
            )
        self.assertEqual(region(np.ones(14) / 14)["zone"], "unknown")
        self.assertIsNone(region(np.array([0] * 4 + [0.25] * 4 + [0] * 6))["seat"])

    def test_winding(self):
        q = np.float32([[tile(156, 0)["quad"]]])
        f = geometry(q, np.zeros((1, 1)), 640, 360)
        for j in range(4):
            b = geometry(np.roll(q[:, :, ::-1], j, axis=2), np.zeros((1, 1)), 640, 360)
            np.testing.assert_allclose(b, f, atol=0.001)

    def test_same_face_and_camera_pan(self):
        stream = Tracker()
        for i in range(12):
            stuff = [tile(50 + 25 * i, 5), tile(91 + 25 * i, 5), tile(140 + 25 * i, 7)]
            if i % 2:
                stuff.reverse()
            r = stream.step(sample(i, stuff, 25))
            self.assertEqual(sorted(o["id"] for o in r["tiles"]), [1, 2, 3])
            self.assertEqual(
                [o["id"] for o in sorted(r["tiles"], key=lambda t: t["quad"][0][0])],
                [1, 2, 3],
            )
            self.assertEqual(sum(g["visible"] for g in r["groups"]), 3)
            self.assertFalse(r["changes"])
        repeat = stream.step(sample(11, stuff))
        self.assertTrue(repeat["duplicate"])
        self.assertFalse(repeat["changes"])

    def test_reappear_then_cut(self):
        stream = Tracker()
        for i in range(5):
            r = stream.step(sample(i, [tile(100, 7)]))
        for i in range(5, 10):
            hidden = stream.step(sample(i, [], 10))
            self.assertEqual(hidden["groups"], [])
        a = stream.step(sample(10, [tile(160, 7)], 10))
        self.assertEqual(a["tiles"][0]["id"], r["tiles"][0]["id"])
        self.assertEqual(a["tiles"][0]["status"], "recovered")
        b = stream.step(sample(11, [tile(160, 7)], cut=True))
        self.assertTrue(b["reset"])
        self.assertNotEqual(b["tiles"][0]["id"], a["tiles"][0]["id"])
        self.assertTrue(stream.step(sample(22, [tile(160, 7)]))["reset"])
        self.assertTrue(stream.step(sample(10, [tile(160, 7)]))["reset"])

    def test_transfer_once(self):
        stream = Tracker()
        events = []
        for i in range(27):
            if i < 5:
                things = [tile(100, 0)]
            elif i < 9 or 16 <= i < 20:
                things = []
            elif i < 16:
                things = [tile(260, 4)]
            else:
                things = [tile(380, 9)]
            result = stream.step(sample(i, things))
            if things:
                self.assertEqual([x["id"] for x in result["tiles"]], [1])
            events += result["changes"]
        self.assertEqual(len([x for x in events if x["kind"] == "discard"]), 1)
        self.assertEqual(
            [x["zone"] for x in events if x["kind"] == "transfer"], ["river", "meld"]
        )
        self.assertEqual(result["groups"][0]["zone"], "meld")
        self.assertEqual(len(result["groups"]), 1)

    def test_no_second_discard_from_static_region_flicker(self):
        stream = Tracker()
        changes = []
        conflicts = 0
        for i in range(40):
            slot = 6 if i < 12 or i >= 24 else 0
            result = stream.step(sample(i, [tile(174, slot, "W9")]))
            self.assertEqual(result["tiles"][0]["id"], 1)
            changes.extend(result["changes"])
            conflicts += int(result["tiles"][0].get("region_conflict", False))
        self.assertGreater(conflicts, 0)
        self.assertEqual(changes, [])

    def test_overlapping_unclear_backs_are_not_counted_twice(self):
        tracker = Tracker()
        for i in range(3):
            tracker.step(sample(i, [tile(100, 2, None)]))
        backs = [tile(100, 2, None), tile(103, 2, None)]
        for b in backs:
            b["state"] = "occluded"
        r = tracker.step(sample(3, backs))
        self.assertEqual(r["overlap_suppressed"], 1)
        self.assertEqual(r["groups"][0]["visible"], 1)
        self.assertEqual(r["tiles"][0]["id"], 1)
        r = tracker.step(sample(4, [tile(100, 2, None), tile(122, 2, None)]))
        self.assertEqual(sum(g["visible"] for g in r["groups"]), 2)
        self.assertEqual(r["overlap_suppressed"], 0)
        r = tracker.step(sample(5, [tile(100, 2, None), tile(122, 2, None)]))
        self.assertEqual(r["groups"][0]["visible"], 2)

    def test_ambiguous_equal_tiles(self):
        tracker = Tracker()
        for i in range(4):
            tracker.step(sample(i, [tile(60, 0), tile(98, 0)]))
        tracker.step(sample(4, []))
        r = tracker.step(sample(5, [tile(340, 4)]))
        self.assertEqual(r["tiles"][0]["id"], 3)
        self.assertFalse(r["changes"])

    def test_no_hidden_names(self):
        stream = Tracker()
        r = stream.step(sample(0, [tile(120, 1), tile(180, 12, None)]))
        self.assertTrue(all(not t["code"] for t in r["tiles"]))
        self.assertFalse(any(g["known"] for g in r["groups"]))

    def test_real_flow_and_no_features(self):
        blank = np.zeros((360, 640, 3), np.uint8)
        self.assertIsNone(camera(blank, blank))
        image = cv2.resize(cv2.imread(str(HERE / "web/example.jpg")), (640, 360))
        moved = cv2.warpAffine(image, np.float32([[1, 0, 21], [0, 1, -5]]), (640, 360))
        H = camera(image, moved)
        self.assertIsNotNone(H)
        np.testing.assert_allclose(
            cv2.perspectiveTransform(np.float32([[[320, 180]]]), H),
            [[[341, 175]]],
            atol=1.5,
        )
        fp = io.StringIO()
        run([sample(0, [tile(230, 2, None)])], fp)
        self.assertEqual(json.loads(fp.getvalue())["tiles"][0]["seat"], 2)


if __name__ == "__main__":
    unittest.main()

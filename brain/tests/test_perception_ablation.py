"""Causal perception regressions. Geometry, masking and paired publication."""

import copy
import gzip
import itertools
import json
import unittest

import cv2
import numpy as np

from brain.vision.tiles import strip_reader as strip

arm = strip.action
OUT = strip.OUT


def slots(codes, positions=None):
    out = []
    for j, (c, i) in enumerate(zip(codes, positions or range(len(codes)), strict=True)):
        # Tilt and shear the row. Area is about 174 px².
        q = np.float32([[0, 0], [9, 5], [5, 22], [-4, 17]]) + [30 + 9 * i, 40 + 5 * i]
        out.append({"id": j + 1, "quad": q.tolist(), "code": c, "confidence": 0.98})
    return out


def example(f, packs=(), duplicate=False):
    return {
        "frame": f,
        "t_ms": f * 200,
        "segment": 1,
        "tiles": [],
        "reset": False,
        "changes": [],
        "duplicate": duplicate,
        "memory": {"packs": list(packs), "items": [], "updates": [], "conflict": False},
    }


class StripTest(unittest.TestCase):
    @unittest.skipUnless(
        (OUT / "strip.json").exists(), "requires local calibration wall"
    )
    def test_mask_middle_in_real_calibration_strip(self):
        from brain.virtual.action_labels import frames

        split, pool = arm.split_jobs()
        job, src = pool[split["calibration"][0]]
        f = 222
        with gzip.open(src) as stream:
            row = json.loads(next(itertools.islice(stream, f, None)))
        truth = next(itertools.islice(frames(job), f, None))
        tiles = [t for t in truth["tiles"] if t["zone"] == "meld"]
        cap = cv2.VideoCapture(str(job / "video.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, image = cap.read()
        cap.release()
        self.assertTrue(ok)

        def read(im):
            reader = strip.StripReader(strip.selected())
            try:
                return dict(reader.step(row, im))[3]
            finally:
                reader.close()

        self.assertEqual(read(image)["groups"], [[0, 1, 2]])
        middle = sorted(tiles, key=lambda t: np.mean(t["quad_px"], 0)[1])[1]
        cv2.fillConvexPoly(
            image, np.rint(middle["quad_px"]).astype(np.int32), (90, 80, 30)
        )
        self.assertFalse(read(image)["groups"])

    def test_read_cannot_create_source_or_set(self):
        raw = {"cells": [], "groups": [], "packs": []}
        triple = strip.signature(3, ["W1"] * 3)
        self.assertEqual(strip.corroborate(raw, {"strip": [triple]}), raw)
        raw["packs"].append({"seat": 3, "codes": ["W1"] * 3})
        self.assertEqual(
            strip.corroborate(raw, {"strip": [strip.signature(3, ["W1"] * 2)]}), raw
        )
        t = strip.corroborate(raw, {"strip": [triple]})
        self.assertEqual(len(t["cells"]), 3)
        self.assertTrue(all(not x["ids"] for x in t["cells"]))
        self.assertEqual(t["packs"], raw["packs"])
        self.assertEqual(raw["cells"], [])

    def test_triple_and_kong(self):
        for n in (3, 4):
            seq = strip.sequence(slots(["W9"] * n))
            self.assertEqual(seq["count"], n)
            self.assertEqual(seq["groups"], [list(range(n))])

    def test_adjacent(self):
        for n in (3, 4):
            seq = strip.sequence(slots(["B2"] * n + ["W4", "W3", "W5"]))
            self.assertEqual(seq["count"], "adjacent")
            self.assertEqual(seq["groups"], [list(range(n)), list(range(n, n + 3))])

    def test_no_hallucination(self):
        for ts in (
            slots(["B9"] * 2, [0, 2]),
            slots(["B9", "unknown", "B9"]),
            slots(["B9"] * 3, [0, 2, 3]),
            slots(["T1"] * 3, [1, 1, 2]),
        ):
            self.assertFalse(strip.sequence(ts)["groups"])
        self.assertEqual(strip.sequence(slots(["W9"] * 2, [0, 2]))["count"], "unknown")

    def test_draw_gap_slanted(self):
        seq = strip.sequence(slots(["B1"] * 4, [0, 1, 2, 4]), hand=True)
        self.assertEqual(seq["count"], 4)
        self.assertEqual(seq["separated"], [3])
        self.assertFalse(seq["groups"])

    def test_soft_reject(self):
        f = np.zeros(168)
        f[:28] = f[28:56] = 1 / 28
        ts = [dict(t, features=f, base=f[:28], count=1) for t in slots(["B1"] * 3)]
        result = strip.decode_strip(ts)
        self.assertTrue(
            all(
                t["code"] == "unknown" and len(t["top_k"]) == 5 for t in result["slots"]
            )
        )
        self.assertFalse(result["groups"])

    def test_unavailable_registration(self):
        im = np.zeros((100, 100, 3), np.uint8)
        q = np.float32(slots(["B2"])[0]["quad"])
        raw, fused, n = strip.static_patch(im, q, [(im, strip.table.Registration())])
        self.assertEqual(n, 1)
        np.testing.assert_array_equal(raw, fused)

    def test_no_duplicate_or_rewrite(self):
        s = [(3, strip.sequence(slots(["W3", "W4", "W5"])))]
        gate = strip.PackGate()
        self.assertIsNone(gate.step(example(0), s))
        self.assertIsNone(gate.step(example(1, duplicate=True), s))
        original = example(2)
        before = copy.deepcopy(original)
        m = gate.step(original, s)
        self.assertEqual(original, before)
        self.assertEqual(len(m["packs"]), 1)
        self.assertEqual(len(set(m["packs"][0]["ids"])), 3)
        native = dict(m["packs"][0], pack=2)
        row = example(3, [native])
        row["memory"]["updates"] = [dict(native, kind="pack_confirmed")]
        self.assertEqual(gate.step(row, s)["updates"], [])
        self.assertEqual(len(gate.issued), 1)

    def test_wall_collision(self):
        s = {
            "train_walls": list(range(3)),
            "calibration": list(range(3, 6)),
            "training_and_calibration": list(range(6)),
            "validation": list(range(6, 9)),
            "group_a_walls": list(range(9, 29)),
        }
        arm.check_split(s)
        for key in ("validation", "calibration", "group_a_walls"):
            invalid = copy.deepcopy(s)
            invalid[key][0] = 0
            with self.assertRaises(AssertionError):
                arm.check_split(invalid)


def trajectory(case):
    w = []
    for i in range(arm.WIDTH):
        im = np.full((270, 480, 3), (120, 110, 40), np.uint8)
        x = {
            "idle": 100,
            "cross": 80 + 40 * i,
            "rearrange": 150 + 20 * i,
            "return": 200 + 25 * min(i, 8 - i),
            "exit": 200 + 50 * i,
        }[case]
        y = 220 if case == "rearrange" else 120
        cv2.line(im, (x, 270), (x, y), (130, 166, 215), 33)
        if case == "cross":
            cv2.line(im, (480 - x, 0), (480 - x, y + 15), (120, 164, 213), 31)
        w.append(arm.frame_feature(im, []))
    return w


class MotionTest(unittest.TestCase):
    def test_mask(self):
        im = np.zeros((200, 300, 3), np.uint8)
        cv2.line(im, (45, 200), (45, 85), (105, 160, 200), 35)
        t = {"quad": [[80, 60], [170, 60], [170, 160], [80, 160]]}
        a = arm.silhouette(im, [t])
        self.assertGreater(a.sum(), 0)
        for code in ("W7", "B8", "T9"):
            im[60:160, 80:170] = (123, 165, 217)
            cv2.putText(
                im, code, (88, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 4
            )
            np.testing.assert_array_equal(a, arm.silhouette(im, [dict(t, code=code)]))

    def test_no_arm_only_discard(self):
        gate = arm.LandingGate()
        for f in range(10):
            row = example(f)
            row["memory"]["updates"] = [{"kind": "pack_confirmed", "seat": 0}]
            self.assertIsNone(gate.step(row, arm.decision([0, 0, 1], 2, f)))

    def test_contact_never_future(self):
        for lag in (-2, 4, 100):
            r = arm.decision([0, 0, 1], lag, 5)
            self.assertTrue(0 <= r["contact_frame"] <= 5)
            self.assertEqual(r["target_zone"], "river")
        self.assertEqual(arm.decision([0.5, 0.5], 0, 1)["action_type"], "unknown")

    @unittest.skipUnless((OUT / "action.json").exists(), "requires local training run")
    def test_no_action_crossing_return_rearrange_exit(self):
        model = arm.ActionSpotter()
        self.assertEqual(model.predict(trajectory("idle"), 8)["action_type"], "none")
        for case in ("cross", "return", "rearrange", "exit"):
            with self.subTest(case=case):
                self.assertIn(
                    model.predict(trajectory(case), 8)["action_type"],
                    ("unknown", "rearrange", "none"),
                )

    @unittest.skipUnless(
        (OUT / "counterfactuals.json").exists(), "requires local holdout"
    )
    def test_same_faces_different_motion(self):
        report = json.loads((OUT / "counterfactuals.json").read_bytes())
        swap = report["swap"]
        self.assertGreater(swap["windows"], 0)
        for k in ("same_input", "same_output", "blank_same"):
            self.assertEqual(swap[k], swap["windows"])
        self.assertEqual(report["paired"], len(report["pairs"]))
        self.assertEqual(report["followed"], sum(p["correct"] for p in report["pairs"]))
        # Re-execute all paired windows, including abstentions, with identical
        # blanked face channels. Do not select only correct pairs.
        spotter = arm.ActionSpotter()
        for p in report["pairs"]:
            with np.load(OUT / "cache" / (p["wall"] + ".npz")) as cache:
                feats = cache["features"]
            got = []
            for f in p["ends"]:
                out = spotter.predict(feats[f - arm.WIDTH + 1 : f + 1], f)
                got.append([out["actor_seat"], out["action_type"]])
            self.assertEqual(got, p["result"])
        self.assertGreater(report["followed"], 0)

    @unittest.skipUnless(
        (OUT / "trained_walls.json").exists(), "requires local training run"
    )
    def test_contact_export(self):
        from brain.virtual.action_labels import contacts

        split, pool = arm.split_jobs()
        self.assertEqual(split, json.loads((OUT / "trained_walls.json").read_bytes()))
        key = split["calibration"][0]
        labels = contacts(pool[key][0])
        cached = json.loads((OUT / "cache" / (key + ".json")).read_bytes())
        meta = json.loads((pool[key][0] / "events.json").read_bytes())
        self.assertEqual(cached.pop("viewer"), meta["config"]["seat"])
        self.assertEqual(labels, cached)
        for h in labels["contacts"]:
            self.assertEqual(len(h["wrist_cm"]), h["release_frame"] - h["grab_frame"])


if __name__ == "__main__":
    unittest.main()

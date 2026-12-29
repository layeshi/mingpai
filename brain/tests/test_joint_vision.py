"""Regression tests for the integration boundary around the three opt-in readers."""

import copy
import json
import sys
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "brain/vision/tiles"))
sys.path.insert(0, str(ROOT / "brain/virtual"))

from features import SIDE
from joint_observer import JointObserver, ReviewObserver, changes
from v19 import VisionReader, sample
from v19_studio import variant
from v20 import V20, smooth
from v20_fusion import GroupReview
from v20_metrics import audit
from v182 import RiverEvidence


def tile(i, x, zone="meld", seat=2):
    return {
        "id": i,
        "code": "W3",
        "zone": zone,
        "seat": seat,
        "surface": "face",
        "confidence": 0.98,
        "state": "clear",
        "zone_score": 0.99,
        "seat_score": 0.99,
        "score": 0.99,
        "quad": [[x - 10, 30], [x + 10, 30], [x + 10, 55], [x - 10, 55]],
    }


def row(n, tiles, **extra):
    return {
        "frame": n,
        "t_ms": 200 * n,
        "segment": 1,
        "size": [1024, 576],
        "tiles": tiles,
        "changes": [],
        "memory": {"items": [], "packs": []},
        "groups": [],
        **extra,
    }


def pack_frame(n, pair, valid=True, flip=False):
    positions = {1: 40, 2: 62, 3: 84 if not flip else 40}
    r = row(n, [tile(i, positions[i]) for i in pair])
    snap = {
        "frame": n,
        "t_ms": n * 200,
        "segment": 1,
        "offline": False,
        "plane": {"valid": valid, "inlier_count": 4},
        "items": [
            {
                "id": i,
                "seat": 2,
                "zone": "meld",
                "code": "W3",
                "entity_id": 100 + i,
                "table_xy": [x, 32],
                "support": 1.0,
                "code_prob": 0.99,
            }
            for i, x in positions.items()
        ],
    }
    return r, snap


class Camera(unittest.TestCase):
    def test_sparse_and_dense(self):
        for real, fps, wanted in [
            (30, 30, 30),
            (30, 15, 15),
            (30, 5, 5),
            (5, 30, 5),
            (5, 15, 5),
        ]:
            data = [(f, 1000 * f / real, f) for f in range(real)]
            with patch("v19.frames", return_value=data):
                chosen = list(sample(Path("demo.mp4"), fps))
            self.assertEqual(len(chosen), wanted)
            self.assertEqual([i for i, t, frame in chosen], list(range(wanted)))
            self.assertEqual(
                [frame for i, t, frame in chosen], list(range(0, real, real // wanted))
            )
        with self.assertRaises(ValueError):
            list(sample(None, 0))

    def test_release_and_wall(self):
        source = {
            "config": {"seat": 1},
            "holds": [[1, 0, 5, 2.0, 3.0], [1, 0, 7, 3.28, 4.01]],
            "duration": 6.0,
            "events": [
                {"seat": 1, "action": "DRAW", "time": 2.0, "end": 3.0, "tiles": [5]}
            ],
            "record": {"wall": [7, 8]},
            "glances": [],
        }
        original = copy.deepcopy(source)
        for mode in ["reference", "reading", "turn", "occlusion", "wide"]:
            plan = variant(source, mode)
            self.assertEqual(plan["events"], source["events"])
            self.assertEqual(plan["record"], source["record"])
            if mode == "reference":
                self.assertEqual(plan, source)
            else:
                self.assertTrue(plan["glances"])
            self.assertAlmostEqual(
                plan["holds"][0][4], 3.16 if mode == "occlusion" else 3.0
            )
        self.assertEqual(source, original)
        with self.assertRaises(ValueError):
            variant(source, "unknown")

    def test_disjoint_walls_and_vote(self):
        dest = ROOT / "brain/evidence/vision-joint"
        walls = [
            set(json.loads((dest / (name + ".json")).read_text())["walls"])
            for name in ("v19-training", "v19-development", "v19-stills")
        ]
        walls.append(
            {r["wall"] for r in json.loads((dest / "selection.json").read_text())}
        )
        self.assertEqual(list(map(len, walls)), [20, 5, 12, 20])
        self.assertEqual(len(set.union(*walls)), 57)
        for adapted in (False, True):
            reader = VisionReader(adapted=adapted)
            try:
                p = reader.classify(
                    [np.full((SIDE, SIDE, 3), n, np.uint8) for n in [0, 127, 255]]
                )
                self.assertTrue(np.isfinite(p).all())
                np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
            finally:
                reader.worker.shutdown()

    def test_paired_camera_artifacts(self):
        dest = ROOT / "brain/evidence/vision-joint"

        def load(name):
            return json.loads((dest / (name + ".json")).read_text())

        table = load("v19-pairs")
        self.assertEqual(table["walls"], 1)
        self.assertTrue(table["actions_identical"])
        self.assertEqual(len(table["clips"]), 15)
        self.assertTrue(
            all(
                table["wall"] not in load(name)["walls"]
                for name in ("v19-training", "v19-development", "v19-stills")
            )
        )
        self.assertNotIn(table["wall"], {r["wall"] for r in load("selection")})
        for t in table["clips"]:
            if t["profile"] in ("ink_only", "hold_only", "glare_only", "ivory_only"):
                self.assertEqual(t["changed_projection_frames"], 0)
        results = load("v19-mid")["v19"]
        a = results["reference"]["rates"]
        self.assertEqual(a["5"]["counts"].get("draw_clear", 0), 0)
        self.assertEqual(a["15"]["counts"]["draw_correct"], 2)
        self.assertGreater(
            a["15"]["counts"]["public_correct"],
            results["wide_only"]["rates"]["15"]["counts"]["public_correct"],
        )

    def test_network_records(self):
        dest = ROOT / "brain/evidence/vision-joint"

        def load(name):
            return json.loads((dest / (name + ".json")).read_text())

        meta = load("v19-mobile-training")
        validation = load("v19-mobile-validation")
        self.assertEqual(meta["weights"], validation["weights"])
        self.assertEqual(validation["walls"], load("v19-development")["walls"])
        self.assertEqual(meta["walls"], load("v19-training")["walls"])
        self.assertTrue(load("v19-audit")["all_area_cuts_equal"])
        self.assertTrue(load("v19-audit")["all_finite"])


class Evidence(unittest.TestCase):
    def test_lost_fourth_and_no_automatic_mutation(self):
        reviewer = GroupReview()
        for n in range(2):
            r = row(
                n,
                [
                    tile(i, 22 * i + 40, "unknown" if i < 2 else "meld")
                    for i in range(4)
                ],
            )
            pristine = copy.deepcopy(r)
            display = reviewer.step(r)
            self.assertEqual(len(display["warnings"]), n)
            self.assertEqual(display["items"], [])
            self.assertEqual(r, pristine)
        self.assertFalse(reviewer.step(row(2, [], segment=2))["warnings"])

    def test_distinct_sides_stable_and_causal(self):
        for valid, flip, want in [(True, False, 1), (False, False, 0), (True, True, 0)]:
            reviewer = GroupReview()
            reviewer.step(
                row(
                    0,
                    [],
                    changes=[{"kind": "discard", "code": "W3", "id": 9, "seat": 0}],
                )
            )
            for n, pair in enumerate(((1, 2), (1, 2), (2, 3), (2, 3)), 1):
                r, snap = pack_frame(n, pair, valid, flip)
                display = reviewer.step(r, snap)
                self.assertEqual(len(display["proposals"]), want if n == 4 else 0)
                self.assertFalse(r["memory"]["items"])
                if display["items"]:
                    self.assertTrue(all(t["pending"] for t in display["items"]))
                    self.assertEqual(len(display["items"]), 3)
            with self.assertRaises(ValueError):
                reviewer.step(r, dict(snap, offline=True))
            with self.assertRaises(ValueError):
                reviewer.step(r, dict(snap, frame=n + 1))

    def test_strict_audits_and_replay_reset(self):
        for cls in (JointObserver, ReviewObserver):
            self.assertIsInstance(cls().review, RiverEvidence)
        with self.assertRaises(ValueError):
            V20(beam_width=9)
        tracker = V20(beam_width=4)
        rows = [row(i, [tile(1, 140), tile(2, 163), tile(3, 186)]) for i in range(4)]
        rows.append(row(4, [tile(1, 100), tile(1, 360), tile(2, 165)]))
        online = [tracker.step(r) for r in rows]
        pristine = copy.deepcopy(online)
        self.assertTrue(audit(online)["ok"])
        offline = smooth(online)
        self.assertTrue(audit(offline, True)["ok"])
        with self.assertRaises(ValueError):
            audit(offline)
        with self.assertRaises(ValueError):
            audit(online, True)
        bad = copy.deepcopy(online)
        bad[0]["hypotheses"][0]["probability"] = 1.8
        self.assertFalse(audit(bad)["ok"])
        packed = [zlib.compress(json.dumps(s).encode()) for s in online]
        summary = changes(packed)
        self.assertEqual(summary["frames"], 5)
        self.assertTrue(summary["offline"])
        self.assertNotIn("view", summary)
        self.assertEqual(online, pristine)
        self.assertTrue(tracker.step(row(20, []))["reset"])
        self.assertTrue(tracker.step(row(21, [], t_ms=800))["reset"])
        self.assertFalse(tracker.step(row(22, [], t_ms=900))["items"])

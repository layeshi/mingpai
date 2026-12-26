"""Causal proof obligations for durable exposed sets and the small tile reader."""

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_audit import provenance
from blind import PROFILES
from distant import Distant
from features import CODES
from packs import PackInventory, pattern
from v12 import Observer
from version_report import timing_note

from brain.tests.test_v09 import face, sample


def group(*codes, seat=2, first=1):
    return [face(i + first, "meld", seat, c, 100 + 16 * i) for i, c in enumerate(codes)]


class PackTests(unittest.TestCase):
    def setUp(self):
        self.inventory = PackInventory()
        self.tracks = []
        self.ledger = []

    def step(self, f, *tiles, reset=False):
        r = sample(f, *tiles, reset=reset)
        m = self.inventory.step(r)
        self.tracks.append(json.dumps(r))
        self.ledger.append(dict(m, frame=f, segment=r["segment"], t_ms=r["t_ms"]))
        return m

    def test_evidence_and_segment(self):
        tiles = group("W2", "W1", "W3")
        self.assertFalse(self.step(0, *tiles)["packs"])
        (g,) = self.step(1, *tiles)["packs"]
        self.assertEqual(g["kind"], "chow")
        self.assertEqual(g["ids"], [2, 1, 3])
        aged = self.step(180)
        self.assertEqual(aged["packs"], [g])
        self.assertEqual([t["frame"] for t in aged["items"]], [1] * 3)
        self.assertEqual(provenance(self.tracks, self.ledger, True)["pack_over_30s"], 3)
        with self.assertRaises(ValueError):
            provenance(self.tracks, self.ledger)
        for mutate in ("ids", "ms", "update", "zone", "code"):
            rows = copy.deepcopy(self.ledger)
            if mutate == "ids":
                rows[-1]["packs"][0]["ids"][1] = 2
            elif mutate == "update":
                rows[1]["updates"].clear()
            else:
                rows[-1]["items"][0][mutate] = {"ms": 1, "zone": "river", "code": "B2"}[
                    mutate
                ]
            with self.assertRaises(ValueError):
                provenance(self.tracks, rows, True)
        self.assertFalse(self.step(181, reset=True)["packs"])

    def test_no_missing_member_or_bad_line(self):
        self.assertIsNone(pattern(("B3", "B3", "B4")))
        self.assertIsNone(pattern(("T3", "B4", "T5")))
        for f in range(3):
            self.assertFalse(self.step(f, *group("W1", None, "W3"))["packs"])
        for f in range(3, 7):
            tiles = group("W1", "W2", "W3")
            tiles[1]["quad"] = [[x, y + 18] for x, y in tiles[1]["quad"]]
            self.assertFalse(self.step(f, *tiles)["packs"])
        for f in range(7, 10):
            tiles = group("W1", "W2", "W3")
            tiles[1]["event_uncertain"] = True
            self.assertFalse(self.step(f, *tiles)["packs"])

    def test_a_real_fourth_face_is_required(self):
        for f in range(2):
            m = self.step(f, *group("T8", "T8", "T8"))
        (p,) = m["packs"]
        for f in (2, 3):
            self.assertEqual(
                self.step(f, *group("T8", "T8", "T8", None))["packs"][0]["kind"], "pung"
            )
        for f in (4, 5):
            tiles = group("T8", "T8", "T8", "T8")
            tiles[-1]["quad"] = [[x, y + 20] for x, y in tiles[-1]["quad"]]
            m = self.step(f, *tiles)
        (k,) = m["packs"]
        self.assertEqual((k["pack"], k["kind"]), (p["pack"], "kong"))
        self.assertEqual(m["updates"][0]["kind"], "pack_upgraded")
        self.assertEqual(len(self.step(6, *tiles[:3])["items"]), 4)
        provenance(self.tracks, self.ledger, True)

    def test_conflicting_set_can_be_reviewed_then_corrected(self):
        for f in range(2):
            self.step(f, *group("B1", "B2", "B3"))
        for f in range(2, 5):
            m = self.step(f, *group("B4", "B2", "B3"))
            self.assertTrue(m["packs"][0]["disputed"])
            self.assertEqual(m["packs"][0]["codes"], ["B1", "B2", "B3"])
        self.assertFalse(self.step(5, *group("B1", "B2", "B3"))["packs"][0]["disputed"])
        for f in range(6, 10):
            m = self.step(f, *group("B4", "B2", "B3"))
        self.assertEqual(m["packs"][0]["codes"], ["B2", "B3", "B4"])
        self.assertEqual(m["updates"][0]["kind"], "pack_corrected")
        provenance(self.tracks, self.ledger, True)

    def test_distinct_packs_same_seat_and_new_ids(self):
        for f in range(3):
            two = group("B5", "B5", "B5", first=11)
            for t in two:
                t["quad"] = [[x + 85, y] for x, y in t["quad"]]
            m = self.step(f, *two, *group("W3", "W4", "W5"))
        self.assertEqual(len(m["packs"]), 2)
        for f in (180, 181):
            m = self.step(f, *group("W3", "W4", "W5", first=22))
        self.assertEqual(len(m["items"]), 6)
        self.assertEqual(len(m["packs"]), 2)
        provenance(self.tracks, self.ledger, True)

    def test_open_hand_does_not_turn_into_own_chow(self):
        self.inventory.full_start = True
        for f in range(4):
            m = self.step(f, *group("B5", "B6", "B7", seat=0))
        self.assertFalse(m["packs"])
        self.assertFalse(m["items"])

    def test_distant_reader_does_not_override_on_single_vote(self):
        d = Distant()
        p = np.zeros(len(CODES) + 1)
        p[CODES.index("T8")] = 0.98
        with patch.object(d, "predict", side_effect=lambda _, q: [p for _ in q]):
            for f in range(2):
                row = sample(
                    f,
                    face(2, "meld", 2, "B8"),
                    face(3, "hand", 0, "B8"),
                    face(4, "meld", 0, "B8"),
                )
                d.step(row, None)
                self.assertEqual(
                    [t["code"] for t in row["tiles"]], ["T8" if f else "B8", "B8", "B8"]
                )
        self.assertEqual(row["tiles"][0]["read_frames"], [0, 1])
        self.assertEqual(row["tiles"][0]["previous_code"], "B8")

    def test_profile_and_reset(self):
        runtime = set(PROFILES["v12"][1])
        self.assertTrue(set(PROFILES["v11"][1]) < runtime)
        self.assertTrue("weights/distant.onnx" in runtime)
        self.assertFalse(
            {
                "pack_audit.py",
                "pack_rounds.py",
                "ledger.py",
                "assessment.py",
                "train_distant.py",
            }
            & runtime
        )
        observer = Observer()
        observer.gate.remember(
            [{"kind": "river_to_meld", "id": 2, "seat": 1, "ms": 0, "frame": 0}]
        )
        self.assertIsNotNone(observer.gate.claim)
        observer.reset()
        self.assertIsNone(observer.gate.claim)
        self.assertIn("V12 提前 1 次", timing_note([(700, 200)], ("v11", "v12")))


class LandingTests(unittest.TestCase):
    """Require causal, independent observations before accepting either shortcut."""

    def setUp(self):
        from brain.tests.test_v11 import back

        self.backs = [dict(back(1), id=i) for i in range(12, 15)]

    def after_claim(self, claim=1, seen=False, backs=3, vote=None):
        from claim_landings import ClaimLandings

        from brain.tests.test_v11 import evidence

        gate = ClaimLandings()
        gate.last = {"id": 3, "seat": 2, "code": "T9", "t_ms": 0, "reported_ms": 0}
        gate.remember(
            [{"kind": "river_to_meld", "id": 3, "seat": claim, "ms": 400, "frame": 2}]
        )
        if seen:
            gate.known[1, "T2"] = 800
        changes = []
        for f in (6, 7, 8):
            r = evidence(
                gate,
                f,
                dict(face(9), seen=f - 5),
                *self.backs[:backs],
                vote=vote if f == 6 else None,
            )
            changes.extend(r["changes"])
        return changes

    def test_after_claim(self):
        (e,) = self.after_claim()
        self.assertEqual(
            (e["basis"], e["claim_frame"], e["support_frame"], e["reported_ms"]),
            ("after_claim", 2, 6, 1400),
        )
        self.assertFalse(self.after_claim(claim=3))
        self.assertFalse(self.after_claim(seen=True))
        self.assertFalse(self.after_claim(backs=2))
        self.assertFalse(self.after_claim(vote=3))

    def interrupted(self, mask=True, earlier=True):
        from claim_landings import ClaimLandings

        from brain.tests.test_v11 import evidence

        gate = ClaimLandings()
        changes = []
        for f in range(8):
            tiles = []
            if f == 3 and mask:
                tiles = [dict(face(3, code=None), state="occluded", seen=1)]
            if f == 4:
                tiles = [dict(face(3, code="T8"), seen=2)]
            if f >= 5:
                tiles = [dict(face(9), seen=f - 4)]
            r = evidence(gate, f, *tiles, *self.backs)
            if not earlier and f == 4:
                gate.emitted.add(3)
            changes.extend(r["changes"])
        return changes

    def test_interrupted(self):
        (e,) = self.interrupted()
        self.assertEqual(
            (e["basis"], e["prior_id"], e["support_frame"], e["reported_ms"]),
            ("interrupted_landing", 3, 5, 1200),
        )
        self.assertFalse(self.interrupted(mask=False))
        self.assertFalse(self.interrupted(earlier=False))

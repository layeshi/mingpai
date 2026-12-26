"""Causal river evidence, identity ambiguity and independently verified replay."""

import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from blind import PROFILES
from continuity import Continuity, supported
from identity_audit import conflicts, link, rapid
from river import RiverGate, Trail
from river_links import Links
from v10 import Observer

from brain.tests.test_v09 import face, sample


def gate_frame(gate, f, *tiles, prob=(0.98, 0.01, 0, 0), changes=None):
    row = sample(f, face(100, "hand", 0, x=360), *tiles)
    if changes:
        row["changes"] = changes
    gate.process(row, row["motion"], {t["id"]: prob for t in tiles}, {})
    return row


def empty_history(gate):
    for i in range(3):
        gate_frame(gate, i)


class Landings(unittest.TestCase):
    def test_two_readings_seat_review_and_debounce(self):
        gate = RiverGate()
        empty_history(gate)
        self.assertFalse(gate_frame(gate, 3, face(1))["changes"])
        row = gate_frame(gate, 4, face(1))
        self.assertTrue(row["tiles"][-1]["seat_rechecked"])
        (e,) = row["changes"]
        self.assertEqual(
            (e["basis"], e["support_frame"], e["seat"], e["reported_ms"]),
            ("observed_vacancy", 3, 0, 800),
        )
        self.assertFalse(gate_frame(gate, 5, face(1, seat=0))["changes"])

    def test_occupied_wrong_face_cut_and_unpublished(self):
        for case in ("occupied", "different", "cut", "unpublished", "weak", "late"):
            with self.subTest(case=case):
                gate = RiverGate()
                empty_history(gate)
                if case == "occupied":
                    gate_frame(gate, 3, face(9, seat=0, code="B1"))
                gate_frame(
                    gate, 4, face(1, seat=0, code="T3" if case == "different" else "T2")
                )
                if case == "cut":
                    gate.trail.step(sample(4), None)
                if case == "unpublished":
                    gate.published.clear()
                row = gate_frame(
                    gate,
                    8 if case == "late" else 5,
                    face(1, seat=0),
                    prob=(0.4, 0.35, 0.1, 0.1) if case == "weak" else (0.98, 0, 0, 0),
                )
                self.assertFalse(row["changes"])

    def test_compensate_panning_and_no_offscreen_vacancy(self):
        trail = Trail()
        for f in range(3):
            trail.save(sample(f, face(8, x=100)))
        trail.step(sample(3), [[1, 0, 50], [0, 1, 0], [0, 0, 1]])
        self.assertFalse(trail.vacancy(face(5, x=150), 640))
        self.assertFalse(trail.vacancy(face(5, x=40), 640))
        self.assertTrue(trail.vacancy(face(5, x=210), 640))

    def test_group_flips_and_reveal_tail(self):
        gate = RiverGate()
        empty_history(gate)
        for f in (3, 4):
            row = gate_frame(gate, f, face(1, seat=0), face(2, seat=0, x=118))
            self.assertFalse(row["changes"])
        self.assertEqual(row["reviews"][0]["reason"], "cluster")
        for f, ids in [(5, range(10, 14)), (6, [14])]:
            changes = [
                {
                    "kind": "transfer",
                    "previous": "hand",
                    "zone": "river",
                    "seat": 0,
                    "id": i,
                }
                for i in ids
            ]
            row = gate_frame(
                gate,
                f,
                *(face(i, seat=0, x=140 + 30 * (i - 10)) for i in ids),
                changes=changes,
            )
            if f == 5:
                self.assertEqual(row["reviews"][0]["reason"], "batch")
            self.assertTrue(all(t.get("event_uncertain") for t in row["tiles"][1:]))
            self.assertFalse(row["changes"])


def history(*prior):
    links = Links()
    trail = Trail()
    for f in range(4):
        row = sample(f, face(1), *prior, play=1 if f == 2 else None)
        links.step(row, trail, {})
        trail.save(row)
    return links, trail


class Identity(unittest.TestCase):
    def test_gap_relabels_without_collision_on_return(self):
        links, trail = history()
        r = sample(6, face(2, "meld", 2, x=200))
        links.step(r, trail, {})
        (t,) = r["tiles"]
        self.assertEqual(
            (t["link_reason"], t["old_id"], t["id"], t["origin_frame"]),
            ("river_gap", 2, 1, 3),
        )
        r = sample(7, face(1), face(2, "meld", 2, x=200), play=1)
        links.restore(r)
        ids = [t["id"] for t in r["tiles"]]
        self.assertEqual(ids[1], 1)
        self.assertNotIn(ids[0], (1, 2))
        self.assertEqual(r["changes"][0]["id"], ids[0])

    def test_wrong_ambiguous_occupied_stale_or_same_seat(self):
        target = face(2, "meld", 2, x=200)
        for case in (
            "same",
            "prior",
            "occupied",
            "two",
            "weak",
            "old",
            "carried",
            "revealed",
            "slow",
            "early",
        ):
            with self.subTest(case=case):
                links, trail = (
                    history(
                        face(
                            3,
                            "meld",
                            2,
                            "W4" if case == "occupied" else "T2",
                            200 if case == "occupied" else 300,
                        )
                    )
                    if case in ("occupied", "prior")
                    else history()
                )
                opts = [target.copy()]
                if case == "same":
                    opts[0]["seat"] = 1
                if case == "weak":
                    opts[0]["confidence"] = 0.5
                if case == "two":
                    opts.append(face(3, "meld", 2, x=300))
                if case == "old":
                    opts[0]["seen"] = 8
                if case == "revealed":
                    opts.append(face(3, "hand", 2, x=300))
                if case == "carried":
                    opts[0]["state"] = "carried"
                r = sample(18 if case == "slow" else 4 if case == "early" else 6, *opts)
                links.step(r, trail, {})
                self.assertFalse(links.labels)
                self.assertFalse(r["changes"])

    def test_swap_needs_motion_and_different_existing_slot(self):
        for moving in (False, True):
            links, trail = history(face(2, "meld", 2, "B5", 200))
            if moving:
                links.moving[2] = 900
            row = sample(
                6, face(1, "meld", 2, None, 200), face(2, "meld", 2, "T2", 218)
            )
            links.step(row, trail, {})
            a, b = row["tiles"]
            if moving:
                self.assertEqual(
                    (a["id"], a["link_reason"], b["id"], b["link_reason"]),
                    (2, "restored_slot", 1, "slot_swap"),
                )
                self.assertEqual(links.labels, {1: 2, 2: 1})
            else:
                self.assertFalse(links.labels)

    def test_relabel_must_not_count_as_a_prior_meld_sighting(self):
        state = Continuity()
        state.step(sample(0, face(1)))
        state.step(sample(1, face(1), play=1))
        state.previous_meld[1] = face(1, "meld", 2)
        row = sample(3, dict(face(1, "meld", 2), link_reason="river_gap", old_id=2))
        first = state.step(row)
        self.assertFalse(first["updates"])
        self.assertIn("river", [t["zone"] for t in first["items"]])
        second = state.step(sample(4, face(1, "meld", 2)))
        self.assertEqual(second["updates"][0]["kind"], "river_to_meld")
        self.assertNotIn("river", [t["zone"] for t in second["items"]])
        self.assertFalse(state.step(sample(5, reset=True))["items"])

    def test_only_a_unique_stale_copy_can_reduce_hand_count(self):
        for stale, increase in ((1, 1), (2, 1), (1, 0), (0, 1)):
            with self.subTest(stale=stale, increase=increase):
                state = Continuity()
                state.hand = [face(1, "hand", 0), face(2, "hand", 0)]
                state.hand_time = 100
                state.held_ms = {i: 200 if i <= stale else 1000 for i in (1, 2)}
                state.withdrawal = (400, "T2", Counter(T2=1), Counter(T2=2))
                table = [face(3 + i, "meld", 0) for i in range(1 + increase)]
                state.notes = []
                own = state._own([], set(), table, sample(5))
                expected = stale == 1 and increase == 1
                self.assertEqual(len(own), 2 - int(expected))
                self.assertEqual(
                    [u["kind"] for u in state.notes],
                    ["hand_to_meld_count"] if expected else [],
                )
        self.assertTrue(supported("B2", Counter(B1=1, B2=1, B3=1)))
        self.assertFalse(supported("B2", Counter(B1=1, B2=1, T3=1)))

    def test_reset_and_blind_observer(self):
        obs = Observer()
        obs.gate.links.labels[1] = 2
        obs.reset()
        self.assertFalse(obs.gate.links.labels)
        self.assertTrue(set(PROFILES["v09"][1]) < set(PROFILES["v10"][1]))
        self.assertNotIn("identity_audit.py", PROFILES["v10"][1])


class Audit(unittest.TestCase):
    def test_late_missing_and_backdated_evidence(self):
        row = sample(4, face(1), play=1)
        e = dict(row["changes"][0], support_frame=3)
        before = {"code": "T2", "seat": 1, "ms": 600, "entity": 42}
        seen = {(3, 1): before, (4, 1): dict(before, ms=800)}
        self.assertEqual(rapid(row, e, seen)["support_entity"], 42)
        for change in (
            {"reported_ms": 600},
            {"support_frame": 4},
            {"support_frame": 2},
            {"code": "B3"},
        ):
            with self.assertRaises(ValueError):
                rapid(row, dict(e, **change), seen)

    def test_same_face_different_entity_is_a_wrong_link(self):
        src = face(32)
        row = sample(5)
        t = dict(
            face(1, "meld", 2),
            origin_frame=1,
            origin_seat=1,
            old_id=3,
            gap_ms=800,
            link_reason="river_gap",
        )
        observed = {
            (1, 1): {"ms": 200, "seat": 1, "code": "T2", "truth": src, "entity": 32}
        }
        for dest, outcome in (
            (None, "unverified"),
            (face(33, "meld", 2), "different"),
            (face(32, "meld", 2), "same"),
        ):
            self.assertEqual(link(row, t, observed, dest, 0)["outcome"], outcome)

    def test_count_contiguous_runs_only(self):
        runs = []
        current = {}
        for f, n in enumerate([5, 6, 4, 5]):
            row = sample(f)
            row["memory"] = {
                "items": [dict(face(i), frame=f) for i in range(n)],
                "conflict": n > 4,
            }
            conflicts(row, current, runs, {})
        self.assertEqual(
            [(r["first"], r["last"], r["max_count"]) for r in runs],
            [(0, 1, 6), (3, 3, 5)],
        )

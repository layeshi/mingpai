"""Contrast interrupted observations with real new copies, moves and cut streams."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_memory import evidence, key
from blind import PROFILES
from rechecked import Review
from reconcile_audit import verify_change, verify_play, verify_renewal
from returning import Recent
from transfer_window import TransferInventory
from v15b import Observer

from brain.tests.test_v09 import face, sample
from brain.tests.test_v13 import named


def kinds(row):
    return [u["kind"] for u in row["memory"]["updates"]]


class TransferWindow(unittest.TestCase):
    def test_partial_arrival_needs_two_new_neighbours_after_a_report(self):
        for case in (
            "close",
            "far",
            "one",
            "return",
            "rename",
            "new_throw",
            "old",
            "own",
            "same",
            "weak",
        ):
            with self.subTest(case=case):
                inv = TransferInventory()
                source = named(1, 1, "W4")
                dest = {"same": 1, "own": 0}.get(case, 3)
                left = face(2, "meld", dest, "W4", 250)
                right = face(3, "meld", dest, "W4", 400 if case == "far" else 265)
                if case == "weak":
                    right["zone_score"] = 0.6
                rows = [
                    sample(0, *([left] if case == "old" else [])),
                    sample(1, source, play=1),
                ]
                for f in range(2, 5):
                    tiles = [left]
                    play = None
                    if f == 4 and case != "one":
                        tiles.append(right)
                    if case == "return":
                        tiles.append(source)
                    if case == "rename":
                        tiles.append(dict(source, id=8))
                    if case == "new_throw" and f == 3:
                        play = 20
                        tiles.append(named(20, 2, "B4"))
                    rows.append(sample(f, *tiles, play=play))
                for r in rows:
                    r["memory"] = inv.step(r)
                self.assertFalse(any("group_arrival" in kinds(r) for r in rows[:-1]))
                self.assertEqual("group_arrival" in kinds(rows[-1]), case == "close")
                if case == "close":
                    note = next(
                        u
                        for u in rows[-1]["memory"]["updates"]
                        if u["kind"] == "group_arrival"
                    )
                    verify_change(rows, note)
                    self.assertNotIn(1, [v["id"] for v in rows[-1]["memory"]["items"]])
                    self.assertLessEqual(len(rows[-1]["memory"]["items"]), 2)
                    bad = dict(note, receiving=[2])
                    with self.assertRaises(ValueError):
                        verify_change(rows, bad)
                    for f in (5, 6):
                        m = inv.step(sample(f, source))
                    self.assertIn(1, [v["id"] for v in m["items"]])

    def test_hand_removal_requires_two_old_copies_and_three_seen_at_destination(self):
        for case in (
            "match",
            "fourth",
            "single",
            "incomplete",
            "not_same_track",
            "separated",
            "other_hand",
        ):
            with self.subTest(case=case):
                inv = TransferInventory()
                source = named(5, 1, "T5")
                old = [face(i, "hand", 0, "T5", 100 + i * 16) for i in range(1, 3)]
                if case == "fourth":
                    old.append(face(9, "hand", 0, "T5", 300))
                if case == "single":
                    old.pop()
                inv.hand = [evidence(t, sample(1)) for t in old]
                inv.hand_time = 200
                inv.new_call[0] = dict(
                    evidence(source, sample(2)), kind="river_to_meld", seat=0, source=1
                )
                meld = [face(i, "meld", 0, "T5", 100 + i * 15) for i in (5, 6, 7)]
                if case == "incomplete":
                    meld.pop()
                if case == "not_same_track":
                    meld[0]["id"] = 8
                if case == "separated":
                    meld[2] = face(7, "meld", 0, "T5", 320)
                row = sample(4, *meld, *([old[0]] if case == "other_hand" else []))
                inv.notes = []
                public = [evidence(t, row) for t in meld]
                own = inv._own([], set(), public, row)
                self.assertEqual(len(own), 0 if case == "match" else len(old))
                self.assertEqual(
                    any(u["kind"] == "hand_arrival" for u in inv.notes), case == "match"
                )

    def test_a_fifth_copy_without_transfer_evidence_is_a_conflict(self):
        inv = TransferInventory()
        copies = [face(i, "river", i % 4, "W7", 60 * i) for i in range(1, 6)]
        inv.step(sample(1, *copies))
        r = inv.step(sample(2, *copies))
        self.assertTrue(r["conflict"])
        self.assertEqual(len(r["items"]), 5)


class ReviewEvidence(unittest.TestCase):
    def test_renewal_requires_previous_delivery_and_distinct_readings(self):
        for case in (
            "confirmed",
            "unknown",
            "weak",
            "blocked",
            "not_visible",
            "different",
            "other_track",
        ):
            with self.subTest(case=case):
                state = Review()
                t = named(1, 1, "W5")
                history = []
                for f in range(9):
                    tiles = [t] if f < 2 else []
                    history.append(
                        state.step(
                            sample(
                                f,
                                *tiles,
                                play=1 if f == 0 and case != "unknown" else None,
                            )
                        )
                    )
                new = dict(
                    t,
                    id=2,
                    zone="unknown",
                    seat=None,
                    event_uncertain=True,
                    review_reason="multiple",
                )
                if case == "weak":
                    new["confidence"] = 0.75
                if case == "different":
                    new["code"] = "W2"
                if case == "blocked":
                    new["review_reason"] = "unconfirmed_source"
                if case == "not_visible":
                    new["border"] = True
                saved = copy.deepcopy(new)
                for f in (9, 10):
                    history.append(
                        state.step(
                            sample(f, new, *([t] if case == "other_track" else []))
                        )
                    )
                self.assertEqual(new, saved)
                self.assertNotIn("renewed_read", history[9]["tiles"][0])
                current = history[-1]["tiles"][0]
                self.assertEqual("renewed_read" in current, case == "confirmed")
                self.assertFalse(history[-1]["changes"])
                if case == "confirmed":
                    verify_renewal(history, current)
                    history[9]["tiles"][0]["code"] = "W1"
                    with self.assertRaises(ValueError):
                        verify_renewal(history, current)

    def test_uncertain_self_landing_needs_two_agreeing_votes(self):
        state = Review()
        t = named(20, 0, "B6", seen=2)
        t["river_scores"] = [0.55, 0.4, 0.02, 0.01]
        proposal = sample(0, t, play=20)
        proposal["changes"][0]["basis"] = "short_landing"
        rows = [state.step(proposal)]
        self.assertFalse(rows[0]["changes"])
        for f, s in enumerate((1, 2, 2), 1):
            rows.append(
                state.step(
                    sample(f, dict(t, river_scores=named(20, s, "B6")["river_scores"]))
                )
            )
        self.assertFalse(rows[1]["changes"] or rows[2]["changes"])
        e = rows[3]["changes"][0]
        self.assertEqual(
            (e["seat"], e["vote_frames"], e["reported_ms"]), (2, [2, 3], 600)
        )
        verify_play(rows, e)
        with self.assertRaises(ValueError):
            verify_play(rows, dict(e, reported_ms=200))
        self.assertEqual(proposal["tiles"][0], t)

    def test_real_same_name_from_another_seat_survives_a_weak_transfer_guard(self):
        for weak in (False, True):
            state = Review()
            state.step(sample(0, named(1, 1, "T1"), play=1))
            t = named(2, 2, "T1", x=250)
            if weak:
                t.update(zone_score=0.65, river_scores=[0.3, 0.55, 0.13, 0.01])
            row = state.step(sample(7, t, play=2))
            self.assertEqual(len(row["changes"]), 0 if weak else 1)
            if weak:
                self.assertEqual(row["reviews"][0]["reason"], "possible_take")

    def test_increase_requires_a_previously_single_face_and_two_joint_views(self):
        old = named(1, 0, "T6", seen=12)
        second = named(2, 0, "T6", x=150, seen=1)
        for case in ("new", "already_two", "missing", "renamed", "unreported"):
            with self.subTest(case=case):
                r = Recent()
                for f in range(5):
                    r.save(
                        sample(
                            f,
                            old,
                            *([dict(second, id=7)] if case == "already_two" else []),
                        )
                    )
                before = sample(8, old, *([second] if case != "missing" else []))
                r.save(before)
                row = sample(
                    9, dict(old, id=8 if case == "renamed" else 1), dict(second, seen=2)
                )
                public = {key(old): [evidence(old, before)]}
                result = r.increase(row, {} if case == "unreported" else {1: 0}, public)
                self.assertEqual(bool(result), case == "new")
                if result:
                    self.assertEqual(result["support_frame"], 8)

    def test_profile_provenance_duplicate_and_cut(self):
        self.assertEqual(
            set(PROFILES["v15b"][1]) - set(PROFILES["v15"][1]),
            {"v15b.py", "transfer_window.py", "returning.py", "rechecked.py"},
        )
        obs = Observer()
        first = obs.step(sample(0))
        first["memory"]["updates"].append({"kind": "hand_arrival"})
        obs.refine.known["stale"] = 1
        obs.refine.confirmed[1] = 0
        duplicate = obs.step(dict(sample(0), frame=1))
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(duplicate["frame"], 1)
        self.assertFalse(
            duplicate["memory"]["updates"]
            or duplicate["changes"]
            or duplicate["reviews"]
        )
        self.assertEqual(len(obs.refine.recent.window), 1)
        self.assertTrue(obs.step(sample(2, reset=True))["reset"])
        self.assertFalse(obs.refine.confirmed or obs.refine.known)
        self.assertEqual(len(obs.refine.recent.window), 1)


if __name__ == "__main__":
    unittest.main()

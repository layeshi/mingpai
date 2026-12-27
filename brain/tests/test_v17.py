"""Causal V17 checks for lost tracks, short landings and separately observed positions."""

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_memory import evidence, key
from blind import PROFILES
from packs import Pack
from v17 import Observer
from verification import Verification, VerifiedInventory
from verified_river import BriefLanding, Crossing, Returns
from verified_sets import CalledSet, HandSeparation

from brain.tests.test_v09 import face, sample
from brain.tests.test_v13 import named


def markers():
    seq = []
    for i, (x, y) in enumerate(
        [(40, 16), (180, 10), (300, 34), (295, 152), (170, 160), (30, 170), (105, 139)]
    ):
        a = named(30 + i, 3, "B" + str(i + 1), x)
        a["quad"] = [[u, v + y - 60] for u, v in a["quad"]]
        seq.append(a)
    return seq


def kinds(memory):
    return [u["kind"] for u in memory["updates"]]


def prior(t):
    old = evidence(t, sample(0))
    return SimpleNamespace(
        played_ids={t["id"]}, public={key(t): [old]}, uncertain_move=t["id"]
    )


class Transfers(unittest.TestCase):
    def setUp(self):
        self.book = VerifiedInventory()
        self.tile = named(1, 1, "T4")
        self.book.step(sample(0, self.tile, play=1))
        self.blank = face(1, "meld", 2, None)

    def test_same_number_and_two_blank_faces_are_insufficient(self):
        self.book.step(sample(1, self.blank))
        state = self.book.step(sample(2, self.blank))
        self.assertIn("transfer_pending", kinds(state))
        self.assertEqual([key(t) for t in state["items"]], [key(self.tile)])
        for f in (3, 4):
            self.assertNotIn(
                "river_to_meld", kinds(self.book.step(sample(f, self.blank)))
            )
        arrived = face(1, "meld", 2, "T4")
        self.assertIn("river_to_meld", kinds(self.book.step(sample(5, arrived))))

    def test_uncertain_path_even_after_recovery(self):
        self.book.step(sample(1, dict(self.blank, inferred_link=True)))
        for f in (2, 3):
            self.book.step(sample(f, face(1, "unknown", None, None)))
        self.book.step(sample(4, self.blank))
        self.assertIn("transfer_pending", kinds(self.book.step(sample(5, self.blank))))

    def test_fast_pan_to_known_other_set(self):
        old = face(11, "meld", 2, "B8", 205)
        self.book.packs.append(
            Pack(
                1,
                2,
                ("B8",) * 3,
                [evidence(face(n, "meld", 2, "B8"), sample(0)) for n in range(11, 14)],
                0,
                1,
                200,
            )
        )
        self.book.step(sample(2, dict(self.blank, inferred_link=True)))
        state = self.book.step(sample(3, face(1, "meld", 2, None, 190), old))
        self.assertIn("transfer_pending", kinds(state))
        self.assertNotIn("river_to_meld", kinds(state))

    def test_stable_recovery_and_named_transfer_remain_available(self):
        for code in (None, "T4"):
            inv = VerifiedInventory()
            inv.step(sample(0, self.tile, play=1))
            inv.step(sample(1, dict(self.blank, inferred_link=code is None)))
            state = inv.step(sample(2, face(1, "meld", 2, code)))
            self.assertIn("river_to_meld", kinds(state))
            self.assertFalse(any(t["zone"] == "river" for t in state["items"]))

    def test_disable_and_reset(self):
        a = VerifiedInventory(("transfer",))
        a.step(sample(0, self.tile, play=1))
        a.step(sample(1, self.blank))
        self.assertIn("river_to_meld", kinds(a.step(sample(2, self.blank))))
        self.assertEqual(a.step(sample(3, reset=True))["items"], [])
        self.assertIsNone(a.discard)
        self.assertIn("transfer", a.disabled)


class River(unittest.TestCase):
    def test_two_projected_positions_not_a_second_throw(self):
        for x, full in ((190, True), (230, True), (190, False)):
            cells = markers() if full else markers()[:4]
            old = named(1, 0, "T4", 190)
            inv = prior(old)
            returns = Returns()
            returns.step(sample(0, old, *cells, play=1), inv)
            for n in (1, 2):
                t = dict(
                    named(2, 0, "T4", x),
                    zone="unknown",
                    seat=None,
                    event_uncertain=True,
                    review_reason="unconfirmed_source",
                )
                r = sample(n, t, *cells)
                returns.step(r, inv)
                self.assertFalse(r["changes"])
                self.assertEqual("renewed_river" in t, n == 2 and full and x == 190)
            if x == 190 and full:
                weak = dict(
                    face(2, "unknown", None, None),
                    event_uncertain=True,
                    review_reason="unconfirmed_source",
                )
                returns.step(sample(3, weak), inv)
                self.assertTrue(weak["action_pending"])
                self.assertIsNone(weak["code"])

    def test_known_same_name_can_remain_after_occlusion(self):
        for carried in (True, False):
            cross = Crossing()
            t = named(1, 2, "T5", 190)
            inv = prior(t)
            for f in range(8):
                first = (
                    face(1, "moving", None, None)
                    if f in (6, 7) and carried
                    else t.copy()
                )
                if f in (6, 7) and carried:
                    first["state"] = "carried"
                cross.step(
                    sample(f, first, *markers(), play=1 if f == 0 else None), inv
                )
            for f in (8, 9, 10):
                old = dict(
                    named(2, 2, "T5", 190, f - 7),
                    zone="unknown",
                    seat=None,
                    code=None,
                    event_uncertain=True,
                    review_reason="reveal",
                    state="uncertain",
                )
                new = named(1, 1, "T5", 206)
                r = sample(f, new, old, *markers())
                cross.step(r, inv)
                self.assertEqual(len(r["changes"]), int(f == 9 and carried))
                self.assertEqual(new["id"], 2 if carried and f >= 9 else 1)
                self.assertIsNone(old["code"])
                if r["changes"]:
                    e = r["changes"][0]
                    self.assertEqual(
                        (e["id"], e["seat"], e["reported_ms"]), (2, 1, 1800)
                    )

    def test_rapid_landing_needs_arrival_and_stable_votes(self):
        for arrival, seat in (("carried", 2), ("clear", 2), ("carried", 1)):
            short = BriefLanding()
            inv = VerifiedInventory()
            short.step(sample(0, named(1, 1, "W2"), play=1), inv)
            short.step(
                sample(6, dict(face(2, "moving", None, None), state=arrival, seen=1)),
                inv,
            )
            short.step(sample(7, named(2, 2, "W3", 180, 2)), inv)
            t = dict(
                named(2, seat, "W3", 181, 3),
                seat_pending="seat_unseen",
                pending_landing=True,
                seat=None,
            )
            r = sample(8, t)
            r["reviews"] = [{"id": 2, "seat": seat, "reason": "seat_unseen"}]
            short.step(r, inv)
            ok = seat == 2 and arrival == "carried"
            self.assertEqual(len(r["changes"]), int(ok))
            if ok:
                self.assertEqual(r["changes"][0]["reported_ms"], 1600)
                self.assertEqual(t["seat"], 2)
                later = sample(9, named(2, 2, "W3", 181, 4), play=2)
                short.step(later, inv)
                self.assertEqual(later["changes"], [])
                self.assertEqual(later["reviews"][0]["reason"], "already_reported")


class Groups(unittest.TestCase):
    def test_aligned_reread_preserves_original_witnesses(self):
        for variant in (
            "renamed",
            "extra",
            "different",
            "late",
            "no_reader",
            "not_seen",
        ):
            check = CalledSet()
            call = {
                "kind": "river_to_meld",
                "id": 1,
                "code": "W2",
                "frame": 1,
                "ms": 200,
            }
            line = [
                dict(
                    face(n, "meld", 2, "W2", 100 + 15 * n),
                    state="small",
                    distant_read=variant != "no_reader",
                )
                for n in range(1, 4)
            ]
            row = sample(3, *line)
            refs = [evidence(t, row) for t in line]
            if variant == "not_seen":
                refs[0]["move"] = {"frame": 1}
            groups = [(2, ("W2",) * 3, refs, frozenset([1, 2, 3]))]
            self.assertEqual(list(check.observe(row, [], {2: call}, groups)), [])
            again = copy.deepcopy(line)
            again[-1].update(id=4, code="W1")
            if variant == "different":
                again[1]["code"] = "T2"
            if variant == "extra":
                again.append(face(3, "unknown", None, None))
            result = list(
                check.observe(
                    sample(7 if variant == "late" else 4, *again), [], {2: call}, []
                )
            )
            self.assertEqual(bool(result), variant == "renamed")
            if result:
                self.assertEqual(result[0][0][2], refs)
                self.assertNotIn(4, result[0][0][3])

    def test_no_withdrawal_with_independent_fourth_in_hand(self):
        for condition in ("clear", "in_hand", "missing", "wrong", "partial"):
            sep = HandSeparation()
            known = [
                face(i, "hand", 0, "B4" if i <= 3 else "T" + str(i - 3), 100 + 15 * i)
                for i in range(1, 11)
            ]
            before = [evidence(t, sample(0)) for t in known]
            for f in (1, 2):
                line = [face(i, "meld", 0, "B4", 15 + 15 * i) for i in (1, 2, 3)]
                if condition != "missing":
                    line.append(
                        face(
                            11,
                            "hand" if condition == "in_hand" else "unknown",
                            0 if condition == "in_hand" else None,
                            "B4",
                            75,
                        )
                    )
                hand = copy.deepcopy(known[3:])
                if condition == "wrong":
                    hand[1]["code"] = "W8"
                if condition == "partial":
                    hand.pop()
                row = sample(f, *line, *hand)
                sep.observe(row)
            note = {"pack": 2, "codes": ["B4"] * 3, "ids": [1, 2, 3]}
            check = sep.check(
                row, note, before, before[1:], [SimpleNamespace(seat=0)] * 2
            )
            self.assertEqual(bool(check), condition == "clear")

    def test_no_cap_or_hidden_name_imputation(self):
        v = Verification()
        tiles = [named(i, i % 4, "B8", 20 * i) for i in range(1, 6)]
        for f in range(2):
            row = sample(f, *tiles)
            original = copy.deepcopy(row)
            result = v.step(row)
            self.assertEqual(row, original)
        self.assertTrue(result["memory"]["conflict"])
        self.assertEqual(len(result["memory"]["items"]), 5)

    def test_no_cross_segment_or_duplicate_history(self):
        self.assertTrue(set(PROFILES["v16"][1]) < set(PROFILES["v17"][1]))
        obs = Observer()
        obs.step(sample(0))
        book = obs.verification
        self.assertTrue(obs.step(sample(0))["duplicate"])
        self.assertEqual(len(book.landing.history), 1)
        self.assertTrue(obs.step(sample(1, reset=True))["reset"])
        self.assertIsNot(book, obs.verification)
        self.assertEqual(len(obs.verification.landing.history), 1)

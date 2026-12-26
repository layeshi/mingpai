"""Prove V13's count updates, fallback bounds and visual evidence rules."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from blind import PROFILES
from ledger import replay
from move_audit import check_update
from moves import MoveInventory
from river_review import RiverReview

from brain.tests.test_v09 import face, sample
from brain.tests.test_v12 import group


def named(i, seat, code, x=100, seen=1):
    votes = [0.001] * 4
    votes[seat] = 0.997
    return dict(
        face(i, seat=seat, code=code, x=x), seen=seen, status="new", river_scores=votes
    )


def hand():
    return [
        face(i + 10, "hand", 0, c, 100 + i * 15)
        for i, c in enumerate(
            [
                "B9",
                "B9",
                "W1",
                "W2",
                "W3",
                "W4",
                "W5",
                "W6",
                "W7",
                "W8",
                "W9",
                "B1",
                "B3",
            ]
        )
    ]


def kinds(row):
    return [u["kind"] for u in row["memory"]["updates"]]


class Moves(unittest.TestCase):
    def setUp(self):
        self.m = MoveInventory()
        self.rows = []

    def observe(self, *tiles, **kw):
        row = sample(len(self.rows), *tiles, **kw)
        row["memory"] = self.m.step(row)
        self.rows.append(row)
        for u in row["memory"]["updates"]:
            if u["kind"] in (
                "river_taken",
                "river_seat_kept",
                "hand_to_pack",
                "pack_reacquired",
            ):
                check_update(self.rows, u)
        return row

    def test_take_one_copy_and_keep_the_other(self):
        a = face(30, code="W2")
        b = face(31, code="W2", x=200)
        self.observe(a)
        self.observe(a, b, play=31)
        g = group("W1", "W2", "W3")
        self.observe(a, *g)
        row = self.observe(a, *g)
        self.assertIn("river_taken", kinds(row))
        items = row["memory"]["items"]
        self.assertEqual({t["id"] for t in items}, {30, 1, 2, 3})
        change = next(u for u in row["memory"]["updates"] if u["kind"] == "river_taken")
        self.assertEqual(change["origin"]["id"], 31)
        self.assertNotIn(31, change["ids"])
        self.assertEqual(change["arrival"]["id"], 2)
        bad = copy.deepcopy(change)
        bad["removed"]["id"] = 30
        with self.assertRaises(ValueError):
            check_update(self.rows, bad)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tracks.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
            replay(p, Path(d) / "ledger", "v13")
            row["memory"]["updates"].clear()
            p.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
            with self.assertRaises(ValueError):
                replay(p, Path(d) / "bad", "v13")

    def test_visible_or_reacquired_source_blocks_withdrawal(self):
        for identity in (30, 60):
            with self.subTest(identity=identity):
                self.setUp()
                a = face(30, code="W2")
                self.observe(a, play=30)
                g = group("W1", "W2", "W3")
                for _ in range(2):
                    row = self.observe(dict(a, id=identity), *g)
                self.assertNotIn("river_taken", kinds(row))
                self.assertTrue(
                    any(t["zone"] == "river" for t in row["memory"]["items"])
                )

    def test_stale_or_interrupted_offer_cannot_erase_old_river(self):
        for mode in ("another_play", "reset", "old", "known"):
            with self.subTest(mode=mode):
                self.setUp()
                g = group("T2", "T2", "T2")
                if mode == "known":
                    self.observe(*g)
                    self.observe(*g)
                self.observe(face(7), play=7)
                if mode == "old":
                    for _ in range(60):
                        self.observe()
                if mode == "reset":
                    self.observe(reset=True)
                if mode == "another_play":
                    self.observe(face(8, code="W5"), play=8)
                self.observe(*g)
                row = self.observe(*g)
                self.assertNotIn("river_taken", kinds(row))
                self.assertEqual(
                    7 in {v["id"] for v in row["memory"]["items"]}, mode != "reset"
                )

    def test_ambiguous_group_does_not_supply_a_missing_tile(self):
        self.observe(face(7), play=7)
        for _ in range(4):
            row = self.observe(*group("T2", "T2", None))
            self.assertNotIn("river_taken", kinds(row))
            self.assertTrue(any(t["id"] == 7 for t in row["memory"]["items"]))

    def test_seat_kept_without_relabeling_raw_observation(self):
        self.observe(face(7), play=7)
        self.observe(face(7))
        r = self.observe(face(7, seat=0))
        self.assertIn("river_seat_kept", kinds(r))
        row = self.observe(face(7, seat=0))
        self.assertEqual(row["tiles"][0]["seat"], 0)
        self.assertEqual(row["memory"]["items"][0]["seat"], 1)
        self.assertEqual(row["memory"]["items"][0]["frame"], 1)
        for _ in range(152):
            row = self.observe()
        self.assertEqual(row["memory"]["items"], [])

    def test_own_pack_and_two_tile_departure(self):
        self.observe(*hand())
        self.observe(*hand())
        self.observe(face(30, code="B9"), play=30)
        self.observe()
        for _ in range(2):
            row = self.observe(*group("B9", "B9", "B9", seat=0, first=50))
        self.assertIn("hand_to_pack", kinds(row))
        self.assertIn("river_taken", kinds(row))
        self.assertNotIn("river_to_meld", kinds(row))
        self.assertEqual(
            len([t for t in row["memory"]["items"] if t["zone"] == "hand"]), 11
        )
        again = self.observe(*group("B9", "B9", "B9", seat=0, first=50))
        self.assertNotIn("hand_to_pack", kinds(again))
        self.assertEqual(len(again["memory"]["items"]), 14)

    def test_unreported_offer_requires_hand_departure(self):
        for follows in (True, False):
            with self.subTest(follows=follows):
                self.setUp()
                self.observe(*hand())
                self.observe(*hand())
                for _ in range(2):
                    self.observe(face(40, code="B9"), *hand())
                self.observe()
                g = group("B9", "B9", "B9", seat=0, first=60)
                if follows:
                    g[2]["id"] = 10
                for _ in range(2):
                    row = self.observe(*g)
                self.assertEqual("river_taken" in kinds(row), follows)
                self.assertFalse(row["changes"])
                self.assertEqual(len(row["memory"]["packs"]), int(follows))

    def test_true_fourth_is_never_a_duplicate_of_the_old_set(self):
        for _ in range(2):
            self.observe(*group("T2", "T2", "T2"))
        for _ in range(2):
            row = self.observe(*group("T2", "T2", "T2", "T2"))
        self.assertEqual(len(row["memory"]["items"]), 4)
        self.assertNotIn("pack_reacquired", kinds(row))
        self.assertIn("pack_upgraded", kinds(row))

    def test_reacquired_group_drops_only_superseded_members(self):
        old = group("B2", "B2", "B2", seat=1, first=10)
        for _ in range(2):
            self.observe(*old)
        self.observe(*old, face(50, seat=2, code="W4"), play=50)
        for _ in range(2):
            self.observe(*old, face(50, "meld", 1, "W4", 225))
        self.observe(*old, face(50, "meld", 1, "W4", 225))
        acquired = group("B2", "B2", "B2", seat=1, first=20)
        row = self.observe(*acquired)
        self.assertEqual(kinds(row).count("pack_reacquired"), 3)
        b2 = [t["id"] for t in row["memory"]["items"] if t["code"] == "B2"]
        self.assertEqual(sorted(b2), [20, 21, 22])
        self.assertIn(50, {v["id"] for v in row["memory"]["items"]})
        self.assertFalse(row["memory"]["conflict"])

    def test_no_foreign_discard_for_hands_moving_in_place(self):
        self.observe(*hand())
        self.observe(*hand())
        for _ in range(3):
            row = self.observe(*group("W3", "W4", "W5", seat=0, first=41))
        self.assertFalse(row["memory"]["packs"])
        self.assertEqual(len(row["memory"]["items"]), 13)

    def test_never_deduct_a_still_visible_hand_copy(self):
        for _ in range(2):
            self.observe(*hand())
        self.observe(face(30, code="B9"), play=30)
        for _ in range(2):
            row = self.observe(hand()[0], *group("B9", "B9", "B9", seat=0, first=50))
        self.assertNotIn("hand_to_pack", kinds(row))
        self.assertIn(10, {t["id"] for t in row["memory"]["items"]})

    def test_no_truncation_at_four(self):
        plays = [face(i, seat=i % 4, code="T1", x=80 + i * 24) for i in range(1, 6)]
        for _ in range(2):
            row = self.observe(*plays)
        self.assertTrue(row["memory"]["conflict"])
        self.assertEqual(len(row["memory"]["items"]), 5)

    def test_profile(self):
        base = set(PROFILES["v12"][1])
        self.assertEqual(
            set(PROFILES["v13"][1]) - base,
            {"moves.py", "v13.py", "river_map.py", "river_review.py"},
        )
        self.assertFalse(
            {"move_rounds.py", "move_audit.py", "assessment.py", "ledger.py"} & base
        )


class Delivery(unittest.TestCase):
    def setUp(self):
        self.review = RiverReview()

    def send(self, f, *tiles, play=None, reset=False, basis=None):
        row = sample(f, *tiles, play=play, reset=reset)
        if basis:
            row["changes"][0].update(basis=basis, support_frame=f - 1)
        self.review.step(row)
        return row

    def table(self, shift=0, n=8):
        tiles = []
        for i, (x, y) in enumerate(
            [
                (60, 50),
                (180, 55),
                (250, 85),
                (230, 175),
                (65, 180),
                (125, 230),
                (120, 85),
                (205, 126),
            ][:n]
        ):
            t = named(100 + i, 2, "W3", x + shift)
            t["quad"] = [[a, b + y - 67] for a, b in t["quad"]]
            tiles.append(t)
        return tiles

    def test_perspective_reacquisition_needs_two_views_and_other_markers(self):
        for n, x, same in [(8, 135, True), (8, 176, False), (5, 135, False)]:
            with self.subTest(n=n, x=x):
                self.setUp()
                for f in (0, 1):
                    self.send(f, *self.table(n=n), named(30, 1, "B2", 120))
                self.send(2)
                self.send(3)
                t = named(34, 1, "B2", x)
                self.send(4, *self.table(15, n), t)
                row = self.send(5, *self.table(15, n), t, play=34)
                self.assertEqual(bool(row["changes"]), not same)
                if same:
                    proof = row["reviews"][0]
                    self.assertEqual(proof["reason"], "same_spot")
                    self.assertEqual(proof["prior"]["id"], 30)
                    self.assertNotIn(34, proof["prior"]["after"]["markers"])
                    self.assertFalse(t.get("event_uncertain"))

    def test_two_frame_pan_needs_back_and_new_face(self):
        for backs in (2, 4):
            self.setUp()
            self.send(0, face(1), play=1)
            b = [
                dict(face(100 + i, "hand", 2, None), surface="back")
                for i in range(backs)
            ]
            self.send(17, named(5, 2, "W3", 16), *b)
            row = self.send(18, named(5, 2, "W3", 100, 2), *b)
            self.assertEqual(bool(row["changes"]), backs >= 3)
            if backs >= 3:
                (e,) = row["changes"]
                self.assertEqual(
                    (e["reported_ms"], e["support_frame"], e["basis"]),
                    (3600, 17, "pan_landing"),
                )
                self.assertFalse(
                    self.send(19, named(5, 2, "W3", 100, 3), play=5)["changes"]
                )

    def test_occlusion_and_reset(self):
        self.send(0, face(1), play=1)
        b = [dict(face(i + 20, "hand", 2, None), surface="back") for i in range(3)]
        self.send(16, dict(face(8, seat=2, code=None), state="occluded"))
        self.send(18, dict(named(8, 2, "W4", 100), status="recovered"), *b)
        r = self.send(19, named(8, 2, "W4", 120, 2), *b)
        self.assertEqual(r["changes"][0]["mask_frame"], 16)
        self.send(20, reset=True)
        self.assertFalse(self.review.announced)
        self.assertFalse(self.review.held)

    def test_unconfirmed_source_then_nearby_flip(self):
        self.send(0, face(1), play=1)
        first = self.send(8, named(4, 0, "B4", 120), play=4, basis="observed_vacancy")
        self.assertFalse(first["changes"])
        both = self.send(9, named(4, 0, "B4", 120, 2), named(5, 0, "T3", 145))
        self.assertTrue(all(t["event_uncertain"] for t in both["tiles"]))
        self.assertEqual([n["reason"] for n in both["reviews"]], ["paired_flips"] * 2)
        self.assertFalse(self.send(10, named(5, 0, "T3", 145, 2), play=5)["changes"])

    def test_multiple_adjacent_flips_cannot_generate_a_second_throw(self):
        self.send(0, named(13, 1, "W7"), play=13)
        first = self.send(
            10,
            named(21, 1, "T6"),
            dict(face(22, seat=1, code=None, x=120), state="occluded"),
            play=21,
        )
        self.assertFalse(first["changes"])
        self.assertEqual(first["reviews"][0]["reason"], "successive_flips")
        r = self.send(12, named(21, 1, "T6"), named(22, 1, "T8", 120), play=22)
        self.assertFalse(r["changes"])
        self.assertTrue(all(v["event_uncertain"] for v in r["tiles"]))

    def test_offer_cannot_survive_seek(self):
        self.send(0, face(1), play=1)
        self.send(8, named(4, 0, "B4", 120), play=4, basis="observed_vacancy")
        row = self.send(9, named(4, 0, "B4", 120, 2), reset=True)
        self.assertFalse(row["changes"])
        self.assertFalse(self.review.waiting)

    def test_rechecked_source_reports_now(self):
        self.send(0, face(1), play=1)
        self.send(8, named(4, 0, "B4", 120), play=4, basis="observed_vacancy")
        row = self.send(9, named(4, 0, "B4", 120, 2))
        (e,) = row["changes"]
        self.assertEqual(
            (e["basis"], e["t_ms"], e["reported_ms"]), ("source_rechecked", 1600, 1800)
        )

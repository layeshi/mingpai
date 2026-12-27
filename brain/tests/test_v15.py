"""V15: adverse examples, genuine fourth copies, source evidence and resets."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_memory import evidence
from blind import PROFILES
from packs import Pack
from reconcile import OwnStrip, ReconciledInventory
from reconcile_review import ReconcileReview, recover_source
from taken import Departure
from v15 import Observer

from brain.tests.test_v09 import face, sample
from brain.tests.test_v13 import named


def grid():
    result = []
    for x in (150, 250, 350):
        for y in (60, 120, 180):
            t = named(len(result) + 1, 2, "W1", x)
            t["quad"] = [[a, b + y - 60] for a, b in t["quad"]]
            result.append(t)
    return result


def origin(i=20):
    t = named(i, 1, "T8", 200)
    t["quad"] = [[a, b + 30] for a, b in t["quad"]]
    return t


class Recognition(unittest.TestCase):
    def test_profile_isolation_and_reset(self):
        runtime = set(PROFILES["v15"][1])
        self.assertEqual(
            runtime - set(PROFILES["v14"][1]),
            {"v15.py", "reconcile.py", "reconcile_review.py", "taken.py"},
        )
        o = Observer()
        o.delivery.past.append((0, 0, {}))
        o.inventory.strip.last.add(127)
        o.inventory.step(sample(0, origin(), play=20))
        self.assertIsNotNone(o.inventory.departure.pending)
        o.reset()
        self.assertIs(o.tracker.review, o.delivery)
        self.assertFalse(o.delivery.past)
        self.assertFalse(o.inventory.strip.last)
        self.assertIsNone(o.inventory.departure.pending)

    def test_named_unknown_requires_the_same_claimed_id_and_two_aligned_peers(self):
        a = face(1, "unknown", None, "W1", 120)
        b = face(2, "meld", 0, "W1", 135)
        c = face(3, "meld", 0, "W1", 150)
        move = {0: {"frame": 1, "ms": 200, "id": 1, "code": "W1"}}
        for alternative in (
            dict(a, id=4),
            dict(a, code=None),
            dict(a, state="private"),
            dict(a, zone="hand", seat=1),
        ):
            recover_source(sample(4, alternative, b, c), move)
            self.assertNotIn("group_support", alternative)
        recover_source(sample(4, a, b, face(3, "meld", 0, "W1", 300)), move)
        self.assertNotIn("group_support", a)
        recover_source(sample(4, a, b, c), move)
        self.assertEqual((a["zone"], a["seat"], a["code"]), ("meld", 0, "W1"))
        self.assertEqual(a["group_support"]["ids"], [2, 3])

    def test_fourth_real_copy_and_a_separated_row_survive(self):
        strip = OwnStrip()
        tiles = [face(i, "meld", 0, "B4", 100 + i * 15) for i in range(1, 4)]
        row = sample(10, *tiles)
        pack = Pack(1, 0, ("B4",) * 3, [evidence(v, row) for v in tiles], 4, 10, 2000)
        self.assertFalse(strip.check(row, [pack]))
        replay = [
            dict(t, id=t["id"] + 10, zone="hand" if t["id"] > 1 else "meld")
            for t in tiles
        ]
        fourth = face(14, "hand", 0, "B4", 160)
        hit = strip.check(sample(12, *replay, fourth), [pack])
        self.assertEqual(set(hit), {12, 13})
        self.assertEqual(hit[12]["reference_frame"], 10)
        self.assertFalse(strip.check(sample(13, *tiles, fourth), [pack]))
        self.assertFalse(
            strip.check(sample(14, *replay[:2], face(15, "hand", 0, "B4", 212)), [pack])
        )
        self.assertFalse(strip.check(sample(15, *replay), []))

    def test_conflict_never_truncated_by_count(self):
        inv = ReconciledInventory()
        copies = [face(i, "river", i % 4, "W7", 60 * i) for i in range(1, 6)]
        inv.step(sample(1, *copies))
        result = inv.step(sample(2, *copies))
        self.assertTrue(result["conflict"])
        self.assertEqual(len(result["items"]), 5)

    def test_two_empty_views_retract_only_the_vacated_copy(self):
        inv = ReconciledInventory()
        second = named(24, 1, "T8", 440)
        inv.step(sample(0, *grid(), second))
        inv.step(sample(1, *grid(), second, origin(), play=20))
        other = face(32, "meld", 3, "T8", 400)
        first = inv.step(sample(2, *grid(), second, other))
        self.assertIn(20, {v["id"] for v in first["items"]})
        changed = inv.step(sample(3, *grid(), second, other))
        self.assertEqual(
            {
                v["id"]
                for v in changed["items"]
                if v["code"] == "T8" and v["zone"] == "river"
            },
            {24},
        )
        u = next(u for u in changed["updates"] if u["kind"] == "source_vacated")
        self.assertEqual([v["frame"] for v in u["vacancy"]], [2, 3])
        # Incomplete destination never creates the two unseen faces.
        self.assertLessEqual(sum(v["zone"] == "meld" for v in changed["items"]), 1)
        inv.step(sample(4, *grid(), second, origin()))
        restored = inv.step(sample(5, *grid(), second, origin()))
        self.assertEqual(
            {v["id"] for v in restored["items"] if v["code"] == "T8"}, {20, 24}
        )
        self.assertIn("source_restored", [u["kind"] for u in restored["updates"]])

    def test_occlusion_preexisting_group_and_renaming_do_not_prove_a_claim(self):
        for case in ("old", "covered", "rename", "only_one_read", "own", "new_throw"):
            d = Departure()
            t = origin()
            other = face(31, "meld", 0 if case == "own" else 3, "T8", 375)
            src = evidence(t, sample(1))
            if case == "old":
                d.step(sample(0, other), [])
            d.step(sample(1, *grid(), t, play=20), [src])
            for f in range(2, 6):
                add = [other] if case != "only_one_read" or f == 2 else []
                if case == "covered":
                    add.append(dict(origin(23), code=None, state="occluded"))
                if case == "rename" and f == 2:
                    add.append(origin(23))
                if case == "new_throw" and f == 2:
                    add.append(named(87, 3, "B7", 480))
                self.assertIsNone(
                    d.step(
                        sample(
                            f,
                            *grid(),
                            *add,
                            play=87 if case == "new_throw" and f == 2 else None,
                        ),
                        [src],
                    ),
                    case,
                )

    def test_burst_screen_and_distinct_discards(self):
        r = ReconcileReview()
        a = named(10, 0, "B8", 120, seen=2)
        b = named(11, 0, "T1", 165)
        row = sample(3, a, b, play=10)
        row["changes"][0].update(basis="short_landing", support_frame=2)
        r.step(row)
        self.assertFalse(row["changes"])
        self.assertEqual(
            [u["reason"] for u in row["reviews"]], ["simultaneous_faces"] * 2
        )
        self.assertTrue(all(t["event_uncertain"] for t in row["tiles"]))
        later = sample(17, named(11, 0, "T1", 165), play=11)
        r.step(later)
        self.assertFalse(later["changes"])
        r = ReconcileReview()
        for n, seat in [(0, 1), (12, 2)]:
            t = named(n + 11, seat, "T1", 120)
            row = sample(n, t, play=t["id"])
            r.step(row)
            self.assertEqual(len(row["changes"]), 1)

    def test_missing_middle_frame_requires_old_empty_view(self):
        for covered in (False, True):
            r = ReconcileReview()
            p = named(50, 3, "B2", 490)
            r.step(sample(0, p, play=50))
            for f in range(1, 13):
                observed = grid()
                if f in (10, 12):
                    observed.append(origin())
                elif f == 11:
                    observed.append(dict(origin(), code=None, state="uncertain"))
                elif covered:
                    observed.append(dict(origin(44), code=None, state="occluded"))
                row = sample(f, *observed)
                r.step(row)
            self.assertEqual(len(row["changes"]), int(not covered))
            if not covered:
                e = row["changes"][0]
                self.assertEqual(e["basis"], "interrupted_read")
                self.assertEqual(e["support_frame"], 10)
                self.assertEqual(e["reported_ms"], row["t_ms"])

    def test_seat_requires_both_call_and_votes(self):
        for called, votes in ((True, True), (True, False), (False, True)):
            r = ReconcileReview()
            r.step(sample(0, named(15, 2, "B2", 490), play=15))
            if called:
                r.remember(
                    [
                        {
                            "kind": "river_to_meld",
                            "frame": 3,
                            "id": 15,
                            "seat": 3,
                            "ms": 600,
                        }
                    ]
                )
            for f in range(10, 13):
                t = named(66, 2, "B8")
                t.update(
                    seat_score=0.69,
                    river_scores=[0, 0, 0.05, 0.95] if votes else [0, 0, 0.90, 0.1],
                )
                r.step(sample(f, t))
            row = sample(13, dict(named(66, 2, "B8"), seat_score=0.68), play=66)
            r.step(row)
            expected = 3 if called and votes else 2
            self.assertEqual(row["changes"][0]["seat"], expected)
            self.assertEqual(row["tiles"][0]["seat"], expected)


if __name__ == "__main__":
    unittest.main()

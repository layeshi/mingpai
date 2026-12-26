"""V14 delivery, evidence lifetime and independent replay checks."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from blind import PROFILES
from clear_spot import ClearSpot, plane, vacant
from landing_review import LandingFlow, LandingReview
from river_links import Links
from river_stay import RiverInventory
from stay_audit import delivery
from stay_proof import RiverProof
from v14 import Observer

from brain.tests.test_v09 import face, sample
from brain.tests.test_v13 import kinds, named


class Retention(unittest.TestCase):
    def setUp(self):
        self.inv = RiverInventory()
        self.check = RiverProof()
        self.first = named(1, 2, "W5")
        self.next = named(2, 1, "T2", x=180)

    def observe(self, f, *tiles, **kw):
        row = sample(f, *tiles, **kw)
        row["memory"] = self.inv.step(row)
        self.check.step(row, row["memory"])
        return row

    def begin(self, reads=4, later=True, publish=True):
        for f in range(reads):
            self.observe(f, self.first, play=1 if f == 0 and publish else None)
        if later:
            self.observe(5, self.next, play=2)

    def test_actual_age_not_reset(self):
        self.begin()
        self.assertNotIn("river_retained", kinds(self.observe(153)))
        row = self.observe(154)
        self.assertIn("river_retained", kinds(row))
        t = next(t for t in row["memory"]["items"] if t["id"] == 1)
        self.assertEqual((t["frame"], t["ms"]), (3, 600))
        self.assertEqual(
            t["retained_river"],
            {"reads": [0, 1, 2, 3], "play_frame": 0, "next_frame": 5},
        )
        row = self.observe(180)
        self.assertNotIn("river_retained", kinds(row))
        self.assertEqual(row["memory"]["items"], [t])
        row = self.observe(181, dict(self.first, event_uncertain=True))
        self.assertIn("river_released", kinds(row))
        self.assertFalse(self.observe(182)["memory"]["items"])

    def test_next_play_required(self):
        self.begin(later=False)
        self.assertFalse(self.observe(160)["memory"]["items"])

    def test_same_seat_cannot_confirm(self):
        self.next = named(2, 2, "B2")
        self.begin()
        self.assertFalse(self.observe(160)["memory"]["items"])

    def test_short_read_or_weak_region_cannot_extend(self):
        self.begin(reads=2)
        self.assertFalse(self.observe(160)["memory"]["items"])
        self.first["river_scores"][2] = 0.6
        self.begin()
        self.assertFalse(self.observe(160)["memory"]["items"])

    def test_provisional_cannot_extend(self):
        self.begin(publish=False)
        self.assertFalse(self.observe(160)["memory"]["items"])

    def test_renumber_or_duplicate_cancels(self):
        self.begin()
        self.observe(160)
        row = self.observe(161, named(3, 2, "W5"))
        self.assertIn("river_released", kinds(row))
        self.assertFalse(any("retained_river" in t for t in row["memory"]["items"]))

    def test_release_on_move_or_reset(self):
        self.begin()
        self.observe(160)
        row = self.observe(161, face(1, "meld", 3, "W5"))
        self.assertIn("river_released", kinds(row))
        self.assertFalse(self.inv.slots)
        self.assertFalse(self.observe(162, reset=True)["memory"]["items"])
        self.assertFalse(self.check.plays)

    def test_proof_is_independent(self):
        self.begin()
        before = copy.deepcopy(self.check)
        row = self.observe(160)
        for bad in [
            {"reads": [0, 1]},
            {"reads": [0, 1, 4]},
            {"next_frame": 4},
            {"play_frame": 2},
        ]:
            wrong = copy.deepcopy(row["memory"])
            wrong["items"][0]["retained_river"].update(bad)
            with self.assertRaises(ValueError):
                copy.deepcopy(before).step(row, wrong)
        with self.assertRaises(ValueError):
            before.step(row, dict(row["memory"], updates=[]))
        with self.assertRaises(ValueError):
            self.check.step(
                sample(161, dict(self.first, old_id=8)), dict(row["memory"], updates=[])
            )

    def test_return_only_if_unannounced(self):
        tile = named(4, 0, "T8")
        hand = face(4, "hand", 0, "T8")
        self.observe(0, tile)
        self.observe(1, tile)
        self.assertNotIn("hand_return", kinds(self.observe(2, hand)))
        row = self.observe(3, hand)
        self.assertIn("hand_return", kinds(row))
        self.observe(4, tile, play=4)
        self.observe(5, hand)
        self.assertNotIn("hand_return", kinds(self.observe(6, hand)))


class Landing(unittest.TestCase):
    def test_profile_and_reset(self):
        runtime = PROFILES["v14"][1]
        self.assertTrue(set(PROFILES["v13"][1]) < set(runtime))
        self.assertFalse(
            {"stay_audit.py", "stay_proof.py", "stay_rounds.py"} & set(runtime)
        )
        o = Observer()
        o.delivery.announced.add(21)
        o.reset()
        self.assertIs(o.tracker.review, o.delivery)
        self.assertFalse(o.delivery.announced)

    def retry(self, published):
        review = LandingReview()
        flow = LandingFlow()
        flow.review = review
        a = face(10, "hand", 0, "B1")
        b = dict(named(10, 0, "B1"), pending_landing=True)
        c = named(12, 0, "B1")
        rows = [
            sample(0, a),
            sample(1, b, play=10 if published else None),
            sample(2, c),
        ]
        for r in rows:
            review.step(r)
        flow.reports[0, "B1"] = 200
        row = sample(3, dict(c, seen=2), play=12)
        flow._resolve(row, row["t_ms"], {})
        review.step(row)
        return rows + [row]

    def test_unpublished_can_retry(self):
        rows = self.retry(False)
        events = rows[-1]["changes"]
        self.assertEqual([e["basis"] for e in events], ["retried_landing"])
        delivery(rows, events[0])
        rows[1]["tiles"][0].pop("pending_landing")
        with self.assertRaises(ValueError):
            delivery(rows, events[0])

    def test_published_stays_suppressed(self):
        row = self.retry(True)[-1]
        self.assertFalse(row["changes"])
        self.assertNotIn("landing_retry", row["tiles"][0])

    def test_simultaneous_copy_required(self):
        review = LandingReview()
        former = named(5, 1, "W9")
        origin = face(4, "hand", 0, "W9")
        here = named(5, 0, "W9", 210)
        there = named(8, 1, "W9")
        for f in range(20):
            review.step(sample(f, former, origin, play=5 if f == 0 else None))
        review.step(sample(20, here, there))
        self.assertFalse(review._split(here, sample(21, here)))
        row = sample(21, here, there)
        review.step(row)
        self.assertFalse(row["changes"])

    def test_stationary_copy_keeps_label(self):
        review = LandingReview()
        links = Links()
        grid = []
        for x in (100, 200, 300):
            for y in (60, 120, 180):
                t = named(20 + len(grid), 2, "T2", x)
                t["quad"] = [[a, b + y - 60] for a, b in t["quad"]]
                grid.append(t)
        former = named(5, 1, "W9", 150)
        origin = face(4, "hand", 0, "W9")
        for f in range(20):
            review.step(sample(f, former, origin, *grid, play=5 if f == 0 else None))
        first = sample(20, named(5, 0, "W9", 250), named(8, 1, "W9", 150), *grid)
        weak = copy.deepcopy(first)
        weak["tiles"] = weak["tiles"][:6]
        review.align(weak, links)
        self.assertFalse(links.labels)
        review.align(first, links)
        self.assertEqual(links.labels, {5: 8, 8: 5})
        review.step(first)
        self.assertFalse(first["changes"])
        self.assertFalse(
            review._split(first["tiles"][0], sample(21, first["tiles"][0]))
        )
        row = sample(
            21, named(5, 0, "W9", 250, seen=2), named(8, 1, "W9", 150, seen=2), *grid
        )
        links.restore(row)
        review.align(row, links)
        review.step(row)
        self.assertEqual([e["id"] for e in row["changes"]], [8])
        self.assertEqual(row["changes"][0]["sibling"]["id"], 5)
        self.assertEqual([e["basis"] for e in row["changes"]], ["separate_copies"])

    def test_three_clear_projections(self):
        spots = ClearSpot()
        grid = []
        for x in (150, 250, 350):
            for y in (60, 120, 180):
                tile = named(len(grid) + 1, 2, "T3", x)
                tile["quad"] = [[a, b + y - 60] for a, b in tile["quad"]]
                grid.append(tile)
        add = named(20, 1, "B1", 200)
        add["quad"] = [[a, b + 35] for a, b in add["quad"]]
        for f in range(5):
            spots.record(sample(f, *grid))
        first = sample(5, *grid, add)
        spots.record(first)
        valid = spots.check(sample(6, *grid, add), 20)
        self.assertEqual(len(valid), 3)
        self.assertFalse(vacant(plane(sample(4, *grid[:6])), plane(first), 20))
        blocker = dict(add, id=77, code=None)
        self.assertFalse(vacant(plane(sample(4, *grid, blocker)), plane(first), 20))

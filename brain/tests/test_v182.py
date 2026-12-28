"""Checks that depend only on an observation prefix, not a game record."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_memory import evidence
from blind import PROFILES
from v182 import RiverEvidence

from brain.tests.test_v09 import face, sample


def picture(f, *cards, **options):
    row = sample(f, *cards, **options)
    row["memory"] = {
        "items": [evidence(t, row) for t in cards],
        "updates": [],
        "conflict": False,
    }
    return row


class RiverReview(unittest.TestCase):
    def test_three_distinct_copies_coexist_before_a_seat_can_be_rechecked(self):
        a = face(1, seat=0, code="W7", x=230)
        b = face(2, seat=1, code="W7", x=310)
        c = face(3, seat=0, code="W7", x=410)
        observed = dict(c, seat=2)
        review = RiverEvidence()
        review.step(picture(0, a, play=1))
        review.step(picture(1, a, b, play=2))
        review.step(picture(2, a, b, c))
        for f in [3, 4]:
            self.assertFalse(
                review.step(picture(f, a, b, observed))["memory"]["updates"]
            )
        prior = review.step(picture(5, a, b, observed))["memory"]
        self.assertEqual(prior["updates"][0]["frames"], [3, 4, 5])
        raw = picture(6, a, b, c)
        untouched = copy.deepcopy(raw)
        result = review.step(raw)["memory"]
        self.assertEqual(raw, untouched)
        self.assertEqual([t["seat"] for t in result["items"]], [0, 1, 2])
        self.assertEqual(result["items"][-1]["frame"], 5)
        self.assertEqual(result["stale"], 1)
        self.assertEqual(
            review.step(picture(7, b, c))["memory"]["items"][-1]["seat"], 0
        )
        self.assertFalse(review.distinct)
        self.assertEqual(prior["items"][-1]["seat"], 2)

    def test_real_drops_and_the_other_copy_are_not_suppressed_by_size(self):
        a = face(1, seat=2, x=300)
        b = face(2, seat=2, x=345)
        edge = face(3, seat=2, x=56)
        edge["quad"] = [[45, 20], [68, 20], [68, 44], [45, 44]]
        review = RiverEvidence()
        review.step(picture(0, a, play=1))
        review.step(picture(1, a, b, play=2))
        source = picture(2, a, b, edge)
        result = review.step(source)["memory"]
        self.assertEqual([t["id"] for t in result["items"]], [1, 2])
        self.assertEqual(result["updates"][0]["origin"]["id"], 3)
        self.assertEqual(len(source["memory"]["items"]), 3)
        self.assertFalse(review.step(dict(source, duplicate=True))["memory"]["updates"])
        landed = review.step(picture(3, a, b, edge, play=3))["memory"]
        self.assertEqual(len(landed["items"]), 3)
        self.assertFalse(review.outliers)

    def test_reset_does_not_preserve_any_discard_or_candidate(self):
        review = RiverEvidence()
        review.step(picture(0, face(9), play=9))
        review.step(picture(1, reset=True))
        self.assertFalse(review.reported)
        self.assertFalse(review.first_seat)
        self.assertIsNone(review.last_play)
        self.assertTrue(set(PROFILES["v18"][1]) < set(PROFILES["v182"][1]))

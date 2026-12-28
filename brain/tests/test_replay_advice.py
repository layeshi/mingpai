"""Public loopback payload to the compiled decision engine, without a wall or result."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from lesson import compare


def position():
    return {
        "rule": "cs-v1",
        "missing": "",
        "hand": [
            "W1",
            "W2",
            "W3",
            "W4",
            "W5",
            "W6",
            "B1",
            "B2",
            "B3",
            "T6",
            "T7",
            "T8",
            "W5",
            "T9",
        ],
        "rivers": [[], ["W5"], [], []],
        "melds": [[], [], [], []],
    }


class Lesson(unittest.TestCase):
    def test_compare_without_actual_play(self):
        p = position()
        r = compare(p)
        self.assertEqual(set(p["hand"]), {v["code"] for v in r["choices"]})
        self.assertIn(r["best"], p["hand"])
        actual = next(v for v in r["choices"] if v["code"] == "T9")
        self.assertEqual(actual["distance"], 0)
        self.assertEqual(actual["draws"]["W5"], 1)
        p["rivers"][1].append("W5")
        again = next(v for v in compare(p)["choices"] if v["code"] == "T9")
        self.assertNotIn("W5", again["draws"])

    def test_sichuan_missing_suit_filters_every_candidate(self):
        p = dict(position(), rule="sc-v1", missing="T")
        self.assertEqual(
            {x["code"] for x in compare(p)["choices"]}, {"T6", "T7", "T8", "T9"}
        )
        p["missing"] = ""
        with self.assertRaises(ValueError):
            compare(p)

    def test_rule_and_visibility_bounds(self):
        p = dict(position(), rule="cs-v2")
        p["melds"][0] = [p["hand"][:3]]
        p["hand"] = p["hand"][3:]
        self.assertEqual(compare(p)["rule"], "cs-v2")
        for bad in [
            dict(p, wall=[]),
            dict(p, actual="W4"),
            dict(p, rule="sc-v1", missing="B"),
            dict(p, hand=p["hand"] + ["B2"]),
            dict(p, rivers=[["W5", "W5", "W5"], [], [], []]),
            dict(p, melds=[[["W8", "W9", "B1"]], [], [], []]),
            dict(p, missing="W"),
            dict(p, hand=["F1"] + p["hand"][1:]),
        ]:
            with self.assertRaises(ValueError):
                compare(bad)

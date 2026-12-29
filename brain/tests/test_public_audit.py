"""Regression gates for the paired event and decision audit."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from public_audit import paired, event_windows, classify


class PublicAuditTest(unittest.TestCase):
    def test_two_calls_one_discard(self):
        events = [
            {"action": "PENG", "seat": 2, "end": 1.05, "tiles": [4, 5, 6]},
            {"action": "CHI", "seat": 3, "end": 1.8, "tiles": [7, 8, 9]},
            {"action": "PENG", "seat": 2, "end": 4.9, "tiles": [10, 11, 12]},
        ]
        windows = event_windows(events, 0, [20])
        self.assertEqual([(x["start"], x["stop"]) for x in windows], [(6, 20), (9, 20)])
        self.assertEqual(len({x["index"] for x in windows}), 2)

    def test_cannot_pool_duplicated_turns_or_remove_denominator(self):
        old = {(1, 20): False, (1, 40): False, (2, 10): True, (3, 10): False}
        new = {k: True for k in old}
        self.assertEqual(paired(old, new)["without_best"], 1)
        self.assertEqual(paired(old, new)["gained_games"], 2)
        with self.assertRaises(ValueError):
            paired(old, {(1, 20): True})

    def test_misses_and_late_are_separate(self):
        self.assertEqual(classify(dict(ok=False, status="未定位")), "未定位")
        self.assertEqual(classify(dict(ok=False, status="时点过晚")), "时点过晚")
        self.assertEqual(
            classify(dict(ok=False, status="局面与时点吻合")), "吻合仍暂停"
        )

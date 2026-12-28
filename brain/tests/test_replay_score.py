"""Offline acceptance uses every actual play, even if a decision is unavailable."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from replay_score import decisions, match_plays


class Sample(unittest.TestCase):
    def test_strict_pre_action_boundary_and_one_to_one_matching(self):
        actions = [
            {"action": "DRAW", "seat": 2, "time": 0, "end": 0.4},
            {"action": "PLAY", "seat": 2, "time": 2.0, "end": 2.7, "code": "W3"},
            {"action": "DRAW", "seat": 2, "time": 5, "end": 6.1},
            {"action": "PLAY", "seat": 2, "time": 6.21, "end": 7, "code": "T2"},
        ]
        turns = decisions(actions, 2, 5)
        self.assertEqual([(t["anchor"], t["frame"]) for t in turns], [(5, 9), (31, 31)])
        entries = [
            {"ms": 2700, "code": "W3"},
            {"ms": 2800, "code": "W3"},
            {"ms": 7000, "code": "W1"},
        ]
        matches = match_plays(turns, entries)
        self.assertEqual(matches, {9: 0})

    def test_wrong_timing_and_wrong_visible_state_do_not_pass(self):
        from collections import Counter

        from replay_score import assess_lesson

        hand = [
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
        ]
        view = {
            "rule": "cs-v1",
            "missing": "",
            "hand": hand,
            "rivers": [[], [], [], []],
            "melds": [[], [], [], []],
        }
        entry = {
            "frame": 16,
            "basis": "observed",
            "code": "T9",
            "candidates": {"": {"frame": 8, "view": view, "blocked": ""}},
        }
        actual = Counter(("hand", 0, c) for c in hand)
        good = assess_lesson(entry, {"frame": 9}, actual, "")
        self.assertEqual(good["wrong"], 0)
        self.assertEqual(good["actual_distance"], 0)
        self.assertIn("best_unseen", good)
        self.assertEqual(assess_lesson(entry, {"frame": 7}, actual, "")["wrong"], 1)
        actual["river", 1, "B9"] += 1
        self.assertEqual(assess_lesson(entry, {"frame": 9}, actual, "")["wrong"], 1)
        self.assertEqual(assess_lesson(entry, None, None, "")["wrong"], 1)

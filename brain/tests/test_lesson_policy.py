"""Keep the narrow B10 contract until a versioned view is verifiable."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from lesson import compare
from lesson_policy import eligibility
from brain.tests.test_replay_advice import position


class PolicyBoundary(unittest.TestCase):
    def test_rules_and_missing_evidence(self):
        self.assertTrue(eligibility("cs-v2", "B10")["enabled"])
        self.assertEqual(eligibility("cs-v1", "CS2")["reason"], "rule")
        self.assertEqual(eligibility("cs-v2", "B15")["reason"], "rule")
        self.assertIn("dealer", eligibility("cs-v2", "CS2")["missing"])
        self.assertIn("retired", eligibility("sc-v1", "B15")["missing"])
        self.assertFalse(eligibility("sc-v1", "B15")["enabled"])
        self.assertFalse(eligibility("cs-v2", "CS2")["enabled"])

    def test_disallowed_policy_cannot_fall_through_to_b10(self):
        for k, v in (
            ("policy", "CS2"),
            ("policy", "B15"),
            ("wall", []),
            ("actual", "W3"),
            ("retired", [False] * 4),
        ):
            with self.assertRaises(ValueError):
                compare({**position(), "rule": "cs-v2", k: v})

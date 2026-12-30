"""Offline B10 disagreement, truth isolation and frozen V21 regression tests."""

import gzip
import json
import unittest
from copy import deepcopy
from unittest.mock import Mock

from brain.tests.test_replay_advice import position
from brain.vision.tiles import decision_sensitivity as ds


def added(view, tile):
    candidate = deepcopy(view)
    candidate["rivers"][1].append(tile)
    return candidate


class Sensitivity(unittest.TestCase):
    def test_nonbest_choice_alone_can_break_exact_agreement(self):
        v = position()
        result = ds.classify([v, added(v, "B2")], True)
        self.assertEqual(result["tier"], "tier2_best_only")
        self.assertEqual(result["max_draw_delta"], 1)
        self.assertEqual(set(result["draw_bands"]), {"B2"})
        self.assertNotIn(result["best"], result["draw_bands"])
        audit = ds.audit_agreement(result, v, "B2")
        self.assertEqual(audit["candidate_actual_is_best"], [False, False])
        self.assertTrue(audit["actual_conclusion_agrees"])
        self.assertFalse(audit["true_details_match_all"])
        self.assertTrue(audit["true_draws_within_bands"])

    def test_equal_totals_different_draw_faces_and_shanten(self):
        one = {"best": "T1", "choices": [{"code": "T1", "distance": 0, "draws": {"W1": 2}}]}
        other = deepcopy(one)
        other["choices"][0]["draws"] = {"B1": 2}
        result = ds.compare_outputs([one, other])
        self.assertEqual(result["tier"], ds.BEST)
        self.assertEqual(result["max_draw_delta"], 0)
        self.assertEqual(result["max_per_tile_delta"], 2)
        other["choices"][0]["distance"] += 1
        self.assertEqual(ds.compare_outputs([one, other])["tier"], ds.UNKNOWN)

    def test_missing_true_branch_does_not_mean_the_output_changed(self):
        v = position()
        other = ds.alter_river(v, 1, "W5", 2)
        truth = ds.alter_river(v, 1, "W5", 3)
        result = ds.classify([v, other], True)
        audit = ds.audit_agreement(result, truth, "T9")
        self.assertFalse(audit["true_state_covered"])
        self.assertFalse(audit["tier1_false_agreement"])
        row = dict(result, audit=audit, strict_ok=False, timely_blocked=True)
        summary = ds.summarize_a([row])
        self.assertEqual(summary["missing_true_branch"], 1)
        self.assertEqual(summary["potential_tier1_gain"], 0)
        self.assertIsNone(summary["tier2_false_best_agreement_rate"])

    def test_missing_true_branch_can_falsify_either_tier(self):
        v = position()
        exact = ds.classify([v, ds.alter_river(v, 1, "W5", 0)], True)
        audit = ds.audit_agreement(exact, added(v, "W1"), "T9")
        self.assertTrue(audit["true_best_agrees"])
        self.assertTrue(audit["tier1_false_agreement"])
        best = ds.classify([v, added(v, "B2")], True)
        wrong = ds.audit_agreement(best, added(v, "W5"), "T6")
        self.assertTrue(wrong["tier2_false_best_agreement"])
        self.assertFalse(wrong["actual_conclusion_agrees"])
        self.assertFalse(wrong["true_state_covered"])
        self.assertEqual(ds.classify([v, added(v, "W5")], True)["tier"], "best_changed")

    def test_ambiguous_hand_incomplete_search_and_timeout(self):
        v = position()
        other = deepcopy(v)
        other["hand"][0] = "W7"
        untouched = Mock()
        for batch, complete in (([v, other], True), ([], True), ([v], False)):
            self.assertEqual(ds.classify(batch, complete, untouched)["tier"], ds.UNKNOWN)
        untouched.assert_not_called()
        for error in (ValueError(), RuntimeError(), TimeoutError()):
            compare = Mock(side_effect=[ds.compare(v), error])
            self.assertEqual(ds.classify([v, v], True, compare)["tier"], ds.UNKNOWN)
        self.assertEqual(ds.compare_outputs([{"best": "", "choices": []}])["tier"], ds.UNKNOWN)

    def test_only_one_legal_choice_still_checks_details(self):
        v = dict(position(), rule="sc-v1", missing="T")
        v["hand"][9:12] = ["B4", "B5", "B6"]
        result = ds.classify([v, added(v, "W5")], True)
        self.assertEqual(result["legal"], ["T9"])
        self.assertEqual(result["tier"], ds.BEST)
        self.assertEqual(result["draw_bands"]["T9"]["draws"]["W5"], [0, 1])

    def test_legal_change_and_priority_independent_of_input_order(self):
        a = ds.compare(position())
        b = deepcopy(a)
        b["choices"].remove(next(c for c in b["choices"] if c["code"] != b["best"]))
        self.assertEqual(ds.compare_outputs([a, b])["tier"], "legal_changed")
        a["choices"].reverse()
        self.assertEqual(ds.compare_outputs([a, ds.compare(position())])["tier"], ds.EXACT)
        rows = [
            {"tier": t, "seed": 2, "frame": i, "evidence": {"kind": "seat"}}
            for i, t in enumerate([ds.BEST, ds.UNKNOWN, ds.EXACT, "legal_changed", "best_changed"])
        ]
        self.assertEqual([x["frame"] for x in ds.priority(rows)], [4, 3, 0, 2])

    def test_single_tile_sweep_is_separate_and_does_not_mutate_view(self):
        v = position()
        result = ds.sweep(v)
        self.assertEqual(v, position())
        self.assertEqual(result["valid"] + len(result["rejected"]), 27)
        self.assertEqual(result["changed"]["W5"], "W1")
        self.assertEqual(result["variants"]["B2"]["tier"], ds.BEST)
        self.assertEqual(result["variants"]["W9"]["tier"], ds.EXACT)


@unittest.skipUnless((ds.CACHE / "sealed").is_dir(), "requires the opened V21 cache")
class FrozenHoldout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(ds.ARCHIVE / "games.json.gz") as stream:
            game = next(g for g in json.load(stream) if g["seed"] == 3690766)
        folder = ds.CACHE / "sealed" / game["clip"]
        with gzip.open(folder / "candidate.json.gz") as stream:
            cls.plays = json.load(stream)["plays"]
        cls.tracks = folder / "candidate.tracks.gz"
        cls.first = next(
            p["candidates"]["T"] for p in cls.plays if p["candidates"]["T"].get("frame") == 451
        )
        with gzip.open(cls.tracks) as stream:
            cls.prefix = [json.loads(next(stream)) for _ in range(452)]

    def test_3690766_all_four_seats_all_six_turns(self):
        projected = ds.observe(self.plays, self.tracks, "sc-v1", "T")
        self.assertEqual(len(projected), 6)
        for result in projected.values():
            self.assertEqual(result["tier"], ds.EXACT)
            self.assertEqual(len(result["branches"]), 2)
            self.assertEqual(result["evidence"]["tile"], "T1")
            v = result["branches"][0]["view"]
            outputs = [ds.compare(ds.alter_river(v, 0, "T1", seat)) for seat in range(4)]
            self.assertTrue(all(o == outputs[0] for o in outputs))

    def test_prefix_and_alternate_future(self):
        fixed = ds.diagnose(self.first, self.prefix, "sc-v1", "T")
        self.assertEqual(fixed["tier"], ds.EXACT)
        self.assertLess(max(fixed["evidence"]["seat_first_read"].values()), 451)
        alternate = self.prefix + [{"frame": 452, "memory": None}]
        self.assertEqual(fixed, ds.diagnose(self.first, alternate, "sc-v1", "T"))
        # No later memory change can substitute for a missing second observation.
        stripped = list(self.prefix)
        for i in range(416, 436):
            stripped[i] = dict(
                stripped[i],
                tiles=[t for t in stripped[i]["tiles"] if not (t["id"] == 618 and t["seat"] == 2)],
            )
        self.assertEqual(ds.diagnose(self.first, stripped, "sc-v1", "T")["tier"], ds.UNKNOWN)

    def test_open_gap_unknown_exit_hand_and_phase_override_closed_seats(self):
        gap = {"start": 15, "frame": 190, "reason": "弃牌间隔较长，核对是否漏记吃碰杠"}
        cases = [
            dict(self.first, gaps=self.first["gaps"] + [gap]),
            dict(self.first, active=[0, 1, 2, 3]),
            dict(self.first, pending=[["gap", 139, "从中途开始，之前的动作未记录"]]),
            dict(self.first, blocked="未知锁牌"),
        ]
        for snapshot in cases:
            self.assertEqual(ds.diagnose(snapshot, self.prefix, "sc-v1", "T")["tier"], ds.UNKNOWN)
        for change in ({"hand_pending": True}, {"turn": {"state": "observing"}}):
            last = dict(self.prefix[-1], memory=dict(self.prefix[-1]["memory"], **change))
            result = ds.diagnose(self.first, self.prefix[:-1] + [last], "sc-v1", "T")
            self.assertEqual(result["tier"], ds.UNKNOWN)

    def test_sidecar_on_off_identical_automatic_and_paused_outputs(self):
        def mainline(plays):
            return [
                (p["frame"], d["blocked"], ds.compare(d["view"]) if d.get("view") else None)
                for p in plays
                for d in [p["candidates"]["T"]]
            ]

        plays = deepcopy(self.plays)
        baseline = mainline(plays)
        self.assertTrue(any(blocked for _, blocked, _ in baseline))
        self.assertTrue(any(out for _, _, out in baseline))
        results = ds.observe(plays, self.tracks, "sc-v1", "T")
        self.assertTrue(results)
        self.assertEqual(mainline(plays), baseline)
        self.assertEqual(plays, self.plays)

    def test_group_a_audit_and_sweep(self):
        data = ds.run()
        a, b = data["regime_a"], data["regime_b"]
        s = a["summary"]
        self.assertEqual((s["hands"], s["strict_ok"], s["timely_blocked"]), (81, 26, 36))
        self.assertEqual((s["bounded"], s["multi_view"], s[ds.UNKNOWN]), (10, 8, 45))
        self.assertEqual((s["true_state_covered"], s["true_draws_within_bands"]), (10, 10))
        self.assertEqual((s["tier1_false_agreement"], s["tier2_false_best_agreement"]), (0, 0))
        self.assertEqual((s["potential_tier1_gain"], s["potential_tier2_gain"]), (8, 2))
        self.assertEqual(s["strict_overlap"], 0)
        self.assertEqual(data["strict_gain"], 0)
        for row in a["rows"]:
            if row["tier"] in (ds.EXACT, ds.BEST):
                self.assertTrue(row["audit"]["actual_conclusion_agrees"])
                self.assertTrue(row["audit"]["true_details_match_branches"])
            if row["tier"] == ds.BEST:
                self.assertEqual(row["max_draw_delta"], 1)
                self.assertFalse(row["audit"]["true_details_match_all"])
            if row["seed"] == 3520337 and row["frame"] == 339:
                self.assertEqual(
                    [x["view"]["rivers"][2].count("W3") for x in row["branches"]], [2, 1]
                )
            if row["seed"] == 3570908 and row["timely_blocked"]:
                self.assertEqual(row["tier"], ds.UNKNOWN)
        self.assertEqual([r["tier"] for r in a["review_queue"]], [ds.BEST] * 2 + [ds.EXACT] * 8)
        counts = b["summary"]
        self.assertEqual((counts["valid"], counts["rejected"]), (482, 4))
        self.assertEqual((counts["best_invariant_hands"], counts["best_changed_variants"]), (14, 7))
        self.assertEqual(counts["original_best_draws_changed_hands"], 18)
        self.assertEqual(sum(counts["variant_tiers"].values()), 482)

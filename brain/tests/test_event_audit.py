"""V22.1 offline scoring boundaries and compact observation pairs."""

import gzip
import json
import unittest
from collections import Counter
from copy import deepcopy

from brain.vision.tiles import event_audit as audit


def turn(frame, ok=False, *, segment=1, pending=(), gaps=(), status=audit.MATCH):
    return {
        "frame": frame,
        "segment": segment,
        "source": frame - 1,
        "reported": frame + 3,
        "pending": pending,
        "gaps": gaps,
        "status": status,
        "ok": ok,
        "wrong": False,
        "unsafe": False,
        "blocked": "" if ok else "暂停",
    }


def game(wall, *turns):
    return {
        "wall": wall,
        "seed": 1,
        "cohort": "A",
        "group": "regular",
        "rule": "cs-v1",
        "viewer": 0,
        "clip": wall,
        "branch": "candidate",
        "turns": list(turns),
        "wrong_extra": 0,
        "changed": [],
        "extras": 0,
        "corrections": [],
    }


class NaturalAudit(unittest.TestCase):
    def test_archives(self):
        games = audit.load_baseline()
        report = audit.baseline_report(games)
        self.assertEqual(len({g["wall"] for g in games}), 170)
        self.assertEqual(len({(g["wall"], t["frame"]) for g in games for t in g["turns"]}), 796)
        for cohort, expected in {
            "A": (16, 81, 26, 4, 20, 9, 16, 0, 10, 10),
            "B": (16, 72, 33, 4, 21, 17, 14, 0, 14, 12),
            "C": (96, 453, 248, 34, 149, 76, 56, 0, 49, 49),
            "totals": (128, 606, 307, 42, 190, 102, 86, 0, 73, 71),
        }.items():
            part = report["groups"][cohort] if cohort != "totals" else report["totals"]
            reg, stress = part["regular"], part["stress"]
            p = reg["paused_followups"]
            self.assertEqual(
                (
                    reg["games"],
                    reg["turns"],
                    reg["auto_ok"],
                    stress["games"],
                    stress["turns"],
                    stress["auto_ok"],
                    p["pairs"],
                    p["next_turn_recovered"],
                    p["timely"],
                    p["same_issue"],
                ),
                expected,
            )
        self.assertEqual(p["games"], 35)
        self.assertEqual(p["no_followup_opportunity"], 30)
        self.assertEqual(reg["recovery_after_v21_first_issue"]["anchors"], 73)
        recovery = reg["recovery_after_v21_first_issue"]
        self.assertEqual(recovery["distances"], {1: 6, 2: 1})
        self.assertEqual(
            (recovery["never_recovered"], recovery["no_followup_opportunity"]), (41, 25)
        )
        self.assertEqual(reg["first_gap_counts"]["吻合仍暂停"], 116)
        for s in (reg, stress):
            self.assertFalse(s["lost_v21_turns"])
            self.assertEqual(s["wrong_or_late"] + s["unpaused_public_error"], 0)
            self.assertIsNone(s["prefix_invariance_check"])

    def test_two_issues_one_turn_and_repeated_keys(self):
        pending = ["x", 2, "待核对"]
        gap = {"start": 3, "frame": 4, "expected": 2, "reason": "间隔"}
        old = game(
            "a",
            turn(10, pending=[pending, pending], gaps=[gap]),
            turn(20, pending=[pending]),
            turn(30, True),
        )
        rows = audit.audit_turns(old)
        self.assertEqual(len(rows[0]["pending_keys"]), 1)
        self.assertEqual(len(rows[0]["gap_keys"]), 1)
        self.assertEqual(rows[0]["recovery_distance"], 2)
        self.assertEqual([r["first_issue"] for r in rows], [True, False, False])
        self.assertFalse(rows[1]["new_issue_keys"])
        result = audit.compare([old], [game("a", turn(10, True), *old["turns"][1:])])
        self.assertEqual(result["delta_vs_v21"], 1)
        self.assertEqual(result["turns"], 3)
        self.assertEqual(result["recovery_after_v21_first_issue"]["avoided"], 1)
        self.assertEqual(result["recovery_after_own_first_issue"]["next_turn_recovered"], 1)
        self.assertEqual(result["by_wall"]["a"]["v21_first_issue"], 10)
        self.assertEqual(result["by_wall"]["a"]["first_issue"], 20)

    def test_segment_and_expected_seat_belong_to_key(self):
        gap = {"start": 2, "frame": 3, "expected": 2, "reason": "间隔"}
        args = {"pending": [["same", 2, "来源"]], "gaps": [gap]}
        g = game(
            "a",
            turn(10, **args),
            turn(20, segment=2, **args),
            turn(30, segment=2, gaps=[dict(gap, expected=1)]),
        )
        p = audit.compare([g], [g])["paused_followups"]
        self.assertEqual((p["pairs"], p["same_issue"]), (2, 0))
        self.assertEqual(len(audit.audit_turns(g)[1]["new_issue_keys"]), 2)

    def test_no_followup_and_partial_windows(self):
        a = game("a", turn(10, status="无候选"), turn(20, status="局面不符"))
        b = game("b", turn(10), turn(20))
        c = game("c", turn(10), turn(20), turn(30), turn(40), turn(50, True))
        s = audit.compare([a, b, c], [c, b, a])["recovery_after_v21_first_issue"]
        self.assertEqual(s["anchors"], 3)
        self.assertEqual(s["no_followup_opportunity"], 1)
        self.assertEqual(s["never_recovered"], 1)
        self.assertEqual(s["within_3_recovered"], 0)
        self.assertEqual(s["insufficient_3"], 2)
        self.assertIsNone(audit.audit_turns(a)[-1]["recovery_distance"])
        self.assertFalse(audit.audit_turns(a)[-1]["never_recovered"])

    def test_per_wall_delta_and_fixed_anchor(self):
        old = [
            game("a", turn(10), turn(20), turn(30)),
            game("b", turn(10)),
            game("c", turn(10, True)),
            game("d", turn(10)),
        ]
        new = [
            game("a", turn(10), turn(20, True), turn(30, True)),
            game("b", turn(10, True)),
            game("c", turn(10)),
            game("d", turn(10, True)),
        ]
        s = audit.compare(old, new)
        self.assertEqual(
            (s["auto_ok"], s["delta_vs_v21"], s["helped_games"], s["drop_best_game_delta"]),
            (4, 3, 3, 1),
        )
        self.assertEqual(s["lost_v21_turns"], [["c", 10]])
        self.assertEqual(s["recovery_after_v21_first_issue"]["next_turn_recovered"], 1)
        self.assertEqual(audit.compare(old[2:3], new[2:3])["drop_best_game_delta"], -1)
        for bad in (
            new[:-1],
            new + [new[0]],
            [game("a", turn(10), turn(10)), *new[1:]],
            [dict(new[0], rule="sc-v1"), *new[1:]],
            [game("a", turn(10), turn(20), turn(31)), *new[1:]],
        ):
            with self.assertRaises(ValueError):
                audit.compare(old, bad)

    def test_safety_and_prefix(self):
        full = [{"frame": i, "input_sha256": str(i), "emitted": [i]} for i in range(4)]
        alt = deepcopy(full)
        alt[3]["input_sha256"] = "other"
        check = audit.prefix_invariance_check
        self.assertTrue(check(full, full[:3], alt))
        self.assertIsNone(check(full, [], alt))
        self.assertIsNone(check(full, full[:3], full))
        self.assertFalse(check(full, [dict(full[0], emitted=[])], alt))
        alt[1]["emitted"] = []
        self.assertFalse(check(full, full[:3], alt))
        g = game("a", turn(10, status="时点过晚"), turn(20, status="局面不符"))
        candidate = deepcopy(g)
        candidate["turns"][1].update(unsafe=True, wrong=True)
        candidate.update(
            wrong_extra=1,
            corrections=[{"correct": False}, {"correct": True}],
            prefix_checks=[True, False],
        )
        s = audit.compare([g], [candidate])
        self.assertEqual(s["wrong_or_late"], 2)  # blocked late evidence is not a release
        self.assertEqual(s["unpaused_public_error"], 1)
        self.assertEqual(s["false_correction"], 1)
        self.assertFalse(s["prefix_invariance_check"])
        with self.assertRaises(ValueError):
            audit.compare([dict(g, input_sha256="a")], [dict(candidate, input_sha256="b")])

    def test_no_passing_grade_without_evidence(self):
        g = game("a", turn(10, True))
        with self.assertRaises(ValueError):
            audit.compare([g], [game("a", dict(turn(10, True), source=11))])
        with self.assertRaises(ValueError):
            audit.compare([g], [game("a", dict(turn(10, True), reported=None))])
        self.assertIsNone(
            audit.compare([g], [dict(g, prefix_checks=[True, None])])["prefix_invariance_check"]
        )
        self.assertIsNone(
            audit.input_receipt(
                audit.ROOT / "absent-video",
                audit.ROOT / "absent-tracks",
                audit.ROOT / "absent-receipt",
                "v19",
            )["verified"]
        )


class CompactPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not audit.SEALED.is_dir():
            raise unittest.SkipTest("需要本机 V21 封存观测")
        cls.games = audit.load_baseline()
        cls.pairs = audit.fault_pairs(cls.games)

    def test_pairs_are_original_public_observations(self):
        audit.verify_controls(self.pairs, self.games)
        walls = {g["wall"]: g["clip"] for g in self.games if g["cohort"] == "A"}
        self.assertEqual(
            Counter(p["answer"]["kind"] for p in self.pairs),
            Counter(
                {
                    "seat_swap": 3,
                    "retained_discard": 3,
                    "missed_pack": 3,
                    "track_switch": 3,
                    "occluded": 3,
                    "clean": 3,
                }
            ),
        )
        self.assertEqual(len({p["answer"]["wall"] for p in self.pairs}), 18)
        for p in self.pairs:
            a = p["answer"]
            self.assertEqual(walls[a["wall"]], a["clip"])
            original = p["control"]
            with gzip.open(audit.SEALED / a["clip"] / "candidate.tracks.gz") as f:
                snapshots = [
                    audit.public_snapshot(json.loads(line))
                    for n, line in enumerate(f)
                    if n in {r["frame"] for r in original}
                ]
            self.assertEqual(snapshots, original)
            self.assertEqual(len(original), 3)
            self.assertEqual(p["variant"][0], original[0])
            self.assertEqual(
                a["expected"],
                {"occluded": "unknown", "clean": "unchanged"}.get(a["kind"], "repair"),
            )

    def test_single_change_and_runtime_boundary(self):
        for p in self.pairs:
            kind = p["answer"]["kind"]
            original, altered = p["control"], deepcopy(p["variant"])
            seen = []
            audit.replay_fixture(altered, seen.append)
            self.assertEqual(seen, altered)
            for row in seen:
                self.assertEqual(set(row), {"frame", "t_ms", "segment", "memory"})
                if row["memory"] is not None:
                    self.assertEqual(set(row["memory"]), {"items", "packs"})
                    for obj in row["memory"]["items"] + row["memory"]["packs"]:
                        self.assertLessEqual(obj["frame"], row["frame"])
            at = 2 if kind == "track_switch" else 1
            before = original[at]["memory"]
            after = altered[at]["memory"]
            if kind == "occluded":
                self.assertTrue(all(x["memory"] is None for x in altered[1:]))
                continue
            if kind in ("seat_swap", "track_switch"):
                key = "seat" if kind == "seat_swap" else "id"
                (i,) = [j for j, t in enumerate(after["items"]) if t != before["items"][j]]
                self.assertNotEqual(after["items"][i][key], before["items"][i][key])
                after["items"][i][key] = before["items"][i][key]
            elif kind == "retained_discard":
                extra = after["items"].pop()
                self.assertIn(extra, original[0]["memory"]["items"])
                self.assertNotIn(extra["id"], [t["id"] for t in before["items"]])
            elif kind == "missed_pack":
                self.assertEqual(len(before["packs"]), len(after["packs"]) + 1)
                after["packs"] = before["packs"]
            self.assertEqual(altered, original)

    def test_reject_future_and_metadata(self):
        for field in ("answer", "kind", "wall", "question_id", "frame"):
            rows = deepcopy(self.pairs[0]["control"])
            rows[0]["memory"]["items"][0][field] = rows[-1]["frame"]
            seen = []
            with self.assertRaises(ValueError):
                audit.replay_fixture(rows, seen.append)
            self.assertFalse(seen)
        rows = deepcopy(self.pairs[0]["control"])
        rows[0]["memory"]["packs"][0]["ids"][0] = {"answer": "hidden"}
        with self.assertRaises(ValueError):
            audit.replay_fixture(rows, seen.append)
        self.assertFalse(seen)

    def test_repair_detection_and_recovery_are_separate(self):
        cases = {p["answer"]["kind"]: p for p in self.pairs}
        for kind in ("seat_swap", "occluded", "clean"):
            p = cases[kind]
            start, target, last = p["control"]
            # Even an oracle match cannot authorize a correction under occlusion.
            revision = (last["frame"], target["frame"], target["memory"])
            outcome = audit.grade_fixture(p, "variant", [revision], detected_at=target["frame"])
            self.assertEqual(outcome["false_correction"], int(kind != "seat_swap"))
            self.assertEqual(
                outcome["first_repair"], last["frame"] if kind == "seat_swap" else None
            )
            self.assertIsNone(outcome["first_auto_ok"])
            self.assertEqual(audit.grade_fixture(p, "control", [revision])["false_correction"], 1)
            if kind == "seat_swap":
                later = last["frame"] + 2
                recovered = audit.grade_fixture(
                    p,
                    "variant",
                    [revision],
                    scored_turns=[turn(target["frame"], True), turn(later, True)],
                )
                self.assertEqual(recovered["first_auto_ok"], later)
                wrong = (last["frame"], target["frame"], start["memory"])
                self.assertEqual(audit.grade_fixture(p, "variant", [wrong])["false_correction"], 1)
            if kind == "occluded":
                result = audit.grade_fixture(p, "variant", [], unknown=True)
                self.assertTrue(result["unknown"])
                self.assertEqual(result["false_correction"], 0)

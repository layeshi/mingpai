"""Holdout admission must be based on automatic paired measurements only."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from public_rounds import reserve, admission, check_selection, GROUPS


class PublicEvidence(unittest.TestCase):
    def test_selection(self):
        self.assertGreaterEqual(len(reserve()), 306)
        rows = [
            dict(group=g, slot=i, wall=f"wall-{g}-{i}", clip=f"clip-{g}-{i}")
            for g, _, slots in GROUPS
            for i in slots
        ]
        check_selection(rows, set())
        for altered in (
            rows[:-1],
            rows[:-1] + [rows[0]],
            rows[:2] + rows[3:] + rows[2:3],
        ):
            with self.assertRaises(ValueError):
                check_selection(altered, set())
        with self.assertRaises(ValueError):
            check_selection(rows, {rows[0]["wall"]})

    def test_no_substitution_for_automatic_recovery(self):
        def cohort(n):
            return dict(
                source=dict(
                    plays=n,
                    valid=33,
                    wrong=0,
                    unsafe=0,
                    changed_after_report=0,
                    paired=dict(gained_games=3, without_best=2, lost=[]),
                    unverified=[],
                ),
                conflict=0,
                seats={"1": {"formed": 9}, "2": {"formed": 6}, "3": {"formed": 4}},
            )

        recent = dict(regular=cohort(72), stress=cohort(21), history=False)
        historical = dict(regular=cohort(453), stress=cohort(149), history=True)
        self.assertEqual(admission(recent, historical), [])
        for field, value in (
            ("valid", 29),
            ("unsafe", 1),
            ("wrong", 1),
            ("changed_after_report", 1),
            ("unverified", [4]),
        ):
            altered = copy.deepcopy(recent)
            altered["regular"]["source"][field] = value
            altered["regular"]["impact2"] = {"valid": 72}
            self.assertTrue(admission(altered, historical))
        for field, value in (("gained_games", 2), ("without_best", 0)):
            altered = copy.deepcopy(recent)
            altered["regular"]["source"]["paired"][field] = value
            self.assertTrue(admission(altered, historical))
        for k in ("lost_real", "added_extra"):
            altered = copy.deepcopy(historical)
            altered["regular"]["positions"] = {k: 1}
            self.assertTrue(admission(recent, altered))
        recent["regular"]["seats"]["3"]["formed"] = 3
        recent["regular"]["conflict"] = 1
        self.assertGreaterEqual(len(admission(recent, historical)), 2)

    def test_reject_mixed_inputs_and_missing_output(self):
        from public_blind import check_receipts

        def receipt(i):
            return {
                "clip": str(i),
                "input": "input" + str(i),
                "freeze": "sealed",
                "predictions": {
                    "control": "c" + str(i),
                    "candidate": "v" + str(i),
                    "secondary": "b" + str(i),
                },
            }

        items = [receipt(i) for i in range(20)]
        check_receipts(items, "sealed")
        for bad in (
            items[:19],
            items[:19] + [items[0]],
            items[:19] + [{**items[-1], "freeze": "other"}],
            items[:19] + [{**items[-1], "predictions": {}}],
        ):
            with self.assertRaises(ValueError):
                check_receipts(bad, "sealed")

    def test_report_matches_automatic_and_manual_denominators(self):
        import gzip
        import json
        from blind import digest
        from public_audit import summary, read, ROOT
        from public_observer import ENABLED

        base = ROOT / "brain/evidence/vision-public"
        report = read(base / "ablation.json")
        self.assertEqual(sorted(ENABLED), report["enabled"])
        for filename, expected in read(base / "files.json").items():
            self.assertEqual(digest(base / filename), expected, filename)
        for name, n in (("recent", 20), ("history", 130)):
            with gzip.open(base / (name + ".json.gz")) as f:
                games = json.load(f)
            self.assertEqual(len(games), n)
            self.assertEqual(len({g["wall"] for g in games}), n)
            assisted = read(base / (name + "-assisted.json"))
            for group in ("regular", "stress"):
                s = summary([g for g in games if g["group"] == group])
                expected = report[report["chosen"] if name == "recent" else name][group]
                self.assertEqual(json.loads(json.dumps(s)), expected)
                actual = s["source"]
                self.assertEqual(assisted[group]["auto"]["valid"], actual["valid"])
                for mode in ("time1", "impact1", "time2", "impact2"):
                    outcome = assisted[group][mode]
                    self.assertEqual(outcome["plays"], actual["plays"])
                    self.assertLessEqual(
                        outcome["attempts"], int(mode[-1]) * actual["games"]
                    )
                    self.assertEqual(
                        outcome["valid"],
                        actual["valid"] + len(outcome["added"]) - len(outcome["lost"]),
                    )

    def test_native_short_clips_are_not_independent_games(self):
        import gzip
        import json
        from public_audit import ROOT

        with gzip.open(ROOT / "brain/evidence/vision-public/adaptive.json.gz") as f:
            result = json.load(f)
        self.assertEqual(result["metadata"]["unique_walls"], 1)
        self.assertEqual(result["metadata"]["unique_draw_actions"], 2)
        self.assertEqual(len(result["clips"]), 15)
        for clip in result["clips"]:
            a, b, c = [
                set(clip["modes"][key]["sampled_indices"])
                for key in ("fixed_5", "adaptive_5_15", "fixed_15")
            ]
            self.assertTrue(a <= b <= c)

    def test_paired_diagnostics_and_deadlines(self):
        import gzip
        import json
        from public_evidence import ARCHIVE
        from public_audit import read

        with gzip.open(ARCHIVE / "diagnostics.json.gz") as f:
            details = json.load(f)
        diagnostics = read(ARCHIVE / "diagnostics.json")["regular"]
        for branch in ("control", "source"):
            games = [g for g in details if g["group"] == "regular"]
            self.assertEqual(sum(g[branch]["frames"] for g in games), 9016)
            turns = [(g["seed"], t) for g in games for t in g[branch]["steps"]]
            self.assertEqual(len(turns), 72)
            for seed, t in turns:
                if t["eligible"]:
                    self.assertLessEqual(t["source"], t["frame"])
                    self.assertTrue(t["same_state"] and t["correct_hand"])
                    self.assertFalse(t["record_extra"] or t["record_missing"])
            self.assertEqual(
                diagnostics[branch]["suspected_unremoved"],
                [[s, t["frame"]] for s, t in turns if t.get("claim_candidates")],
            )
        self.assertEqual(len(diagnostics["control"]["suspected_unremoved"]), 14)
        self.assertEqual(len(diagnostics["source"]["suspected_unremoved"]), 3)
        with gzip.open(ARCHIVE / "recent.json.gz") as f:
            games = json.load(f)
        for seed, deadline, when in (
            (3020534, 288, 278),
            (3071183, 575, 542),
            (3080700, 308, None),
        ):
            g = next(x for x in games if x["seed"] == seed)
            call = next(
                x for x in g["calls"] if x["seat"] == 3 and x["stop"] == deadline
            )
            self.assertEqual(call["first"], when)

    def test_registered_physical_challenges(self):
        from public_challenges import target, visible

        def play(seat, face, tid):
            return dict(action="PLAY", seat=seat, tiles=[tid], time=10, code=face)

        take = dict(action="PENG", seat=3, tiles=[1, 2, 3], time=2, end=4)
        plan = dict(
            config=dict(seat=0),
            glances=[[2.6, 4.3, 20, 54]],
            events=[
                play(1, "W2", 0),
                play(2, "W2", 1),
                take,
                play(0, "T3", 4),
                play(0, "T6", 5),
            ],
        )
        self.assertEqual(target(plan, 0), (2, None))
        self.assertEqual(target(plan, 2), (2, plan["events"][0]))
        plan["events"][1]["seat"] = 1
        self.assertEqual(target(plan, 2), (None, None))
        plan["events"][1]["seat"] = 2
        plan["events"][1]["code"] = "W4"
        self.assertEqual(target(plan, 2), (None, None))
        t = dict(seat=3, zone="meld", surface="face", visible=64)
        self.assertTrue(visible(t, "meld", 3))
        self.assertFalse(visible(t | dict(visible=63), "meld", 3))
        self.assertFalse(visible(t, "river", 3))
        self.assertFalse(visible(t, "meld", 1))

    def test_sealed_holdout_aggregates_and_render_receipts(self):
        import gzip
        import json
        from collections import Counter

        from blind import digest
        from public_audit import paired, read
        from public_blind import NAMES, check_receipts
        from public_evidence import ARCHIVE
        from resume_score import totals

        base = ARCHIVE / "holdout"
        if not base.exists():
            self.skipTest("新独立组尚未完成封存与计分")
        for filename, sha in read(base / "files.json").items():
            self.assertEqual(digest(base / filename), sha, filename)
        selection = read(base / "selection.json")
        check_selection(selection, reserve())
        freeze = read(base / "freeze.json")
        self.assertEqual(digest(base / "selection.json"), freeze["selection"])
        self.assertEqual(digest(base / "admission.json"), freeze["approval"])
        self.assertEqual(read(base / "admission.json")["blocked"], [])
        receipts = read(base / "predictions.json")
        check_receipts(receipts, digest(base / "freeze.json"))
        self.assertEqual([s["clip"] for s in selection], [r["clip"] for r in receipts])
        inputs = {r["clip"]: r for r in receipts}
        for row in read(base / "render-receipts.json"):
            src = inputs[row["clip"]]
            self.assertEqual(row["freeze"], src["freeze"])
            self.assertEqual(
                row["render"]["outputs"],
                {
                    "video.mp4": src["input"],
                    "frames.jsonl": src["labels"]["frames.jsonl"],
                },
            )
            self.assertEqual(
                row["validated"]["tiles"], 108 * row["validated"]["frames"]
            )
        with gzip.open(base / "games.json.gz") as f:
            games = json.load(f)
        self.assertEqual(
            [(g["clip"], g["wall"], g["batch"]) for g in games],
            [(r["clip"], r["wall"], r["group"]) for r in selection],
        )
        self.assertEqual(
            [s["slot"] for s in read(base / "scenarios.json")], list(GROUPS[-1][2])
        )
        report = read(base / "scored-summary.json")
        for group in ("rounds", "repeat", "regular", "stress"):
            subset = [g for g in games if group in (g["batch"], g["group"])]
            rows = {}
            for name in NAMES:
                scores = totals(subset, name)
                vision = Counter()
                for g in subset:
                    vision.update(g["metrics"][name])
                scores["vision"] = dict(vision)
                self.assertEqual(json.loads(json.dumps(scores)), report[group][name])
                rows[name] = {
                    (g["seed"], t["frame"]): t[name]["ok"]
                    for g in subset
                    for t in g["turns"]
                }
                self.assertEqual(len(rows[name]), scores["plays"])
            self.assertEqual(
                json.loads(json.dumps(paired(rows["control"], rows["candidate"]))),
                report[group]["paired"],
            )

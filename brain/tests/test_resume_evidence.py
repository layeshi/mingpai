"""Acceptance accounting for all previously opened clips."""

import gzip
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assessment import read
from resume_evidence import tracking_report
from resume_score import first_gap, jobs, report, totals

E = Path(__file__).resolve().parents[1] / "evidence/vision-joint"


def expand(name):
    with gzip.open(E / (name + ".json.gz")) as f:
        return json.load(f)


class ResumeEvidence(unittest.TestCase):
    def test_baseline(self):
        samples = list(jobs())
        self.assertEqual(len(samples), 130)
        self.assertEqual(len({g["wall"] for b, g, ts, root in samples}), 130)
        self.assertEqual(sum(len(g["extras"]) for b, g, ts, root in samples), 21)
        for special, n, valid in [(False, 453, 243), (True, 149, 72)]:
            turns = [
                (g["wall"], t["frame"], t["valid"])
                for b, g, ts, root in samples
                if (g["group"] == "stress") == special
                for t in ts
            ]
            self.assertEqual(len({(w, f) for w, f, _ in turns}), n)
            self.assertEqual(sum(v for _, _, v in turns), valid)

    def test_per_turn_regression(self):
        games = expand("dev-games")
        regular = [g for g in games if g["group"] == "regular"]
        special = [g for g in games if g["group"] == "stress"]
        self.assertEqual([len(regular), len(special)], [96, 34])
        original = {(g["wall"], t["frame"]): t for _, g, ts, _ in jobs() for t in ts}
        self.assertEqual(len(original), 602)
        for g in games:
            for t in g["turns"]:
                old = original.pop((g["wall"], t["frame"]))
                self.assertEqual(
                    (
                        t["actual"],
                        t["baseline"]["source"],
                        t["baseline"]["reported"],
                        t["baseline"]["blocked"],
                        t["baseline"]["ok"],
                    ),
                    (
                        old["actual"],
                        old.get("source"),
                        old.get("reported"),
                        old["blocked"],
                        old["valid"],
                    ),
                )
        self.assertFalse(original)
        for key, n in [
            ("baseline", 243),
            ("resume", 248),
            ("origin", 246),
            ("order", 245),
        ]:
            for part, expect in [(regular, n), (special, 72)]:
                stats = totals(part, key)
                self.assertEqual(stats["valid"], expect)
                self.assertEqual(
                    stats["wrong"] + stats["unsafe"] + stats["changed_after_report"], 0
                )
            self.assertEqual(totals(games, key)["extra"], 21)
        baseline = totals(regular, "baseline")
        self.assertEqual(
            baseline["stopped"],
            {
                "局面与时点吻合": 83,
                "局面不符": 49,
                "时点过晚": 2,
                "无候选": 57,
                "未定位": 19,
            },
        )
        self.assertEqual((baseline["zero"], baseline["full"]), (15, 27))
        self.assertEqual(totals(regular, "resume")["zero"], 13)
        self.assertEqual(totals(regular, "resume")["full"], 28)
        turns = {(g["seed"], t["frame"]): t for g in games for t in g["turns"]}
        gains = {
            (s, f)
            for (s, f), t in turns.items()
            if not t["baseline"]["ok"] and t["resume"]["ok"]
        }
        self.assertEqual(
            gains,
            {
                (2661158, 252),
                (2661158, 334),
                (2740612, 256),
                (2671282, 538),
                (2671282, 595),
            },
        )
        self.assertFalse(
            any(t["baseline"]["ok"] and not t["resume"]["ok"] for t in turns.values())
        )
        for key, source in [
            ((1150630, 497), 498),
            ((1790334, 500), 504),
            ((1150630, 664), 659),
        ]:
            self.assertEqual(turns[key]["resume"]["source"], source)
            self.assertFalse(turns[key]["resume"]["ok"])
        for key in [(1740862, 303), (1640169, 330), (1261183, 185)]:
            self.assertEqual(turns[key]["resume"]["status"], "局面不符")
            self.assertFalse(turns[key]["resume"]["ok"])
        for key in [
            (2181136, 306),
            (1340711, 352),
            (2770338, 233),
            (2770338, 337),
            (2770338, 415),
        ]:
            self.assertFalse(turns[key]["resume"]["ok"])

    def test_first_action_and_uniqueness(self):
        games = expand("dev-games")
        with self.assertRaises(AssertionError):
            report([games[0], games[0]], ["baseline"], None)
        stops = expand("dev-stops")
        for g, d in zip(games, stops["resume"], strict=True):
            self.assertEqual(first_gap(g, "resume"), d)
            self.assertEqual(len(d["blocked"]), len(set(d["blocked"])))
            ids = [(q["segment"], q["key"], q["start"]) for q in d["actions"]]
            self.assertEqual(len(ids), len(set(ids)))
        event = next(d for d in stops["resume"] if d["seed"] == 1430697)
        self.assertEqual(len(event["actions"][0]["affected"]), 8)

    def test_false_read_and_confirmation_are_not_automatic(self):
        cases = {d["seed"]: d["modes"] for d in read(E / "manual.json")}
        self.assertEqual(cases[2770338]["openingOnly"]["valid"], [233])
        self.assertEqual(cases[2770338]["intervalOnly"]["valid"], [])
        self.assertEqual(cases[2770338]["both"]["valid"], [233, 337, 415])
        self.assertEqual(cases[1740862]["auto"]["wrong"], [])
        self.assertEqual(cases[1740862]["intentionalWrongConfirmation"]["wrong"], [303])
        events = {d["frame"]: d for d in expand("dev-draws") if d["seed"] == 2791924}
        for f in [244, 664]:
            self.assertFalse(events[f]["observations"])
        for f in [343, 587]:
            self.assertTrue(events[f]["observations"])
            self.assertFalse(any(t["read"] for t in events[f]["observations"]))
        self.assertEqual(
            [t["frame"] for t in events[399]["observations"] if t["assigned"]], [394]
        )
        self.assertFalse(events[399]["complete"])

    def test_all_historical_tracks_checked(self):
        details = expand("dev-tracking")
        self.assertEqual(len(details), 130)
        self.assertEqual(sum(t["audit"]["frames"] for t in details), 74300)
        for item in details:
            for k in ["audit", "after"]:
                self.assertTrue(item[k]["ok"])
                self.assertEqual(item[k]["offline"], k == "after")
                self.assertLessEqual(item[k]["max_branches"], 4)
        self.assertEqual(tracking_report(details), read(E / "dev-tracking.json"))
        found = {(d["seed"], x["frame"]) for d in details for x in d["evidence"]}
        self.assertTrue({(2750732, 300), (2691179, 475), (1230318, 452)} <= found)

    def test_edge_hint_can_confidently_misread_the_same_glyph_twice(self):
        hints = read(E / "dev-hand.json")
        by_frame = {(g["seed"], h["frame"]): h for g in hints for h in g["hints"]}
        self.assertEqual(len(by_frame), 3)
        h = by_frame[2160752, 177]
        self.assertEqual(
            (h["frames"], h["draw"], h["proposed"]), ([176, 177], "T7", "T1")
        )
        self.assertTrue(all(t >= 0.78 for t in h["confidence"]))
        clip = next(g for g in expand("dev-games") if g["seed"] == 2160752)
        self.assertFalse(
            next(t for t in clip["turns"] if t["frame"] == 179)["resume"]["ok"]
        )

    def test_independent_seals(self):
        import hashlib

        def sha(name):
            return hashlib.sha256((E / name).read_bytes()).hexdigest()

        selection = read(E / "selection.json")
        receipts = read(E / "predictions.json")
        self.assertEqual(receipts["selection"], sha("selection.json"))
        self.assertEqual(receipts["freeze"], sha("freeze.json"))
        self.assertEqual(receipts["previous"], 285)
        self.assertFalse(receipts["overlap"])
        self.assertEqual(len({r["wall"] for r in selection}), 20)
        self.assertEqual(
            [x["clip"] for x in receipts["pairs"]], [x["clip"] for x in selection]
        )
        self.assertEqual(len({x["input"] for x in receipts["pairs"]}), 20)
        for item in receipts["pairs"]:
            self.assertEqual(item["freeze"], receipts["freeze"])
            self.assertEqual(
                set(item["predictions"]),
                {
                    v + "." + s + ".gz"
                    for v in ("v183", "v19")
                    for s in ("tracks", "books", "estimates")
                },
            )
        self.assertTrue(
            {r["wall"] for r in selection}.isdisjoint(
                {g["wall"] for g in expand("dev-games")}
            )
        )

    def test_independent_results(self):
        from resume_blind import summarize

        games = expand("blind-games")
        self.assertEqual(summarize(games), read(E / "metrics.json"))
        self.assertEqual(sum(g["vision"]["joint"]["frames"] for g in games), 11358)
        for group, n, plays, scores in [
            ("regular", 16, 72, (25, 25, 26, 26)),
            ("stress", 4, 21, (17, 17, 17, 17)),
        ]:
            subset = [g for g in games if g["group"] == group]
            self.assertEqual(len(subset), n)
            for v, want in zip(
                ("baseline", "resume", "v19", "joint"), scores, strict=True
            ):
                counts = totals(subset, v)
                self.assertEqual(counts["valid"], want)
                self.assertEqual(counts["plays"], plays)
                self.assertEqual(
                    counts["wrong"] + counts["unsafe"] + counts["changed_after_report"],
                    0,
                )
                self.assertEqual(counts["extra"], 3 if group == "regular" else 0)
            for game in subset:
                for track in game["tracking"].values():
                    self.assertTrue(track["audit"]["ok"] and track["after"]["ok"])
                    self.assertFalse(track["evidence"])
                    self.assertEqual(
                        track["metrics"]["fusion"], track["metrics"]["previous"]
                    )
        changes = [
            (g["seed"], t["frame"], t["joint"]["source"])
            for g in games
            for t in g["turns"]
            if t["joint"]["ok"] != t["baseline"]["ok"]
        ]
        self.assertEqual(changes, [(2990289, 255, 253)])
        self.assertEqual(
            read(E / "blind-summary.json")["regular"]["joint"]["without_best"], 0
        )
        manual = read(E / "manual-opening.json")
        self.assertEqual(manual["edits"], 1)
        self.assertEqual(sum(t["valid"] for t in manual["after"]), 4)
        case = next(g for g in games if g["seed"] == manual["seed"])
        self.assertFalse(any(t["joint"]["ok"] for t in case["turns"]))

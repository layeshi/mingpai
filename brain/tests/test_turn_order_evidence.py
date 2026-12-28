"""Verify paired opportunities, inclusive denominators, safety counters and provenance."""

import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

HOME = Path(__file__).resolve().parents[1] / "evidence/vision-turn-order"


def read(name):
    return json.loads((HOME / name).read_text())


class TurnOrderEvidence(unittest.TestCase):
    def test_development_opportunities_keep_the_same_wall_and_turn(self):
        for batch, size in [("history", 24), ("known", 8), ("independent", 8)]:
            prior = read("../vision-replay/revision/" + batch + "/games.json")
            games = read(batch + "/games.json")
            self.assertEqual(len(games), size)
            for before, after in zip(prior, games, strict=True):
                self.assertEqual(before["wall"], after["wall"])
                for t, r in zip(before["turns"], after["turns"], strict=True):
                    self.assertEqual(
                        (t["frame"], t["actual"]), (r["frame"], r["actual"])
                    )
                    self.assertEqual(t.get("wrong") == 0, bool(r["v181_valid"]))
                    self.assertFalse(r["v181_valid"] and not r["v182_valid"])
                self.assertEqual(after["stats"]["v182"]["wrong"], 0)
                self.assertEqual(after["stats"]["v182"]["unsafe"], 0)

    def test_original_regression_and_counters(self):
        rows = {
            (g["seed"], t["frame"]): t
            for folder in ("independent", "history", "known")
            for g in read(folder + "/games.json")
            for t in g["turns"]
        }
        for seed, frames in [
            (1830933, [375, 432, 499, 568]),
            (1891740, [608, 665]),
            (1871502, [478, 546, 615, 705]),
            (1880620, [359]),
        ]:
            for f in frames:
                self.assertEqual(rows[seed, f]["v182_valid"], 1)
                self.assertEqual(rows[seed, f]["v181_valid"], 0)
        for key in [
            (1640169, 330),
            (1740862, 303),
            (1880620, 213),
            (1830933, 617),
            (1830933, 668),
        ]:
            self.assertTrue(rows[key]["blocked"])
            self.assertFalse(rows[key]["v182_unpaused"])
        for f in (617, 668):
            self.assertNotIn("set-4-524", rows[1830933, f]["v182_pending"])
            self.assertIn("question-396", rows[1830933, f]["v182_pending"])
        for f in (375, 432, 499, 568):
            self.assertEqual(rows[1830933, f]["restored_by_confirmation"], [322])
        self.assertNotIn(221, rows[1880620, 213].get("v182_links", []))
        self.assertIn(221, rows[1880620, 359]["v182_links"])
        s = read("independent/results.json")["regular"]["all"]
        self.assertEqual((s["v181"]["valid"], s["v182"]["plays"]), (15, 41))
        self.assertGreaterEqual(s["v182"]["valid"], 21)
        self.assertTrue(all(s["v182_targets"].values()))
        self.assertGreater(s["without_top"][2], s["without_top"][1])

    def test_paired_denominators_and_safety(self):
        for path in HOME.rglob("games.json"):
            games = read(path)
            with path.with_name("plays.csv").open(
                encoding="utf-8-sig", newline=""
            ) as f:
                turns = [r for g in games for r in g["turns"]]
                for r, c in zip(turns, csv.DictReader(f), strict=True):
                    for key, value in r.items():
                        self.assertEqual(
                            c[key], str(value) if value is not None else ""
                        )
            for game in games:
                self.assertEqual(game["manual_edits"], 0)
                for v, prefix in [("v181", "prior_"), ("v182", "")]:
                    s = game["stats"][v]
                    rows = game["turns"]
                    extra = game[prefix + "extras"]
                    self.assertEqual(len(rows), s["plays"])
                    self.assertEqual(
                        sum(prefix + "reported" in r for r in rows), s["located"]
                    )
                    self.assertEqual(s["unmatched"], len(extra))
                    self.assertEqual(
                        s["valid"],
                        sum(
                            r[prefix + "wrong"] == 0
                            for r in rows
                            if prefix + "wrong" in r
                        ),
                    )
                    self.assertEqual(
                        s["wrong"],
                        sum(r.get(prefix + "wrong", 0) for r in rows)
                        + sum(r.get("wrong", 0) for r in extra),
                    )
                    self.assertEqual(s["comparisons"], s["valid"] + s["wrong"])
                    for r in rows:
                        if r[v + "_valid"]:
                            self.assertLessEqual(r[prefix + "source"], r["frame"])
                    for k in ("unpaused", "unsafe", "hand_record", "exact_pre"):
                        self.assertEqual(s[k], sum(r[v + "_" + k] for r in rows))
            for group, areas in read(path.with_name("results.json")).items():
                for area, totals in areas.items():
                    selected = [
                        g
                        for g in games
                        if (g["group"] == "stress") == (group == "stress")
                        and area in ("all", g["rule"])
                    ]
                    for v in ("v181", "v182"):
                        counts = Counter()
                        for game in selected:
                            counts.update(game["stats"][v])
                        self.assertEqual(dict(counts), totals[v])
                    if area == "sc":
                        self.assertEqual(
                            sum(totals[f"after_{n}"][2] for n in range(3)),
                            totals["v182"]["plays"],
                        )

    def test_sealed_rounds_and_challenges(self):
        first = self.check_batch("new", 219)
        second = self.check_batch("revision/new", 233)
        self.assertFalse(first & second)

    def check_batch(self, folder, previous):
        selection = read(folder + "/selection.json")
        proof = read(folder + "/predictions.json")
        games = read(folder + "/games.json")
        self.assertEqual(len(selection), 14)
        self.assertEqual(proof["previous"], previous)
        self.assertEqual(proof["overlap"], [])
        for key, file in (
            ("selection", "selection.json"),
            ("freeze", "../frozen.sha256"),
        ):
            self.assertEqual(
                proof[key],
                hashlib.sha256((HOME / folder / file).read_bytes()).hexdigest(),
            )
        for k in ("input", "v18", "v182", "books"):
            self.assertEqual(len({p[k] for p in proof["pairs"]}), 14)
        for row, g, p in zip(selection, games, proof["pairs"], strict=True):
            self.assertEqual(row["clip"], g["clip"])
            self.assertEqual(row["clip"], p["clip"])
            self.assertEqual(row["wall"], g["wall"])
            self.assertEqual(row["slot"], 2 * g["viewer"] + (g["rule"] == "sc"))
        self.assertEqual(
            {g["slot"] for g in games if g["group"] == "rounds"}, set(range(8))
        )
        walls = {g["wall"] for g in games}
        self.assertEqual(len(walls), 14)
        for batch in ["independent", "known", "history"]:
            self.assertFalse(walls & {g["wall"] for g in read(batch + "/games.json")})
        return walls

    def test_revised_book_replays_both_old_problems_without_losing_comparisons(self):
        for group in ("history", "known", "independent", "first"):
            prior = read(("new" if group == "first" else group) + "/games.json")
            current = read("revision/" + group + "/games.json")
            for g, old in zip(current, prior, strict=True):
                self.assertEqual(g["wall"], old["wall"])
                self.assertEqual(g["stats"]["v181"], old["stats"]["v181"])
                self.assertEqual(g["stats"]["v182"]["wrong"], 0)
                self.assertEqual(g["stats"]["v182"]["unsafe"], 0)
                for t, p in zip(g["turns"], old["turns"], strict=True):
                    self.assertEqual(t["frame"], p["frame"])
                    self.assertGreaterEqual(t["valid"], p["valid"])
                    if (g["seed"], t["frame"]) in [(2071423, 349), (2080809, 166)]:
                        self.assertTrue(p["v182_unsafe"])
                        self.assertFalse(t["v182_unpaused"])
                        self.assertFalse(t["valid"])
        sc = read("revision/first/results.json")["regular"]["sc"]
        self.assertEqual(sc["after_1"], [0, 11, 12])
        self.assertEqual(sc["after_2"], [0, 2, 4])

    def test_independent_gains_loss_and_manual_inputs_are_separate(self):
        games = read("revision/new/games.json")
        result = read("revision/new/results.json")
        control = read("revision/manual.json")
        for group, kind in (("rounds", "regular"), ("stress", "stress")):
            selected = [g for g in games if g["group"] == group]
            s = result[kind]["all"]
            best = max(
                selected,
                key=lambda g: g["stats"]["v182"]["valid"] - g["stats"]["v181"]["valid"],
            )
            remaining = [t for g in selected if g != best for t in g["turns"]]
            self.assertEqual(
                s["without_top"],
                [
                    best["seed"],
                    sum(t["v181_valid"] for t in remaining),
                    sum(t["v182_valid"] for t in remaining),
                    len(remaining),
                ],
            )
            self.assertEqual(s["v182"]["wrong"], 0)
        missed = [
            (g["seed"], t["frame"])
            for g in games
            for t in g["turns"]
            if t["v182_unsafe"]
        ]
        self.assertEqual(missed, [(2181136, 306)])
        self.assertEqual(control["activity"]["edits"], 1)
        table = next(g for g in games if g["seed"] == control["seed"])
        self.assertEqual(table["stats"]["v182"]["valid"], control["before"])
        for review in control["decisions"]:
            t = next(r for r in table["turns"] if r["frame"] == review["before"])
            self.assertTrue(review["valid"])
            self.assertLessEqual(review["source"], review["before"])
            self.assertFalse(t["v182_valid"])
        self.assertEqual(
            control["after"] - control["before"], len(control["decisions"])
        )

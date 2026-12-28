"""Check V18.3 archived per-opportunity counts without a renderer or answer cache."""

import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "evidence"
EVIDENCE = HERE / "vision-continuity"
PRIOR = HERE / "vision-turn-order/revision"
DEVELOPMENT = ("history", "known", "independent", "first", "new")


def read(path):
    return json.loads(path.read_text())


class ContinuityEvidence(unittest.TestCase):
    def test_development_pairs_and_historical_counterexamples(self):
        seen = set()
        rows = {}
        for batch in DEVELOPMENT:
            old = read(PRIOR / batch / "games.json")
            new = read(EVIDENCE / batch / "games.json")
            for a, b in zip(old, new, strict=True):
                self.assertEqual(a["stats"]["v182"], b["stats"]["v182"])
                self.assertEqual((a["wall"], a["clip"]), (b["wall"], b["clip"]))
                self.assertNotIn(b["wall"], seen)
                seen.add(b["wall"])
                self.assertEqual(
                    (0, 0, 0),
                    (
                        b["automatic_edits"],
                        b["stats"]["v183"]["wrong"],
                        b["stats"]["v183"]["unsafe"],
                    ),
                )
                for before, after in zip(a["turns"], b["turns"], strict=True):
                    self.assertEqual(
                        (before["frame"], before["actual"], before["valid"]),
                        (after["frame"], after["actual"], after["v182_valid"]),
                    )
                    self.assertGreaterEqual(after["change"], 0)
                    rows[after["seed"], after["frame"]] = after
        self.assertEqual((len(seen), len(rows)), (68, 323))
        self.assertEqual(sum(r["change"] for r in rows.values()), 8)
        for seed in (1740862, 1640169, 2181136):
            cases = [
                t
                for (game, _), t in rows.items()
                if game == seed and not t["v183_record_ok"]
            ]
            self.assertTrue(cases)
            self.assertTrue(
                all(t["v183_record_blocked"] and not t.get("wrong") for t in cases)
            )

    def test_new_sources_are_not_backdated(self):
        games = {g["seed"]: g for g in read(EVIDENCE / "new/games.json")}
        for seed, frame, source in [
            (2121219, 234, 233),
            (2151515, 371, 369),
            (2151515, 432, 429),
            (2160752, 227, 225),
            (2170034, 525, 521),
            (2191260, 600, 595),
            (2191260, 669, 665),
        ]:
            t = next(t for t in games[seed]["turns"] if t["frame"] == frame)
            self.assertEqual((t["change"], t["source"]), (1, source))
        for seed, basis, frame in [
            (2121219, "chow_reacquired", 206),
            (2170034, "short_transfer", 504),
            (2160752, "paired_landing", 225),
        ]:
            link = next(l for l in games[seed]["links"] if l["basis"] == basis)
            self.assertEqual(frame, link["frame"])
            self.assertLess(link["actionFrame"], frame)
        self.assertLessEqual(games[2181136]["partial"][0]["frame"], 306)
        self.assertEqual(games[2170034]["fourths"][0]["frame"], 591)
        self.assertEqual(games[2160752]["restored"][0]["standing"], 216)
        self.assertEqual(games[2151515]["exits"][0]["frame"], 292)
        self.assertEqual(games[2191260]["reappeared"][0][1]["frame"], 576)

    def test_counts_include_paused_missing_and_extra_plays(self):
        for folder in sorted(EVIDENCE.rglob("games.json")):
            games = read(folder)
            with (folder.parent / "plays.csv").open(
                encoding="utf-8-sig", newline=""
            ) as f:
                self.assertEqual(
                    len(list(csv.DictReader(f))), sum(len(g["turns"]) for g in games)
                )
            for group, areas in read(folder.parent / "results.json").items():
                for area, stat in areas.items():
                    subset = [
                        g
                        for g in games
                        if (area in ("all", g["rule"]))
                        and (
                            g["group"] != "stress"
                            if group == "regular"
                            else g["group"] == group
                        )
                    ]
                    turns = [t for g in subset for t in g["turns"]]
                    extras = [t for g in subset for t in g["extras"]]
                    s = stat["v183"]
                    self.assertEqual(s["plays"], len(turns))
                    self.assertEqual(
                        s["valid"], sum(t.get("wrong") == 0 for t in turns)
                    )
                    self.assertEqual(
                        s["wrong"], sum(t.get("wrong", 0) for t in turns + extras)
                    )
                    self.assertEqual(
                        s["comparisons"], sum("best" in t for t in turns + extras)
                    )
                    self.assertEqual(s["unmatched"], len(extras))
                    self.assertEqual(
                        s["unsafe"],
                        sum(
                            not t["v183_record_blocked"] and not t["v183_record_ok"]
                            for t in turns
                        ),
                    )
                    self.assertEqual(
                        s["valid"] - stat["v182"]["valid"],
                        len(stat["gained"]) - len(stat["lost"]),
                    )
                    self.assertEqual(
                        stat["v183_targets"]["coverage"],
                        100 * s["valid"] >= 65 * len(turns),
                    )
                    self.assertTrue(
                        all(t["source"] <= t["frame"] for t in turns if t["valid"])
                    )
                    self.assertTrue(
                        all(t["valid"] for t in turns if t["restored_by_confirmation"])
                    )

    def test_revised_book_replays_87_opened_games_and_keeps_the_first_build(self):
        prior, now, added = set(), set(), set()
        for batch in (*DEVELOPMENT, "validation"):
            for first, current in zip(
                read(EVIDENCE / batch / "games.json"),
                read(EVIDENCE / "revision" / batch / "games.json"),
                strict=True,
            ):
                self.assertEqual(first["wall"], current["wall"])
                self.assertEqual(0, current["stats"]["v183"]["wrong"])
                self.assertEqual(0, current["stats"]["v183"]["unsafe"])
                for a, b in zip(first["turns"], current["turns"], strict=True):
                    self.assertEqual(
                        (a["seed"], a["frame"], a["actual"]),
                        (b["seed"], b["frame"], b["actual"]),
                    )
                    identity = (b["seed"], b["frame"])
                    if a["valid"]:
                        prior.add(identity)
                    now.add(identity)
                    if b["valid"] and not a["valid"]:
                        added.add(identity)
                    self.assertGreaterEqual(b["valid"], a["valid"])
        self.assertEqual((len(now), len(prior), len(added)), (396, 214, 10))
        games = {
            g["seed"]: g for g in read(EVIDENCE / "revision/validation/games.json")
        }
        self.assertEqual(games[2481226]["extras"][0]["basis"], "chow_source")
        self.assertNotIn("best", games[2481226]["extras"][0])
        self.assertEqual(games[2490499]["recovered"]["riverPairs"][0]["confirmed"], 531)
        self.assertEqual(games[2340450]["links"][0]["basis"], "observed_triple")

    def test_new_wall_exclusion_and_revised_pairing(self):
        revised = EVIDENCE / "revision"
        rows = read(revised / "selection.json")
        old = read(EVIDENCE / "selection.json")
        self.assertEqual(
            [(r["group"], r["slot"]) for r in rows],
            [(r["group"], r["slot"]) for r in old],
        )
        self.assertEqual(len({r["wall"] for r in rows + old}), 38)
        folder = revised / "holdout"
        proof = read(folder / "predictions.json")
        self.assertEqual(proof["previous"], 266)
        self.assertEqual(proof["overlap"], [])
        for name, key in [("selection.json", "selection"), ("frozen.sha256", "freeze")]:
            self.assertEqual(
                hashlib.sha256((revised / name).read_bytes()).hexdigest(), proof[key]
            )
        for key in ("input", "observations", "books", "annotations"):
            self.assertEqual(len({pair[key] for pair in proof["pairs"]}), 19)
        for row, pair, game in zip(
            rows, proof["pairs"], read(folder / "games.json"), strict=True
        ):
            self.assertEqual((row["clip"], row["wall"]), (game["clip"], game["wall"]))
            self.assertEqual(pair["clip"], game["clip"])
            self.assertEqual(game["automatic_edits"], 0)
            self.assertEqual(
                row["slot"], 2 * game["viewer"] + int(game["rule"] == "sc")
            )

    def test_locked_slots_walls_and_receipts(self):
        rows = read(EVIDENCE / "selection.json")
        slots = [(g, i) for g in ("rounds", "repeat") for i in range(8)]
        slots.extend(("stress", i) for i in (0, 1, 6))
        self.assertEqual(slots, [(r["group"], r["slot"]) for r in rows])
        self.assertEqual(len(rows), len({r["wall"] for r in rows}))
        self.assertEqual(len(rows), len({r["clip"] for r in rows}))
        for key in DEVELOPMENT:
            self.assertFalse(
                {g["wall"] for g in read(PRIOR / key / "games.json")}
                & {r["wall"] for r in rows}
            )
        folder = EVIDENCE / "validation"
        proof = read(folder / "predictions.json")
        self.assertEqual(proof["previous"], 247)
        self.assertEqual(proof["overlap"], [])
        for name, key in [("selection.json", "selection"), ("frozen.sha256", "freeze")]:
            self.assertEqual(
                hashlib.sha256((EVIDENCE / name).read_bytes()).hexdigest(), proof[key]
            )
        for k in ("input", "observations", "books", "annotations"):
            self.assertEqual(len(rows), len({p[k] for p in proof["pairs"]}))
        for row, pair, game in zip(
            rows, proof["pairs"], read(folder / "games.json"), strict=True
        ):
            self.assertEqual(row["clip"], pair["clip"])
            self.assertEqual(row["wall"], game["wall"])
            self.assertEqual(row["clip"], game["clip"])
            self.assertEqual(game["automatic_edits"], 0)
            self.assertEqual(
                row["slot"], 2 * game["viewer"] + int(game["rule"] == "sc")
            )

    def test_two_independent_checks_before_any_corrections(self):
        for folder, expected in [
            ("validation", [(33, 63, 4), (7, 10, 0)]),
            ("revision/holdout", [(31, 79, 1), (6, 14, 0)]),
        ]:
            results = read(EVIDENCE / folder / "results.json")
            for group, counts in zip(("regular", "stress"), expected, strict=True):
                pair = results[group]["all"]
                self.assertEqual((pair["gained"], pair["lost"]), ([], []))
                for version in ("v182", "v183"):
                    s = pair[version]
                    self.assertEqual((s["valid"], s["plays"], s["unmatched"]), counts)
                    self.assertEqual((s["wrong"], s["unsafe"]), (0, 0))

    def test_safety_build_has_three_interventions_without_losing_a_comparison(self):
        totals, walls, changes = Counter(), set(), {}
        for batch in (*DEVELOPMENT, "validation", "holdout", "archive"):
            report = read(EVIDENCE / "safety/results" / (batch + ".json"))
            prior = EVIDENCE if batch == "archive" else EVIDENCE / "revision"
            games = read(prior / batch / "games.json")
            self.assertEqual(report["games"], len(games))
            originals = {}
            for game in games:
                self.assertNotIn(game["wall"], walls)
                walls.add(game["wall"])
                for turn in game["turns"]:
                    originals[turn["seed"], turn["frame"]] = turn
            for change in report["changes"]:
                key = change["seed"], change["frame"]
                self.assertEqual(change["old"], originals[key])
                self.assertEqual(batch, "archive")
                new = changes[key] = change["new"]
                self.assertEqual(new["actual"], originals[key]["actual"])
                self.assertNotIn("best", new)
                self.assertTrue(new["blocked"])
                self.assertEqual(new["v183_unsafe"], 0)
            # "regular" includes "rounds" and "repeat". Count each play once.
            for group in ("regular", "stress"):
                if group not in report["results"]:
                    continue
                pair = report["results"][group]["all"]
                self.assertEqual(pair["lost"], [])
                totals.update(pair["v183"])
                totals["baseline"] += pair["v182"]["valid"]
                totals["prior_wrong"] += pair["v182"]["wrong"]
                totals["prior_unsafe"] += pair["v182"]["unsafe"]
        self.assertEqual(len(walls), 130)
        self.assertEqual(
            (totals["plays"], totals["baseline"], totals["valid"]), (602, 297, 315)
        )
        self.assertEqual((totals["prior_wrong"], totals["prior_unsafe"]), (2, 2))
        self.assertEqual((totals["wrong"], totals["unsafe"]), (0, 0))
        self.assertEqual(set(changes), {(1150630, 497), (1261183, 185), (1340711, 352)})
        self.assertGreater(changes[1150630, 497]["source"], 497)
        self.assertIn("读数不一致", changes[1261183, 185]["blocked"])
        self.assertTrue(changes[1340711, 352]["v183_record_blocked"])

    def test_manual_edits_have_separate_matched_inputs_and_undo(self):
        controls = read(EVIDENCE / "safety/manual.json")
        automatic = {
            g["seed"]: g for g in read(EVIDENCE / "revision/holdout/games.json")
        }
        self.assertEqual(sum(len(c["edits"]) for c in controls), 3)
        restored = set()
        for control in controls:
            self.assertTrue(control["undo_redo"])
            seed = control["seed"]
            for original, before, after in zip(
                automatic[seed]["turns"],
                control["before"],
                control["after"],
                strict=True,
            ):
                self.assertEqual(original["frame"], before["frame"])
                self.assertEqual(before["frame"], after["frame"])
                self.assertEqual(bool(original["valid"]), "best" in before)
                self.assertNotEqual(after.get("wrong"), 1)
                if "best" in before:
                    self.assertEqual(before, after)
                elif "best" in after:
                    self.assertEqual(after["wrong"], 0)
                    restored.add((seed, after["frame"], after["source"]))
        self.assertEqual(
            restored, {(2770338, 233, 230), (2820014, 285, 282), (2820014, 374, 372)}
        )

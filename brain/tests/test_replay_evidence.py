"""Audit the published V18 denominators without model weights or cached videos."""

import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence/vision-replay"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class ReplayEvidence(unittest.TestCase):
    def test_studies_are_distinct_and_regressions_keep_the_original_walls(self):
        def walls(folder):
            return {g["wall"] for g in read(folder + "/games.json")}

        history = walls("history")
        first = walls("blind")
        second = walls("revision/independent")
        self.assertEqual((len(history), len(first), len(second)), (24, 8, 8))
        self.assertEqual(len(history | first | second), 40)
        self.assertEqual(walls("revision/history"), history)
        self.assertEqual(walls("revision/known"), first)
        self.assertEqual(first, set(read("selection.json")))
        self.assertEqual(second, set(read("safety-selection.json")))
        for folder in ["blind", "revision/independent"]:
            proof = read(folder + "/predictions.json")
            self.assertEqual(proof["overlap"], [])
            self.assertEqual(len(proof["pairs"]), 8)
            for key in ("clip", "input", "v17", "v18"):
                self.assertEqual(len({p[key] for p in proof["pairs"]}), 8)

    def test_every_turn_is_included_and_extras_are_audited_separately(self):
        for folder in (
            "history",
            "blind",
            "revision/history",
            "revision/known",
            "revision/independent",
        ):
            games = read(folder + "/games.json")
            rows = [t for g in games for t in g["turns"]]
            with (ROOT / folder / "plays.csv").open(
                encoding="utf-8-sig", newline=""
            ) as fp:
                csv_rows = list(csv.DictReader(fp))
            self.assertEqual(len({(t["seed"], t["frame"]) for t in rows}), len(rows))
            for turn, exported in zip(rows, csv_rows, strict=True):
                for key, value in turn.items():
                    self.assertEqual(exported[key], "" if value is None else str(value))
            for group, areas in read(folder + "/results.json").items():
                for region, result in areas.items():
                    with self.subTest(folder=folder, group=group, region=region):
                        selected = [
                            g
                            for g in games
                            if (group == "stress") == (g["group"] == "stress")
                            and region in ("all", g["rule"])
                        ]
                        turns = [t for g in selected for t in g["turns"]]
                        extras = [t for g in selected for t in g["extras"]]
                        for version in ("v17", "v18"):
                            m = result[version]
                            self.assertEqual(m["plays"], len(turns))
                            for key in (
                                "exact_pre",
                                "lost",
                                "record_ok",
                                "hand_record",
                                "unpaused",
                                "unsafe",
                                "unpaused_correct",
                                "ready_record",
                            ):
                                self.assertEqual(
                                    m[key], sum(t[version + "_" + key] for t in turns)
                                )
                            self.assertEqual(
                                m["unpaused"], m["unpaused_correct"] + m["unsafe"]
                            )
                            for key, value in m.items():
                                self.assertEqual(
                                    value,
                                    sum(g["stats"][version][key] for g in selected),
                                )
                        m = result["v18"]
                        self.assertEqual(
                            m["located"], sum("reported" in t for t in turns)
                        )
                        self.assertEqual(m["unmatched"], len(extras))
                        comparisons = [t for t in turns + extras if "best" in t]
                        self.assertEqual(m["comparisons"], len(comparisons))
                        self.assertEqual(
                            m["wrong"], sum(t["wrong"] for t in comparisons)
                        )
                        for t in comparisons:
                            self.assertFalse(t["blocked"])
                            if not t["wrong"]:
                                self.assertLessEqual(t["source"], t["frame"])
                                self.assertGreater(t["options"], 0)

    def test_historical_losses_and_desktop_evidence(self):
        games = read("revision/history/games.json")
        losses = [
            t
            for g in games
            if g["group"] != "stress"
            for t in g["turns"]
            if t["v17_lost"]
        ]
        self.assertEqual(len(losses), 14)
        self.assertTrue(
            all(t["v18_exact_pre"] and t["v18_hand_record"] for t in losses)
        )
        for task in read("revision/desktop.json")["tasks"]:
            game = next(g for g in games if g["clip"] == task["clip"])
            turns = [t for t in game["turns"] if "reported" in t]
            self.assertEqual(len(turns), task["located"])
            self.assertEqual(task["lastFrame"] + 1, game["stats"]["v18"]["frames"])
            turn = turns[task["turn"] - 1]
            self.assertEqual(
                (task["actual"], task["prePlayFrame"]), (turn["actual"], turn["frame"])
            )
            self.assertLessEqual(task["source"], turn["frame"])

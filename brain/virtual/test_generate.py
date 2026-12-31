"""Run from the repo root with .venv/bin/python -B brain/virtual/test_generate.py."""

import json, unittest
import numpy as np
from audit import check_back_visibility, score
from plan import ROOT, build, build_legacy
from generate import window
from trajectory import Performance


class GeneratorTests(unittest.TestCase):
    def setUp(self):
        self.opts = dict(rule="cs", seed=11, motion=12, visual=13, camera=14)

    def test_default_and_replay(self):
        p = build(self.opts)
        self.assertEqual(p["record"]["version"], "cs-v2")
        self.assertEqual(p["record"]["players"], ["CS2"] * 4)
        self.assertEqual(sum(len(e["tiles"]) for e in p["events"] if e["action"] == "DEAL"), 53)
        replay = build(self.opts, p["record"])
        self.assertEqual(p["tracks"], replay["tracks"])
        self.assertEqual(replay["config"]["policy"], "replay")
        old = build_legacy(self.opts)
        self.assertEqual(old["record"]["version"], "cs-v1")
        self.assertEqual(old["record"]["players"], ["B11"] * 4)
        self.assertEqual(old["tracks"], build(self.opts, old["record"])["tracks"])
        mixed = build(dict(self.opts, policy="mixed"))
        self.assertEqual(mixed["record"]["players"], ["CS2", "B10", "base", "B11"])
        self.assertEqual(mixed["record"]["wall"], p["record"]["wall"])
        for rule in ("sc", "cs-v1"):
            with self.assertRaises(ValueError):
                build(dict(self.opts, rule=rule, policy="CS2"))

    def test_cs2_special_events(self):
        for seed, expected in [(13, "SEA"), (40, "CANNON"), (65, "PAIR"), (99, "HU")]:
            with self.subTest(seed=seed):
                p = build(dict(self.opts, seed=seed))
                events = p["events"]
                self.assertIn(expected, [e["action"] for e in events])
                if seed == 99:
                    self.assertGreaterEqual(sum(e["action"] == "HU" for e in events), 2)
                ids = [i for e in events if e["action"] in ("DRAW", "DEAL", "PAIR", "BIRD")
                       and not e.get("sea") for i in e["tiles"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertEqual(sum(p["record"]["scores"]), 0)

    def test_repeat(self):
        a = build(self.opts)
        b = build(self.opts)
        self.assertEqual(a, b)
        c = build(dict(self.opts, camera=88))
        self.assertEqual(a["record"], c["record"])
        self.assertEqual(a["tracks"], c["tracks"])
        self.assertFalse(np.allclose(Performance(a).view(12), Performance(c).view(12)))
        d = build(dict(self.opts, motion=33))
        self.assertEqual(a["record"], d["record"])
        self.assertNotEqual(a["holds"], d["holds"])
        e = build(dict(self.opts, seed=95))
        self.assertNotEqual(a["record"]["wall"], e["record"]["wall"])
        f = build(dict(self.opts, light="warm", room="home"))
        self.assertEqual(a["tracks"], f["tracks"])

    def test_both_rules(self):
        for rule in ["cs", "sc"]:
            record = json.loads(
                (ROOT / "brain/fixtures/regional" / f"{rule}.json").read_text()
            )
            plan = build(dict(self.opts, rule=rule), record)
            self.assertEqual(len(plan["tracks"]), 108)
            self.assertEqual(len(set(plan["config"]["cast"])), 4)
            anim = Performance(plan)
            self.assertEqual(plan["events"][-1]["action"], "END")
            for event in plan["events"]:
                self.assertTrue(np.isfinite(anim.view(event["time"])).all())
                for k in event["tiles"]:
                    self.assertTrue(np.isfinite(anim.state(k, event["time"])[2]).all())
            if rule == "cs":
                first = next(e for e in plan["events"] if e["action"] == "PENG")
                self.assertEqual(first["tiles"][0], 49)
                self.assertEqual(anim.state(49, first["end"] + 0.1)[:2], (0, "meld"))
            if rule == "sc":
                self.assertIn("SWAP", [e["action"] for e in plan["events"]])
                self.assertEqual(
                    sum(e["action"] in ("SELF", "HU") for e in plan["events"]), 3
                )
            record["scores"][0] += 1
            with self.assertRaises(ValueError):
                build(dict(self.opts, rule=rule), record)

    def test_robbed_upgrade_then_normal_draw(self):
        p = build(dict(self.opts, rule="sc", seed=42134))
        events = p["events"]
        i = next(i for i, e in enumerate(events) if e["action"] == "ROB")
        self.assertEqual(
            [e["action"] for e in events[i - 1 : i + 3]], ["OFFER", "ROB", "HU", "DRAW"]
        )
        self.assertEqual(events[i - 1]["tiles"], events[i]["tiles"])
        self.assertFalse(events[i + 2]["tail"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            build(dict(self.opts, cast=[1, 1, 2, 3]))
        self.assertEqual(window({"duration": 60}, "small", 56, 10)["frames"], 60)
        self.assertEqual(window({"duration": 60}, "full", 0, 0)["frames"], 1800)
        with self.assertRaises(ValueError):
            window({"duration": 60}, "proof", 60, 1)

    def test_whole_game_missing_backs(self):
        check_back_visibility(0, 0)
        check_back_visibility(112, 9)
        with self.assertRaisesRegex(ValueError, "牌背"):
            check_back_visibility(112, 0)

    def test_scoring(self):
        ref = [
            dict(
                time=2 * i,
                code="W9",
                seat=i % 4,
                seen=4 if i < 4 else 0,
                partial=4 if i < 4 else 0,
            )
            for i in range(5)
        ]
        pred = [ref[1], ref[0], ref[0], dict(ref[2], code="B3"), ref[4]]
        tally = score(ref, pred)
        self.assertEqual(tally["missed_visible"], 1)
        self.assertEqual(tally["counts"]["duplicate"], 1)
        self.assertEqual(tally["counts"]["out_of_order"], 1)
        self.assertEqual(tally["counts"]["wrong"], 1)
        self.assertEqual(tally["counts"]["recovered_or_inferred"], 1)
        self.assertEqual(tally["correct_fraction"], 0.5)


if __name__ == "__main__":
    unittest.main()

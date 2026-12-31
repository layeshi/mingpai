"""Regional development records must fail closed and never use an unseen action."""

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
from external.changsha import compare_prefix
from external.exam import judge, own_view, paired, play, replay, validate_sources, wall
from external.sichuan import action_id
from regional_exam import review, summarize
from regional_reports import ARCHIVE, catalog, checked

BINARY = Path(sys.argv.pop(1))


class RegionalExam(unittest.TestCase):
    def test_cs2_requires_the_new_judge(self):
        for rule in ("cs", "sc"):
            with self.assertRaises(ValueError):
                play(BINARY, rule, wall(5), "CS2", 0)
        game = play(BINARY, "cs-v2", wall(5), "CS2", 0)
        self.assertEqual(replay(BINARY, game)["scores"], game["scores"])
        result = review(BINARY, game)
        self.assertEqual(result["reviewer"], "CS2")
        self.assertTrue(result["views"][0])
        self.assertTrue(all(v["actual"] == v["brain"] for v in result["views"][0]))

    def test_replay(self):
        for rule in ("cs", "cs-v2", "sc"):
            game = play(BINARY, rule, wall(2), "B10", 0)
            report = replay(BINARY, game)
            self.assertEqual(report["scores"], game["scores"])
            self.assertEqual(len(report["views"]), 4)
            for s, steps in enumerate(report["views"]):
                for step in steps:
                    self.assertGreater(len(step["legal"]), 1)
                    self.assertIn(step["brain"], step["legal"])
                    self.assertIn(step["actual"], step["legal"])
                    self.assertNotIn("wall", step)
            for key in ("wall", "moves", "scores", "ledger"):
                bad = copy.deepcopy(game)
                bad[key] = []
                with self.assertRaises(ValueError):
                    replay(BINARY, bad)
            bad = copy.deepcopy(game)
            bad["moves"][0][0] = None
            with self.assertRaises(ValueError):
                replay(BINARY, bad)

    def test_sources(self):
        game = play(BINARY, "cs", wall(4), "B10", 0)
        for key, value in [
            ("split", "sealed"),
            ("rule", "mcr"),
            ("authorized", False),
            ("origin", ""),
            ("kind", "unknown"),
            ("wall", [0] * 108),
        ]:
            with self.assertRaises(ValueError):
                validate_sources([{**game, key: value}])
        with self.assertRaises(ValueError):
            validate_sources([game, {**game, "id": "other"}])
        with self.assertRaises(ValueError):
            validate_sources([game, {**game, "wall": wall(5)}])

    def test_hidden(self):
        for rule, policy in (
            (r, p)
            for r in ("cs", "sc")
            for p in ("B11", "B12", "B13", "B14", "B15")
            if p != "B15" or r == "sc"
        ):

            def observe(tiles, rule=rule, policy=policy):
                with judge(BINARY, rule, tiles, policy, 0) as advance:
                    step = advance()
                    if rule == "cs":
                        step = advance(["PASS"] * 4)
                    return own_view(step, 0), step["players"][0]["brain"]

            for seed in range(5):
                tiles = wall(seed)
                before = observe(tiles)
                tiles[13:52] = reversed(tiles[13:52])
                self.assertEqual(observe(tiles), before)
                tiles[53:] = reversed(tiles[53:])
                self.assertEqual(observe(tiles), before)

    def test_changsha(self):
        tiles = wall(23)
        deal = {"kind": "deal", "payload": {"debug_state": {}}}
        with self.assertRaisesRegex(ValueError, "缺少手牌"):
            compare_prefix(BINARY, tiles, [deal])
        with self.assertRaisesRegex(ValueError, "余墙"):
            compare_prefix(BINARY, [], [deal])
        ids = [4 * t + tiles[:i].count(t) for i, t in enumerate(tiles)]
        hands = [ids[i : i + 13] for i in range(0, 52, 13)]
        hands[0].append(ids[52])
        deal["payload"]["debug_state"]["hands"] = hands
        outcome = compare_prefix(
            BINARY,
            tiles,
            [deal, {"kind": "gang", "actor": 0, "payload": {"draw": [2, 3]}}],
        )
        self.assertFalse(outcome["prefix"])
        self.assertIn("gang", outcome["stop"])

    def test_action_ids(self):
        self.assertEqual(action_id("GANG W1", {"phase": "PLAY"}), 82)
        self.assertEqual(action_id("GANG W1", {"phase": "DRAW", "hand": "4"}), 27)
        self.assertEqual(action_id("GANG W1", {"phase": "DRAW", "hand": "1"}), 54)
        self.assertEqual(action_id("LACK T", {}), 87)
        self.assertEqual(action_id("PLAY B1", {}), 9)

    def test_archives(self):
        for folder in ARCHIVE.glob("*-*"):
            if not folder.is_dir():
                continue
            report = checked(folder)
            rows = [
                json.loads(x) for x in (folder / "walls.jsonl").read_text().splitlines()
            ]
            count = report["summary"]["walls"]
            self.assertEqual(summarize(rows, count), report["summary"])
            rows[0]["pairs"][0]["a"]["peak_us"] = 500001
            with self.assertRaisesRegex(ValueError, "超时"):
                summarize(rows, count)
            rows[0]["pairs"].pop()
            with self.assertRaisesRegex(ValueError, "轮座"):
                summarize(rows, count)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "trial"
            shutil.copytree(ARCHIVE / "cs-4", folder)
            (folder / "walls.jsonl").write_text("")
            self.assertIn("error", catalog(root)[-1])
            with self.assertRaisesRegex(ValueError, "停用"):
                catalog(root, "本机 · trial")

    def test_controls(self):
        for rule in ("cs", "sc"):
            a = paired(BINARY, rule, wall(8), "B11", "B11")
            self.assertEqual([x["delta"] for x in a], [0] * 4)
            frozen = paired(BINARY, rule, wall(8), "B12", "B12")
            self.assertEqual([x["delta"] for x in frozen], [0] * 4)
            b = paired(BINARY, rule, wall(9), "B11", "B10")
            c = paired(BINARY, rule, wall(9), "B10", "B11")
            self.assertEqual([x["delta"] for x in b], [-x["delta"] for x in c])


if __name__ == "__main__":
    unittest.main()

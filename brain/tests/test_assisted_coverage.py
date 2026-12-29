"""A skipped prompt costs one attempt. Never replace the automatic denominator."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from assisted_coverage import effect


class Assisted(unittest.TestCase):
    def test_skip_lost_and_restored(self):
        original = {(1, 2): True, (1, 3): False, (2, 4): False}
        self.assertIsNone(effect(original, original, 0)["per_attempt"])
        self.assertEqual(effect(original, original, 1)["per_attempt"], 0)
        current = {(1, 2): False, (1, 3): True, (2, 4): True}
        r = effect(original, current, 2)
        self.assertEqual((r["valid"], r["plays"], r["per_attempt"]), (2, 3, 0.5))
        self.assertEqual(len(r["lost"]), 1)
        with self.assertRaises(ValueError):
            effect(original, {(1, 2): True}, 1)
        with self.assertRaises(ValueError):
            effect(original, current, 0)

    def test_legacy_false_interval_is_rejected_without_consuming_a_fact(self):
        import subprocess

        from public_audit import checked_inputs, observations, tracks, HOME, ROOT
        from public_observer import ENABLED

        if not (ROOT / "build/v184/new/sealed").exists():
            self.skipTest("需要本机历史录像观测")
        # V18.4 accepted a mistaken interval confirmation at 1740862 and
        # exposed an incorrect recommendation. Exercise the actual V21 API.
        program = r"""
const Book = require("./web/desktop_resume");
const b = new Book(), assert = require("node:assert/strict");
for (const line of require("node:fs").readFileSync(0,"utf8").trim().split("\n"))
  b.ingest(JSON.parse(line));
b.rule="cs-v1";
const p=b.plays().at(-1);
const snapshot=()=>b.decision(p.key,"cs-v1","");
const before=snapshot();
const gap=before.record.gaps.find(x=>x.reason.startsWith("弃牌间隔较长"));
assert.ok(gap && before.blocked);
assert.throws(()=>b.confirmInterval(p.key,"cs-v1","",gap.start,gap.frame), /长沙需逐手核对/);
assert.equal(b.edits.size,0);
assert.equal(snapshot().blocked,before.blocked);
assert.ok(!snapshot().view);
"""
        found = set()
        for game, item in checked_inputs(True):
            if game["seed"] not in (1640169, 1740862):
                continue
            raw, _ = tracks(game, item)
            subprocess.run(
                ["node", "-e", program],
                cwd=HOME,
                input=observations(raw, ENABLED)[0],
                check=True,
            )
            found.add(game["seed"])
        self.assertEqual(found, {1640169, 1740862})

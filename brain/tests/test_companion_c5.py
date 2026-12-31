"""C5 contracts. In-memory synthetic data only, no blind inputs or trained networks."""
import gzip
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from brain.vision.companion import blind_eval as c5


class BlindContracts(unittest.TestCase):
    def test_seal_before_decode(self):
        obj = {"synthetic": {"live_turns": [{"reason": "test"}]}}
        blob = gzip.compress(c5.canonical(obj))
        digest = hashlib.sha256(blob).hexdigest()
        with patch.object(Path, "read_bytes", return_value=blob), patch.object(
                Path, "read_text", return_value=digest+"\n"):
            self.assertEqual(c5.unseal(), (obj, digest))
            with patch.object(Path, "read_bytes", return_value=blob+b"!"), self.assertRaisesRegex(
                    ValueError, "digest mismatch"):
                c5.unseal()
        with patch.object(Path, "read_bytes", return_value=blob), patch.object(
                Path, "read_text", side_effect=FileNotFoundError), self.assertRaises(FileNotFoundError):
            c5.unseal()

    def test_frozen_split_and_overlap(self):
        games = [dict(clip=str(i), wall=str(i), rule="cs-v1", group=k, video_path="fake.mp4")
                 for i, k in enumerate(["rounds"]*4 + ["repeat"]*4 + ["stress"]*2)]
        m = dict(BLIND_CS=games, pool_walls=list(range(170)), v07_train=list(range(180, 200)))
        meta = dict(train_walls=["train"], calibration_walls=["cal"])
        with patch.object(c5.manifest, "load_manifest", return_value=m) as load, patch.object(
                c5, "receipts", return_value={}), patch.object(c5, "sha", return_value="dummy"), patch.object(
                Path, "read_bytes", side_effect=lambda: c5.canonical(meta)), patch.object(c5, "save"):
            self.assertEqual(len(c5.freeze()["disjoint"]), 10)
            load.assert_called_once_with(include_blind_paths=True)
            for key in meta:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "overlap"):
                    meta[key].append("2")
                    c5.freeze()
                meta[key].pop()
            games[0]["group"] = "repeat"
            with self.assertRaisesRegex(ValueError, "split"):
                c5.freeze()

    def test_inclusive_gates(self):
        self.assertEqual(len(c5.LIMITS), 8)
        self.assertTrue(all(g["passed"] for g in c5.gates(c5.LIMITS).values()))
        for k, limit in c5.LIMITS.items():
            delta = .0001 if k in ("call_fp_rate", "illegal_play_rate", "peak_rss_mb") else -.0001
            self.assertFalse(c5.gates({**c5.LIMITS, k: limit+delta})[k]["passed"])

    def test_canonical_prefix_includes_alerts_and_history(self):
        p = dict(live_turns=[{"b": 1, "a": i} for i in range(4)],
                 live_calls=[{"frame": 1}, {"frame": 3}])
        engine = SimpleNamespace(trace={i: dict(live=row) for i, row in enumerate(p["live_turns"])},
                                 live_calls=p["live_calls"])
        expected = c5.canonical([p["live_turns"][:3], [{"frame": 1}]])
        self.assertEqual(c5.c4._bytes(engine, 2), expected)
        engine.live_calls.clear()
        self.assertNotEqual(c5.c4._bytes(engine, 2), expected)

    def test_single_read_physical_sampling_and_audit(self):
        hand = "B3 B4 B7 B7 B8 T6 T7 T7 T8 W1 W1 W2 W4 W9".split()
        view = dict(rule="cs-v1", missing="", hand=hand, melds=[[], [], [], []], rivers=[[], ["B7"], [], []])
        game = dict(clip="fixture", group="rounds", video_path="fake/video.mp4")
        events = [dict(action="PLAY", time=0, end=.2, seat=1, tiles=[20], code="B7"),
                  dict(action="DRAW", time=.6, end=.8, seat=0, tiles=[13], code="W9"),
                  dict(action="PLAY", time=1.2, end=1.4, seat=0, tiles=[0], code="B3")]
        data = dict(config=dict(rule="cs", seat=0), video=dict(format=[64, 36, 5], frames=7), events=events)
        frames = []
        for f in range(7):
            tiles = [dict(id=i, seat=0, zone="hand" if i < 13 or f >= 4 else "moving",
                          code=c, in_frame=1, visible=int(i < 13)) for i, c in enumerate(hand)]
            tiles.append(dict(id=20, seat=1, zone="river", code="B7", visible=1, in_frame=1))
            frames.append(c5.canonical(dict(frame=f, t_ms=200*f, tiles=tiles)))
        live = dict(status="play", decision_frame=5, source_frame=4, confidence=.9, reason="test",
                    discard="W9", view=view)
        pred = dict(live_turns=[{}]*5+[live, {}], offline_turns=[{}]*5+[
            dict(deadline_frame=5, discard="B3", view=view), {}], heals=[4],
            autonomous_turns=[dict(start_frame=3, discard="W9", last_frame=5)],
            live_calls=[dict(frame=1, tile="B7", from_seat=1, calls=["PENG"], confidence=.9)])
        b10 = dict(best="B3", choices=[dict(code=c, distance=1, draws={}) for c in hand])
        with patch.object(Path, "read_bytes", return_value=c5.canonical(data)) as read, patch(
                "builtins.open", return_value=io.BytesIO(b"\n".join(frames))) as opened, patch.object(
                c5.metrics.lesson, "compare", return_value=b10):
            result = c5.score(game, pred)
            read.assert_called_once()
            opened.assert_called_once_with(Path("fake/frames.jsonl"), "rb")
        score = result["score"]
        self.assertEqual((score["group"], score["cohort"]), ("regular", "rounds"))
        self.assertEqual((score["call_hits"], score["legal_plays"], score["optimal_matches"]), (1, 1, 0))
        self.assertEqual(score["offline_b10_optimal_rate"], 1)
        self.assertEqual(score["turns"][0]["visibility"], "occluded")
        self.assertTrue(score["turns"][0]["healed"])
        onset, = result["autonomous"]
        self.assertEqual(onset["lead"], 2)
        self.assertTrue(onset["legal"])
        self.assertFalse(onset["in_hand_at_onset"])
        self.assertEqual(c5.metrics._summary([score])["conditional_optimal_rate"], 0)
        for rows in (score["turns"], score["calls"]):
            with patch.object(Path, "open", return_value=io.StringIO()):
                c5.table(Path("fake.csv"), rows)
        groups = {k: score for k in c5.GROUPS}
        summary = dict(BLIND_CS=groups, prefix_checks=[], gates=c5.gates(c5.LIMITS), passed=False,
                       runtime=dict(frames=7, elapsed_s=1, live_ms_per_frame=1, ms_per_frame=2,
                                    peak_rss_mb=3, child_peak_rss_mb=1),
                       autonomous_turns=c5.c4.autonomous_turn_metrics([result]), receipts={}, strict_history={})
        report = c5.report(summary, dict(arms={c5.c4.FULL: groups}), score["turns"], score["calls"])
        self.assertIn("occluded", report)
        self.assertIn("0/6", report)

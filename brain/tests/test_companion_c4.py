"""C4 tests use synthetic hands and pixel streams. No locked file is required."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from brain.vision.companion import eval_runner as runner, vision_v24 as v
from brain.vision.companion.engine import CompanionEngine, FacePosterior, WINDOW, smooth_offline


def frame(engine, hand=(), melds=(), river=None):
    # Include geometry: a consumed river tile must no longer authorize a draw.
    tiles = []
    for zone, offset, codes in (("hand", 0, hand), ("meld", 50, melds)):
        for index, code in enumerate(codes):
            x = index * 30
            tiles.append(dict(id=offset + index, code=code, zone=zone, seat=0,
                              quad=[[x, 0], [x+24, 0], [x+24, 32], [x, 32]]))
    if river:
        seat, code = river
        tiles.append(dict(id=100 + engine.last, code=code, zone="river", seat=seat))
    return engine.step(engine.last + 1, None, {"tiles": tiles})


class OpeningClaim(unittest.TestCase):
    def test_short_then_clean_and_second_claim(self):
        hand = "W1 W2 W4 W6 W8 T2 T3 T3 B5 B6 B9".split()
        for source, tile, group in [(2, "T8", ["T8"] * 3), (3, "B2", ["B1", "B2", "B3"])]:
            with self.subTest(source=source):
                e = CompanionEngine()
                frame(e, hand[:6], river=(source, tile))
                self.assertFalse(e.standing_hand)
                short = frame(e, hand[:-1], group)
                self.assertEqual(short["status"], "glimpse_request")
                self.assertEqual(e.melds[0], [group])
                self.assertEqual(e.expected, 10)
                self.assertFalse(e.rivers[source])
                clean = frame(e, hand, group)
                self.assertEqual(clean["status"], "play")
                self.assertEqual(e.active_hand, sorted(hand))
                self.assertIn(clean["discard"], hand)
                frame(e, river=(0, hand[-1]))
                self.assertEqual(e.standing_hand, sorted(hand[:-1]))
                frame(e, river=(1, "T3"))
                rest = [c for c in hand[:-1] if c != "T3"]
                second = frame(e, rest, group + ["T3"] * 3)
                self.assertEqual(e.expected, 7)
                self.assertEqual(e.active_hand, sorted(rest))
                self.assertIn(second["discard"], rest)
                frame(e, river=(0, rest[-1]))
                self.assertEqual(e.standing_hand, sorted(rest[:-1]))

    def test_strip_only_and_missing_source(self):
        e = CompanionEngine()
        frame(e, river=(3, "T5"))
        group = ("T4", "T5", "T6")
        e._meld(e.last, 0, [], [group], [])
        self.assertFalse(e.active_hand or e.standing_hand)
        self.assertEqual(e.expected, 10)
        cards = "W1 W2 W4 W6 W8 T2 T3 T3 B5 B6".split()
        frame(e, cards, group)
        self.assertEqual(e.standing_hand, sorted(cards))
        e = CompanionEngine()
        frame(e, cards[:5], group)
        frame(e, cards[:6], group)
        self.assertEqual(e.melds[0], [list(group)])
        self.assertFalse(e.active_hand)

    def test_short_second_claim_from_unknown_hand(self):
        e = CompanionEngine()
        frame(e, river=(2, "T2"))
        frame(e, (), ["T2"] * 3)
        frame(e, river=(0, "T9"))
        frame(e, river=(1, "B1"))
        frame(e, river=(2, "T1"))
        frame(e, river=(3, "W3"))
        cards = "B2 B5 B7 T4 T6 W5 W6 W8".split()
        shown = ["T2"] * 3 + ["W2", "W3", "W4"]
        self.assertIsNone(frame(e, cards[:-1], shown)["discard"])
        self.assertEqual(e.expected, 7)
        self.assertIn(frame(e, cards, shown)["discard"], cards)
        self.assertEqual(e.active_hand, sorted(cards))

    def test_incomplete_wrong_side_or_illegal_group(self):
        for seat, group in [(3, ["T3", "T4"]), (1, ["T2", "T3", "T4"]),
                            (3, ["T2", "T3", "T6"])]:
            e = CompanionEngine()
            frame(e, river=(seat, "T3"))
            frame(e, (), group)
            self.assertEqual(e.expected, 13)
            self.assertFalse(e.active_hand)


class PublicCorrections(unittest.TestCase):
    def test_provisional_triplet_needs_legal_corroborated_run(self):
        for source in (1, 2):
            e = CompanionEngine()
            frame(e, river=(source, "B4"))
            e.table.plays[-1].empty = 1
            strip = ("B3", "B4", "B5")
            def observe(cards, lines=()):
                tiles = [dict(id=30+i, code=c, zone="meld", seat=3)
                         for i, c in enumerate(cards)]
                # The synthetic strip is a second channel independent of
                # face classification. Use fresh IDs for the clear view.
                if lines:
                    for t in tiles:
                        t["id"] += 10
                old_step = e.vision.step
                def evidence(*args):
                    zones, strips, anchors = old_step(*args)
                    strips[3].extend(lines)
                    return zones, strips, anchors
                with patch.object(e.vision, "step", evidence):
                    return e.step(e.last + 1, None, {"tiles": tiles})

            observe(["B4", "B4"])
            earlier = observe(["B4", "B4"])
            self.assertTrue(e.packs[0].provisional)
            observe(["B4"], [strip])
            self.assertEqual(e.melds[3], [["B4"] * 3])
            observe(strip, [strip])
            expected = list(strip) if source == 2 else ["B4"] * 3
            self.assertEqual(e.melds[3], [expected])
            self.assertEqual(earlier["view"]["melds"][3], [["B4"] * 3])
            self.assertEqual(e.rivers[source], [])
            self.assertEqual(len(e.packs), 1)
            self.assertEqual(smooth_offline(e, [2])[0]["view"]["melds"][3], [expected])

    def test_boundary_river_requires_repeated_evidence(self):
        e = CompanionEngine()
        tile = dict(id=17, zone="river", seat=3, code="T9", zone_score=.7,
                    score=.9, seat_score=.92, quad=[[10, 10], [40, 10], [40, 50], [10, 50]])
        e.step(0, None, {"tiles": [tile]})
        self.assertFalse(e.table.plays)
        e.step(1, None, {"tiles": [tile]})
        self.assertEqual(e.rivers[3], ["T9"])


class Fusion(unittest.TestCase):
    def test_occluded_new_edge_requires_two_distinct_strong_reads(self):
        hand = "B1 B3 B4 B8 T1 T1 T4 T8 T9 W1 W3 W6 W7".split()
        e = CompanionEngine()
        frame(e, hand)
        frame(e, river=(3, "T9"))
        standing = [dict(zone="hand", seat=0, code=c, id=i,
                         quad=[[i*30, 0], [i*30+24, 0], [i*30+24, 32], [i*30, 32]])
                    for i, c in enumerate(hand) if i != 1]
        p = np.zeros(28)
        p[v.CODES.index("W9")], p[-1] = .98, .02
        for shade in (10, 10, 50):
            draw = dict(zone="hand", seat=0, id=42, code=None, score=.56, probs=p.tolist(),
                        state="occluded", quality=.9, patch=np.full((12, 12), shade, np.uint8),
                        quad=[[390, 0], [414, 0], [414, 32], [390, 32]])
            result = e.step(e.last + 1, None, {"tiles": standing + [draw]})
            if shade == 10:
                self.assertIsNone(result["discard"])
        self.assertEqual(e.active_hand, sorted(hand + ["W9"]))
        self.assertIn(result["discard"], e.active_hand)
        # A camera cut changes every ID. Two reads alone no longer suffice.
        e = CompanionEngine()
        frame(e, hand)
        frame(e, river=(3, "T9"))
        shifted = [dict(t, id=t["id"] + 50) for t in standing]
        for shade in (20, 60, 100):
            draw["patch"] = np.full((12, 12), shade, np.uint8)
            result = e.step(e.last + 1, None, {"tiles": shifted + [draw]})
            if shade < 100:
                self.assertIsNone(result["discard"])
        self.assertIn(result["discard"], hand + ["W9"])

    def test_changed_standing_hand_does_not_start_turn_after_cut_or_sort(self):
        cards = "W1 W2 W4 W6 W8 T2 T3 T3 B5 B6 B9 B7 T8".split()
        for opening in (False, True):
            e = CompanionEngine()
            frame(e, cards)
            if not opening:
                frame(e, river=(3, "T9"))
            new = cards[1:] + ["W9"]
            for _ in range(3):
                tiles = [dict(zone="hand", seat=0, code=c, id=40+i,
                              quad=[[30*i, 0], [30*i+24, 0], [30*i+24, 32], [30*i, 32]])
                         for i, c in enumerate(new)]
                self.assertIsNone(e.step(e.last + 1, None, {"tiles": tiles})["discard"])
            self.assertFalse(e.autonomous_turns)
            self.assertIn(frame(e, cards + ["W9"])["discard"], cards + ["W9"])

    def test_calibrated_all_states_dedup_and_window(self):
        im = np.full((100, 180, 3), 100, np.uint8)
        tiles = []
        for i, state in enumerate(("clear", "uncertain", "small", "occluded")):
            x = 15 + i * 34
            tiles.append(dict(id=i, quad=[[x, 0], [x+26, 0], [x+26, 40], [x, 40]],
                              zone="hand", seat=0, surface="face", state=state))
        probs = np.zeros((4, 28))
        probs[:, 0], probs[:, -1] = .8, .2
        with patch.object(v.FacesV24Net, "classify", return_value=probs):
            v._classify(im, tiles, object.__new__(v.FacesV24Net))
        engine = CompanionEngine(strip=False, action=False)
        for i in range(WINDOW * 2):
            engine.step(i, None, {"tiles": tiles})
        self.assertEqual(len(engine.vision.pools), 4)
        for tile, pool in zip(tiles, engine.vision.pools, strict=True):
            self.assertEqual(tile["probs"], probs[0].tolist())
            self.assertEqual(tile["quality"], 0.0)
            self.assertEqual(tile["patch"].shape, (12, 12))
            self.assertEqual(sum(w > 0 for _, _, w, _ in pool.samples), 1)
            self.assertAlmostEqual(pool.samples[0][2], .45)
            self.assertLess(pool.confidence, .81)
        self.assertFalse(engine.active_hand)
        pool = FacePosterior()
        for i in range(3):
            pool.add(i, probs[0], 1.0, np.full((12, 12), i * 10, np.uint8))
        self.assertGreater(pool.confidence, .95)

    def test_real_raw_reader_and_four_network_loads(self):
        # Exercise production inference with synthetic pixels, including the
        # actual tracker, Regions and the first nine-mask action invocation.
        im = np.zeros((576, 1024, 3), np.uint8)
        def frames(path, stop):
            for i in range(stop + 1):
                yield i, im, i * 200
        old = cv2.getNumThreads()
        self.addCleanup(cv2.setNumThreads, old)
        cv2.setNumThreads(runner.THREADS)
        with patch.object(v, "_frames", frames), patch.object(
                runner.vision, "Reader", side_effect=AssertionError), patch.object(
                v, "rescore_tracks_stream", side_effect=AssertionError):
            e = runner.replay_v24("synthetic.mp4", stop=8)
        self.assertIsInstance(e.vision.reader, v.FinderV24Net)
        self.assertIsInstance(e.vision.reader.faces_net, v.FacesV24Net)
        self.assertCountEqual(e.onnx_loads, [p.name for p in (*runner.V24.values(), *runner.V23.values())])
        self.assertEqual(e.vision.stats["raw_frames"], 9)
        self.assertEqual(len(e.vision.action.ms), 1)
        original = cv2.dnn.readNetFromONNX
        with self.assertRaisesRegex(ValueError, "out-of-arm"), runner._network_audit(runner.FULL):
            cv2.dnn.readNetFromONNX(str(runner.LEGACY_ROI))
        self.assertIs(original, cv2.dnn.readNetFromONNX)


class PairedAudit(unittest.TestCase):
    def test_denominators_and_gates(self):
        entries = runner.games("DEV_CS")
        arms, controls, _, _ = runner._controls(entries, runner.receipts(entries))
        self.assertEqual(tuple(arms), runner.LIVE[:5])
        self.assertEqual(len(runner.LIVE), 7)
        with self.assertRaisesRegex(ValueError, "schema"):
            runner.validate_ablation(dict(dataset="DEV_CS", mode="ablation", arms=arms), {})
        self.assertEqual(arms["c2_live"]["all"]["total_opponent_discards"], 282)
        with self.assertRaises(ValueError):
            runner.verify_pairing(entries, controls[::-1])
        scores = {k: v for k, (_, v) in runner.DEV_LIMITS.items()}
        self.assertEqual(len(scores), 8)
        self.assertTrue(all(g["passed"] for g in runner.dev_gates(scores).values()))
        for k, (op, value) in runner.DEV_LIMITS.items():
            changed = dict(scores, **{k: value + (.001 if op == "<=" else -.001)})
            self.assertFalse(runner.dev_gates(changed)[k]["passed"])
        with self.assertRaises(ValueError):
            runner.dev_gates(dict(scores, call_recall=float("nan")))

    def test_lock_precedes_io(self):
        with patch.object(Path, "read_bytes", side_effect=AssertionError), patch.object(
                cv2, "VideoCapture", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                runner.run_c4("BLIND_CS")
            with self.assertRaises(ValueError):
                runner.games("BLIND_CS")
            with self.assertRaises(ValueError):
                runner.evaluate((dict(locked=True), {}, runner.FULL))
            with self.assertRaises(ValueError):
                runner.replay_v24(runner.manifest.BLIND / "never.mp4")
            with self.assertRaises(ValueError):
                runner.replay_v24("synthetic.mp4", tracks="unexpected.gz")

    def test_canonical_prefix_includes_calls(self):
        e = CompanionEngine()
        frame(e)
        prior = runner._bytes(e, 0)
        e.live_calls.append({"frame": 1})
        self.assertEqual(prior, runner._bytes(e, 0))
        e.live_calls.append({"frame": 0})
        self.assertNotEqual(prior, runner._bytes(e, 0))
        self.assertEqual(json.loads(runner._bytes(e, 0))[1], [{"frame": 0}])


if __name__ == "__main__":
    unittest.main()

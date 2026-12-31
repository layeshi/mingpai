"""C1 contracts. Blind metadata is handled exclusively inside load_manifest."""
from collections import Counter
from copy import deepcopy
import json
import unittest

from brain.vision.companion import baseline, manifest, metrics
from brain.vision.tiles import lesson


def board():
    return dict(rule="cs-v1", missing="",
                hand="B3 B4 B7 B7 B8 T6 T7 T7 T8 W1 W1 W2 W4 W9".split(),
                rivers=[[], [], [], []], melds=[[], [], [], []])


def sample(n=1):
    view = board()
    b10 = lesson.compare(view)
    turns, live = [], []
    for i in range(n):
        frame = 10 * (i+1)
        turns.append(dict(deadline_frame=frame, gt_view=view, played_tile="W1",
                          b10_applicable=True, gt_b10=b10))
        live.append(dict(status="play", discard=b10["best"], decision_frame=frame,
                         source_frame=frame-1, view=deepcopy(view), confidence=1., reason="test"))
    truth = dict(clip="fixture", cohort="A", group="regular", turns=turns, call_opportunities=[])
    return truth, metrics.CompanionGamePrediction(live_turns=live, live_calls=[])


class ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = manifest.load_manifest()

    def test_splits_and_paths(self):
        m = self.m
        self.assertEqual([len(m[k]) for k in ("TRAIN_CAL_CS", "TRAIN_CAL_VISION", "DEV_CS",
                                               "BLIND_CS", "v07_train", "pool_walls")],
                         [50, 106, 36, 10, 20, 170])
        self.assertEqual(Counter(g["group"] for g in m["TRAIN_CAL_CS"]), dict(regular=34, stress=16))
        self.assertEqual(Counter(g["group"] for g in m["DEV_CS"]), dict(regular=30, stress=6))
        self.assertEqual(Counter(g["cohort"] for g in m["DEV_CS"]), dict(A=10, B=10, C_heldout_24=16))
        self.assertEqual(sum(len(g["turns"]) for g in m["TRAIN_CAL_CS"]), 142)
        train, dev, blind = ({g["wall"] for g in m[k]}
                             for k in ("TRAIN_CAL_VISION", "DEV_CS", "BLIND_CS"))
        self.assertFalse(dev & (train | set(m["v07_train"])))
        self.assertFalse(blind & (set(m["pool_walls"]) | set(m["v07_train"])))
        manifest.validate_disjoint(m)
        for split, wall in (("BLIND_CS", next(iter(dev))), ("DEV_CS", next(iter(train))),
                            ("BLIND_CS", m["v07_train"][0])):
            changed = deepcopy(m)
            changed[split][0]["wall"] = wall
            with self.assertRaises(ValueError):
                manifest.validate_disjoint(changed)
        changed = deepcopy(m)
        changed["DEV_CS"][0]["tracks_path"] += ".missing"
        with self.assertRaises(ValueError):
            manifest.validate_disjoint(changed)

    def test_lock_cannot_be_lifted_by_path_opt_in(self):
        for include in (False, True):
            m = manifest.load_manifest(include_blind_paths=include)
            for g in m["BLIND_CS"]:
                self.assertEqual(set(g), {"clip", "group", "wall", "rule", "locked", "video_path"})
                self.assertIs(g["locked"], True)
                self.assertEqual(g["rule"], "cs-v1")
                self.assertEqual(bool(g["video_path"]), include)
                with self.assertRaisesRegex(ValueError, "unlocked"):
                    metrics.extract_game_truth(g)
                with self.assertRaisesRegex(ValueError, "unlocked"):
                    baseline._evaluate(g)
            m["BLIND_CS"][0]["locked"] = False
            with self.assertRaises(ValueError):
                manifest.validate_disjoint(m)

    def test_every_dev_deadline_and_response(self):
        count, opps, actions = 0, 0, Counter()
        for game in self.m["DEV_CS"]:
            truth = metrics.extract_game_truth(game)
            self.assertEqual([t["deadline_frame"] for t in truth["turns"]],
                             [t["frame"] for t in game["turns"]])
            for turn in truth["turns"]:
                self.assertIn(turn["played_tile"], turn["gt_view"]["hand"])
                self.assertTrue(turn["b10_applicable"])
                self.assertEqual(turn["gt_b10"]["policy"], "B10")
                count += 1
            for opp in truth["call_opportunities"]:
                self.assertLessEqual(opp["landing_frame"], opp["window_end_frame"])
                self.assertEqual(len(opp["gt_viewer_hand"]) + 3*len(opp["gt_viewer_melds"]), 13)
                if action := opp["actual_viewer_action"]:
                    actions[action] += 1
                    self.assertIn(action, opp["legal_calls"])
                opps += 1
        self.assertEqual((count, opps), (107, 282))
        self.assertEqual(actions, {"CHI": 19, "PENG": 18, "HU": 13})
        changed = deepcopy(self.m["DEV_CS"][0])
        changed["turns"][0]["frame"] += 1
        with self.assertRaisesRegex(ValueError, "deadlines"):
            metrics.extract_game_truth(changed)


class LegacyCallsTest(unittest.TestCase):
    def test_pinghu_and_melds(self):
        base = "W1 W2 W3 W4 W5 W6 B2 B3 B4 T7 T8 T9".split()
        for rank in "123456789":
            eye = "B" + rank
            self.assertEqual("HU" in metrics.legal_calls(base + [eye], [], 1, eye), rank in "258")
        self.assertIn("HU", metrics.legal_calls(base[3:] + ["B5"], [base[:3]], 2, "B5", 0))
        self.assertNotIn("HU", metrics.legal_calls(base[3:] + ["B9"], [base[:3]], 2, "B9"))

    def test_big_hands_and_gold_only_exception(self):
        for hand in ("W1 W1 W1 W1 W3 W3 B6 B6 T3 T3 T7 T7 B9",
                     "W1 W1 W1 B3 B3 B3 T1 T1 T1 W6 W6 W6 T9",
                     "W1 W2 W3 W2 W3 W4 W4 W5 W6 W6 W7 W8 W9"):
            cards = hand.split()
            self.assertIn("HU", metrics.legal_calls(cards, [], 2, cards[-1]))
        # All 2/5/8 but neither seven pairs nor four groups and an eye.
        hand = "W2 W2 W2 W5 W5 B2 B2 B5 B5 T5 T5 T8 T8".split()
        self.assertNotIn("HU", metrics.legal_calls(hand, [], 2, "B8"))
        pungs = "B3 B3 B3 T1 T1 T1 W6 W6 W6 T9".split()
        self.assertNotIn("HU", metrics.legal_calls(pungs, [["W1", "W2", "W3"]], 1, "T9"))
        self.assertIn("HU", metrics.legal_calls(pungs, [["W1"]*4], 1, "T9", locked=True))

    def test_chi_peng_gang_and_wall(self):
        for seat in (1, 2, 3):
            for pair in (["W1", "W2"], ["W2", "W4"], ["W4", "W5"]):
                self.assertEqual("CHI" in metrics.legal_calls(pair, [], seat, "W3"), seat == 3)
        self.assertNotIn("CHI", metrics.legal_calls(["T9", "B1"], [], 3, "B2"))
        self.assertEqual(metrics.legal_calls(["W1"]*2, [], 1, "W1"), {"PENG"})
        hand = ["W1"]*3 + ["W2", "W3"]
        self.assertEqual(metrics.legal_calls(hand, [], 3, "W1"), {"CHI", "PENG", "GANG"})
        self.assertFalse(metrics.legal_calls(hand, [], 3, "W1", 0))
        self.assertFalse(metrics.legal_calls(hand, [], 3, "W1", locked=True))
        with self.assertRaises(ValueError):
            metrics.legal_calls(hand, [], 0, "W1")


class EvaluatorTest(unittest.TestCase):
    def test_stream_gates_pending_frames_and_no_backdating(self):
        lines, old, new = [], [], []
        hand = board()["hand"]
        for f in range(5):
            # A pause at frame 0, ready at 1, pending at 2, discard reported at 3.
            cards = hand if f < 2 else hand[:-1]
            changes = ([dict(kind="discard", seat=3, code="B7", t_ms=200, reported_ms=600)]
                       if f == 3 else [])
            memory = dict(items=[dict(zone="hand", code=c) for c in cards],
                          turn=dict(state="ready" if f < 2 else "pending"))
            lines.append(json.dumps(dict(frame=f, reset=False, segment=1, memory=memory,
                                         changes=changes)))
            cs = dict(blocked="pending" if not f else "", rivers=[[], [], [], []],
                      melds=[[], [], [], []])
            old.append(dict(frame=f, cs=cs))
            new.append(dict(frame=f, hand=cards, cs=cs,
                            gates={"": dict(comparison_allowed=f == 1)}))
        streams, alerts, _ = baseline._streams(lines, old, new)
        short, prior_alerts, _ = baseline._streams(lines[:3], old[:3], new[:3])
        self.assertFalse(prior_alerts)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["frame"], 3)
        self.assertIn("PENG", alerts[0]["calls"])
        for arm, stream in streams.items():
            self.assertEqual(short[arm], stream[:3])
            self.assertEqual(stream[0]["status"], "glimpse_request" if arm.endswith("strict") else "play")
            self.assertEqual(stream[2]["decision_frame"], 1)
            self.assertEqual(stream[2]["discard"], "W9")
            self.assertEqual(stream[3]["status"], "glimpse_request")

    def test_meld_residue_and_face_substitution(self):
        truth, pred = sample()
        t, p = truth["turns"][0], pred["live_turns"][0]
        t["gt_view"]["melds"][0].append(["B2", "B3", "B4"])
        t["gt_view"]["hand"] = t["gt_view"]["hand"][2:-1]
        t["gt_b10"] = lesson.compare(t["gt_view"])
        p["view"]["hand"].pop()
        p.update(status="glimpse_request", discard=None)
        row = metrics.score_game(truth, pred)["turns"][0]
        self.assertEqual(row["root_cause"], "public_meld_error")
        self.assertEqual(row["extra_tiles"], ["B3", "B4"])
        p["view"]["hand"][0] = "W3"
        self.assertEqual(metrics.score_game(truth, pred)["turns"][0]["root_cause"], "hand_wrong_tile")

    def test_invalid_contract(self):
        for value in (float("nan"), -1, 1.1, True):
            truth, pred = sample()
            pred["live_turns"][0]["confidence"] = value
            with self.assertRaises(ValueError):
                metrics.score_game(truth, pred)
        truth, pred = sample()
        pred["live_turns"][0]["view"]["rule"] = "sc-v1"
        with self.assertRaises(ValueError):
            metrics.score_game(truth, pred)

    def test_causality_and_alignment(self):
        for d, s in ((11, 9), (9, 10), (0, -1), (9.5, 9)):
            truth, pred = sample()
            pred["live_turns"][0].update(decision_frame=d, source_frame=s)
            with self.assertRaisesRegex(ValueError, "noncausal"):
                metrics.score_game(truth, pred)
        truth, pred = sample()
        pred["live_turns"].clear()
        with self.assertRaises(ValueError):
            metrics.score_game(truth, pred)
        truth, pred = sample()
        del pred["live_turns"][0]["discard"]
        with self.assertRaises(ValueError):
            metrics.score_game(truth, pred)

    def test_legality_and_b10(self):
        truth, pred = sample(5)
        p = pred["live_turns"]
        self.assertEqual(p[0]["discard"], "W9")
        p[1]["discard"] = "B7"  # same shanten, 20 outs versus 24
        p[2]["discard"] = "W1"  # worse shanten, more draws
        p[3]["discard"] = "T9"  # absent
        p[4].update(status="glimpse_request", discard=None)
        s = metrics.score_game(truth, json.loads(json.dumps(pred)))
        self.assertEqual((s["legal_plays"], s["illegal_plays"], s["glimpse_requests"]), (3, 1, 1))
        self.assertEqual((s["optimal_matches"], s["zero_shanten_loss_count"]), (1, 2))
        self.assertEqual(s["turns"][1]["ukeire_loss"], 4)
        self.assertEqual(s["turns"][2]["shanten_delta"], 1)
        self.assertAlmostEqual(s["mean_ukeire_loss"], 4/3)
        self.assertEqual(s["illegal_play_rate"], 1/4)
        self.assertEqual(s["illegal_play_rate_all"], 1/5)
        self.assertEqual(s["legal_playable_coverage"], 3/5)
        self.assertEqual(s["conditional_optimal_rate"], 1/4)
        self.assertEqual(s["conditional_zero_shanten_rate"], 2/4)
        self.assertEqual(s["unconditional_optimal_rate"], 1/5)
        self.assertEqual(s["legal_only_optimal_rate"], 1/3)

    def test_public_multisets(self):
        gt = board()
        gt["rivers"][0] = ["W1", "W1"]
        gt["melds"][3] = [["B1", "B2", "B3"]]
        got = deepcopy(gt)
        got["rivers"][0].pop()
        self.assertAlmostEqual(metrics.public_f1(got, gt), 8/9)
        got["rivers"][2] = ["W1"]
        self.assertAlmostEqual(metrics.public_f1(got, gt), 8/10)
        got["melds"][3] = []
        got["rivers"][3] = ["B1", "B2", "B3"]
        self.assertAlmostEqual(metrics.public_f1(got, gt), 2/10)
        self.assertEqual(metrics.public_f1(board(), board()), 1)

    def test_persistence_and_pooled_rates(self):
        truth, pred = sample(4)
        for i in (0, 1, 3):
            pred["live_turns"][i]["view"]["rivers"][3].append("T9")
        s = metrics.score_game(truth, pred)
        self.assertEqual([r["persistence_turns"] for r in s["turns"]], [2, 1, 0, 1])
        self.assertEqual(s["mean_persistence_turns"], 4/3)
        self.assertEqual(s["healed_next_turn_rate"], 1/2)
        self.assertEqual(s["board_exact_rate"], 1/4)
        self.assertEqual(s["hand_exact_rate"], 1)
        other, perfect = sample()
        other.update(cohort="B", group="stress")
        summary = metrics.aggregate_scores([s, metrics.score_game(other, perfect)])
        self.assertEqual(summary["all"]["board_exact_rate"], 2/5)
        self.assertEqual(summary["all"]["errors_with_followup"], 2)
        self.assertEqual(summary["A_regular"]["total_turns"], 4)
        self.assertEqual(summary["stress"]["total_turns"], 1)
        self.assertEqual(summary["B_stress"]["games"], 1)

    def test_offline_is_separate_and_skips_kong(self):
        truth, pred = sample(2)
        truth["turns"][1].update(b10_applicable=False, gt_b10=None, b10_skip_reason="self_kong_lock")
        pred["live_turns"][0]["view"]["hand"].pop()
        pred["live_turns"][0].update(status="glimpse_request", discard=None)
        pred["offline_turns"] = [dict(view=board(), discard="W9", deadline_frame=f) for f in (20, 10)]
        s = metrics.score_game(truth, pred)
        self.assertEqual(s["hand_exact_rate"], .5)
        self.assertEqual(s["b10_applicable_turns"], 1)
        self.assertEqual(s["unconditional_optimal_rate"], 0)
        for k in ("hand_exact_rate", "board_exact_rate", "public_f1", "b10_optimal_rate"):
            self.assertEqual(s["offline_" + k], 1)
        pred["offline_turns"].pop()
        with self.assertRaises(ValueError):
            metrics.score_game(truth, pred)

    def test_calls_deduplication_latency_and_spurious(self):
        truth, pred = sample()
        truth["call_opportunities"] = [
            dict(event_index=i, from_seat=3, tile="B3", landing_frame=f, window_end_frame=f+3,
                 legal_calls=legal) for i, (f, legal) in enumerate(
                     [(10, ["PENG", "CHI"]), (20, ["PENG"]), (30, []), (40, ["HU"])])]
        def alert(f, calls, seat=3, tile="B3"):
            return dict(frame=f, calls=calls, from_seat=seat, tile=tile, confidence=.7)
        pred["live_calls"] = [
            alert(9, ["CHI"]), alert(11, ["CHI"]), alert(23, ["PENG"]),
            alert(30, ["HU"]), alert(31, ["CHI"]), alert(38, ["HU"]),
            alert(40, ["HU"], 1), alert(41, ["HU"], tile="B4"), alert(44, ["HU"])]
        s = metrics.score_game(truth, pred)
        self.assertEqual(s["call_recall"], 2/3)
        self.assertEqual(s["call_exact_set_recall"], 1/3)
        self.assertEqual(s["call_fp_on_negative"], 1)
        self.assertEqual(s["call_fp_rate"], 1)
        self.assertEqual(s["spurious_calls"], 4)
        self.assertEqual(s["mean_call_latency_frames"], 1)
        pred["live_calls"][0]["source_frame"] = 10
        with self.assertRaises(ValueError):
            metrics.score_game(truth, pred)


if __name__ == "__main__":
    unittest.main()

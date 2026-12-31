"""All inputs to the live engine are observations. No deadline or game metadata."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from brain.vision.companion.engine import (
    CODES,
    CompanionEngine,
    FacePosterior,
    Slot,
    project_board,
    smooth_offline,
)
from brain.vision.tiles import lesson

REST = ["W1", "W2", "W4", "W5", "W6", "B2", "B2", "B3", "B4", "T7", "T8", "T9", "B5"]


def tile(i, code, zone="hand", seat=0, **kw):
    return dict(id=i, code=code, zone=zone, seat=seat, **kw)


def hand(codes=REST):
    return [tile(i, c) for i, c in enumerate(codes)]


def pack(seat, codes):
    return [tile(200 + i, c, "meld", seat) for i, c in enumerate(codes)]


def play(seat, code, i=100, **kw):
    return tile(i, code, "river", seat, **kw)


def step(engine, tiles, image=None):
    f = engine.last + 1
    return engine.step(f, image, {"frame": f, "t_ms": f * 200, "tiles": tiles})


def soft(code, score):
    p = np.zeros(28)
    p[CODES.index(code)], p[-1] = score, 1 - score
    return p.tolist()


class CompanionC2(unittest.TestCase):
    def test_full_wall_with_repeated_out_of_view_draws(self):
        # Observation-level endurance fixture, no pixel or policy-quality claims.
        # 108 copies minus 52 initial tiles and 2 birds leaves 54 draws.
        from random import Random

        e = CompanionEngine()
        remaining = list(CODES) * 4
        rest = REST.copy()
        for c in rest:
            remaining.remove(c)
        Random(721).shuffle(remaining)
        step(e, hand(rest))
        rivers = [[], [], [], []]
        public = []
        missed = {8, 24, 44}
        for n, draw in enumerate(remaining[:54]):
            seat = n % 4
            discard = draw
            if seat == 0:
                if n in missed:
                    # The hidden draw replaces a different standing tile.
                    discard = next(c for c in rest if c != draw)
                    rest.remove(discard)
                    rest.append(draw)
                    for _ in range(12):
                        self.assertIsNone(step(e, [])["discard"])
                else:
                    result = step(e, hand(rest + [draw]))
                    self.assertEqual(result["view"]["hand"], sorted(rest + [draw]))
                    self.assertIn(result["discard"], rest + [draw])
            public.append(play(seat, discard, 100 + n))
            rivers[seat].append(discard)
            self.assertIsNone(step(e, public)["discard"])
            for _ in range(2):
                step(e, hand(rest))
            self.assertEqual(e.rivers, rivers)
            self.assertEqual(e.standing_hand, sorted(rest))
        self.assertEqual(e.wall_remaining, 0)
        self.assertEqual(len(e.hand.heals), len(missed))
        self.assertEqual(len(e.autonomous_turns), 14 - len(missed))

    def test_soft_draw_reject_and_noise(self):
        e = CompanionEngine()
        step(e, hand())
        for _ in range(12):
            noise = tile(99, None, state="uncertain", probs=[1 / 28] * 28)
            self.assertEqual(step(e, hand() + [noise])["status"], "glimpse_request")
        self.assertEqual(len(e.vision.images), 10)
        for p in (0.75, 0.76, 0.78):
            draw = tile(88, None, state="uncertain", probs=soft("T2", p))
            result = step(e, hand() + [draw])
            if p < 0.78:
                self.assertEqual(result["status"], "glimpse_request")
        self.assertEqual(result["status"], "play")
        self.assertEqual(e.active_hand, sorted(REST + ["T2"]))
        self.assertIn(result["discard"], e.active_hand)
        self.assertEqual(len(e.autonomous_turns), 1)
        pool = FacePosterior()
        for f in range(30):
            pool.add(f, soft("T2", 0.75), 0.5, np.ones((32, 32, 3), np.uint8))
        self.assertLess(pool.confidence, 0.88)
        with self.assertRaises(ValueError):
            pool.add(31, [1] * 27)

    def test_look_up_calls(self):
        ready = ["W1", "W2", "W3", "W4", "W5", "W6", "B2", "B3", "B4", "T7", "T8", "T9", "B5"]
        for start, seat, c, call in [
            (ready, 2, "B5", "HU"),
            (REST, 1, "B2", "PENG"),
            (REST, 3, "W3", "CHI"),
        ]:
            with self.subTest(call=call):
                e = CompanionEngine()
                step(e, hand(start))
                for _ in range(12):
                    step(e, hand(start[:5]))
                step(e, [play(seat, c)])
                self.assertIn(call, e.live_calls[0]["calls"])
                self.assertEqual(e.standing_hand, sorted(start))
                self.assertFalse(e.active_hand)

    def test_partial_draw_with_two_occluded_standing_tiles(self):
        e = CompanionEngine()
        step(e, hand())
        result = step(e, hand()[:-2] + [tile(72, "T2")])
        self.assertEqual(result["status"], "play")
        self.assertEqual(e.active_hand, sorted(REST + ["T2"]))

    def test_self_claim(self):
        for seat, c, pair in [(3, "W3", ["W1", "W2"]), (2, "B2", ["B2", "B2"])]:
            with self.subTest(seat=seat):
                e = CompanionEngine()
                step(e, hand())
                step(e, [play(seat, c)])
                rest = REST.copy()
                for x in pair:
                    rest.remove(x)
                # Deliberately change track IDs when the hand is rearranged.
                group = sorted(pair + [c])
                result = step(e, [tile(30 + i, x) for i, x in enumerate(rest)] + pack(0, group))
                self.assertEqual(e.melds[0], [group])
                self.assertEqual(e.rivers[seat], [])
                self.assertEqual(e.expected, 10)
                self.assertEqual(e.active_hand, sorted(rest))
                self.assertEqual(result["status"], "play")
                self.assertEqual(step(e, [play(0, rest[0], 101)])["status"], "glimpse_request")
                self.assertFalse(e.active_hand)
                self.assertEqual(e.standing_hand, sorted(rest[1:]))

    def test_no_wrong_side_chi_or_unwitnessed_claim(self):
        for seat in (1, 2, 3):
            e = CompanionEngine()
            step(e, hand())
            step(e, [play(seat, "W3")])
            for _ in range(2):
                step(e, hand()[2:] + (pack(0, ["W3"]) if seat != 3 else []))
            if seat != 3:
                step(e, hand()[2:] + pack(0, ["W1", "W2", "W3"]))
            self.assertFalse(e.melds[0])
            self.assertFalse(e.active_hand)

    def test_heal_after_missed_draw_and_independent_smoother(self):
        e = CompanionEngine()
        step(e, hand())
        before = step(e, [])
        self.assertEqual(before["status"], "glimpse_request")
        step(e, [play(0, REST[0])])
        rest = REST[1:] + ["T2"]
        step(e, hand(rest))
        self.assertEqual(e.standing_hand, sorted(rest))
        second = step(e, hand(rest + ["T3"]))
        self.assertEqual(second["status"], "play")
        self.assertEqual(second["view"]["hand"], sorted(rest + ["T3"]))
        self.assertEqual(second["view"]["rivers"][0], [REST[0]])
        frozen = deepcopy(e.trace)
        (first,) = smooth_offline(e, [1])
        self.assertEqual(first["view"]["hand"], sorted(REST + ["T2"]))
        self.assertEqual(first["view"]["rivers"][0], [])
        self.assertEqual(first["discard"], lesson.compare(first["view"])["best"])
        self.assertEqual(e.trace, frozen)
        self.assertEqual(e.trace[1]["live"]["status"], "glimpse_request")

    def test_pong_kong(self):
        e = CompanionEngine()
        step(e, [play(1, "T1")])
        step(e, pack(2, ["T1"] * 3))
        self.assertEqual(e.melds[2], [["T1"] * 3])
        for _ in range(4):
            step(e, [])
        step(e, pack(2, ["T1"] * 4))
        self.assertEqual(e.melds[2], [["T1"] * 3])
        step(e, pack(2, ["T1"] * 4))
        self.assertEqual(e.melds[2], [["T1"] * 4])
        self.assertFalse(e.rivers[1])
        self.assertEqual(step(e, hand(REST + ["T2"]))["status"], "play")
        pre, post = smooth_offline(e, [6, 7])
        self.assertEqual(len(pre["view"]["melds"][2][0]), 3)
        self.assertEqual(len(post["view"]["melds"][2][0]), 4)

    def test_second_pong_does_not_upgrade_first_on_one_frame(self):
        e = CompanionEngine()
        step(e, [play(1, "B9")])
        step(e, pack(3, ["B9"] * 3))
        step(e, [play(3, "W1", i=101)])
        step(e, [play(0, "T8", i=102)])
        step(e, pack(3, ["B9"] * 4))
        step(e, pack(3, ["B9"] * 3))
        for _ in range(3):
            step(e, pack(3, ["B9"] * 3 + ["T8"] * 3))
        self.assertEqual(e.melds[3], [["B9"] * 3, ["T8"] * 3])
        self.assertIsNone(e.packs[0].upgrade)
        self.assertEqual(e.rivers, [[], [], [], ["W1"]])

    def test_strip_and_faces_count_once_and_stale_evidence_expires(self):
        e = CompanionEngine()
        step(e, pack(2, ["W4"] * 3))
        kong = ("W4",) * 4
        e.vision.reader = object()
        strips = {s: [kong] if s == 2 else [] for s in range(4)}
        with patch.object(e.vision, "_networks", return_value=strips):
            step(e, pack(2, kong), np.zeros((32, 32, 3), np.uint8))
        self.assertEqual(len(e.melds[2][0]), 3)
        step(e, [])
        step(e, [])
        step(e, pack(2, kong))
        self.assertEqual(len(e.melds[2][0]), 3)
        step(e, [])
        step(e, pack(2, kong))
        self.assertEqual(len(e.melds[2][0]), 4)

    def test_map_protects_hand_and_groups(self):
        melds = [[], [["T1"] * 3], [], []]
        cards = REST + ["T1"]
        r = Slot(0, 0, seat=3, code="T1", confidence=0.98)
        view = project_board(cards, melds, [r])
        self.assertFalse(view["rivers"][3])
        self.assertEqual(view["hand"], sorted(cards))
        self.assertEqual(view["melds"], melds)
        self.assertIn(lesson.compare(view)["best"], cards)
        old = Slot(1, 2, seat=2, code="T1", confidence=0.99, empty=3)
        view = project_board(REST, melds, [old, r])
        self.assertEqual(view["rivers"], [[], [], [], ["T1"]])

    def test_rotation_and_reappearance(self):
        e = CompanionEngine()
        step(e, hand())
        step(e, [play(2, "T2")])
        wrong = play(1, "W3", 101, seat_score=0.58)
        step(e, [wrong])
        self.assertEqual(e.rivers[3], ["W3"])
        self.assertEqual(e.live_calls[0]["calls"], ["CHI", "HU"])
        for _ in range(12):
            step(e, [])
        step(e, [wrong])
        step(e, [])
        step(e, [play(3, "W3", 102)])
        self.assertEqual(len(e.live_calls), 1)
        self.assertEqual(len(e.table.plays), 2)

    def test_registered_negative_evidence_and_late_read(self):
        e = CompanionEngine(action=False, strip=False)
        image = np.full((160, 240, 3), (55, 120, 34), np.uint8)

        def square(x, y):
            return [[x, y], [x + 18, y], [x + 18, y + 18], [x, y + 18]]

        anchors = [
            tile(500 + i, None, "wall", None, quad=square(x, y), surface="back")
            for i, (x, y) in enumerate(
                [(10, 10), (80, 10), (190, 10), (10, 100), (90, 125), (200, 105), (175, 65), (20, 60)]
            )
        ]
        river = play(3, None, quad=square(95, 65), probs=soft("W3", 0.65))
        step(e, anchors + [river], image)
        self.assertFalse(e.rivers[3])
        river["probs"] = soft("W3", 0.999)
        step(e, anchors + [river], image)
        self.assertEqual(e.rivers[3], ["W3"])
        step(e, anchors, image)
        self.assertEqual(e.table.plays[0].empty, 2)
        step(e, anchors + pack(0, ["W1", "W2", "W3"]), image)
        self.assertFalse(e.live_calls)

    def test_causal_prefix(self):
        rows = [hand(), [play(3, "W3")], hand()[2:] + pack(0, ["W1", "W2", "W3"])]

        def run(suffix):
            e = CompanionEngine()
            for ts in rows + suffix:
                step(e, ts)
            return e.trace[2]["live"], [a for a in e.live_calls if a["frame"] <= 2]

        self.assertEqual(run([]), run([[play(0, "B2", 120)], hand()]))
        self.assertEqual(run([]), run([[], hand(REST + ["T2"])]))

    def test_corrected_own_landing_rebuilds_rest_before_next_draw(self):
        e = CompanionEngine()
        step(e, hand(REST + ["T3"]))
        step(e, [play(0, "W1", confidence=0.96)])
        # One recovered ID was attached to a different face at landing.
        for _ in range(2):
            step(e, [play(0, "T3")])
        self.assertEqual(e.rivers[0], ["T3"])
        self.assertEqual(e.standing_hand, sorted(REST))
        self.assertTrue(e.hand.heals)
        self.assertEqual(step(e, hand(REST + ["W8"]))["view"]["hand"], sorted(REST + ["W8"]))

    def test_partial_post_view_identifies_draw(self):
        e = CompanionEngine()
        step(e, hand())
        step(e, [])
        step(e, [play(0, "W1")])
        for _ in range(3):
            step(e, [tile(25, "T2"), tile(24, "T9")])
        self.assertEqual(e.standing_hand, sorted(REST[1:] + ["T2"]))
        self.assertEqual(smooth_offline(e, [1])[0]["view"]["hand"], sorted(REST + ["T2"]))
        self.assertFalse(e.active_hand)

    def test_late_meld_consumes_only_matching_origin(self):
        e = CompanionEngine()
        step(e, [play(1, "W3")])
        step(e, [play(2, "T5", 101)])
        for _ in range(15):
            step(e, [])
        step(e, pack(2, ["W2", "W3", "W4"]))
        self.assertEqual(e.rivers, [[], [], ["T5"], []])
        self.assertEqual(e.melds[2], [["W2", "W3", "W4"]])
        self.assertEqual(e.trace[0]["live"]["view"]["rivers"][1], ["W3"])

    def test_viewer_kong_requires_replacement_and_locks_policy(self):
        e = CompanionEngine()
        start = REST[:-3] + ["T2"] * 3
        step(e, hand(start))
        step(e, [play(2, "T2")])
        step(e, hand(start[:-3]) + pack(0, ["T2"] * 4))
        self.assertEqual(e.standing_hand, sorted(start[:-3]))
        self.assertEqual(e.melds[0], [["T2"] * 4])
        self.assertFalse(e.active_hand)
        self.assertTrue(e.locked)
        self.assertEqual(step(e, hand(start[:-3] + ["B9"]))["status"], "glimpse_request")

    def test_viewer_pending_upgrade_pauses_without_permanent_lock(self):
        e = CompanionEngine()
        step(e, hand())
        step(e, [play(1, "B2")])
        cards = [c for c in REST if c != "B2"]
        pong = pack(0, ["B2"] * 3)
        kong = pack(0, ["B2"] * 4)
        self.assertEqual(step(e, hand(cards) + pong)["status"], "play")
        self.assertIsNone(step(e, kong)["discard"])
        for _ in range(2):
            self.assertIsNone(step(e, pong)["discard"])
        self.assertFalse(e.locked)
        self.assertEqual(step(e, pong)["status"], "play")
        self.assertIsNone(step(e, kong)["discard"])
        self.assertIsNone(step(e, kong)["discard"])
        self.assertTrue(e.locked)

    def test_distinct_tiles_and_revealed_birds(self):
        e = CompanionEngine()
        self.assertEqual(step(e, hand() + [hand()[0]])["status"], "glimpse_request")
        step(e, [play(0, "B5")])
        for _ in range(11):
            step(e, hand())
        a = play(1, "B2", 102, quad=[[10, 10], [30, 10], [30, 30], [10, 30]])
        b = play(1, "T2", 103, quad=[[40, 10], [60, 10], [60, 30], [40, 30]])
        a["score"] = 0.6
        step(e, [a])
        step(e, [a, b])
        self.assertFalse(e.live_calls)

    def test_exposed_track_does_not_turn_into_draw(self):
        e = CompanionEngine()
        step(e, hand())
        step(e, [play(2, "B2")])
        after = [x for x in REST if x != "B2"]
        group = pack(0, ["B2"] * 3)
        step(e, hand(after) + group)
        step(e, hand(after) + group)
        step(e, [play(0, "B3", 101)])
        after.remove("B3")
        step(e, [play(1, "T1", 102)])
        step(e, [play(2, "T2", 103)])
        step(e, [play(3, "T3", 104)])
        result = step(e, hand(after) + [tile(200, "B2")])
        self.assertEqual(result["status"], "glimpse_request")

    def test_motion_window_includes_empty_rows(self):
        e = CompanionEngine(strip=False, soft=False)
        image = np.zeros((160, 240, 3), np.uint8)
        for _ in range(10):
            step(e, [], image)
        self.assertEqual(len(e.vision.motion), 9)
        self.assertEqual(len(e.vision.action.ms), 2)

    def test_future_read_rejected(self):
        e = CompanionEngine()
        result = step(e, hand() + [tile(99, "T2", read_frames=[1])])
        self.assertEqual(result["status"], "glimpse_request")
        with self.assertRaises(ValueError):
            e.step(0, None, {"frame": 0, "tiles": []})


if __name__ == "__main__":
    unittest.main()

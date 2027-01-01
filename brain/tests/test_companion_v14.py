"""Deterministic anonymous frames for the opt-in long-game engine."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from brain.vision.companion.engine import WINDOW, Slot
from brain.vision.companion.kongs import KongEngine
from brain.vision.companion.long_game import LongGameEngine
from brain.vision.companion_v14 import regress
from brain.vision.companion_viewer import source
from brain.vision.companion_viewer.presenter import Presenter


def tile(ident, code, zone="hand", seat=0, x=None):
    t = dict(id=ident, code=code, zone=zone, seat=seat, state="clear")
    if x is not None:
        t["quad"] = [[x-9, 50], [x+9, 50], [x+9, 74], [x-9, 74]]
    return t


def cards(codes, start=10, x=None):
    return [tile(start+i, c, x=None if x is None else x+20*i) for i, c in enumerate(codes)]


def step(e, tiles):
    return e.step(e.last + 1, None, dict(tiles=tiles))


def action(e, kind, seat=0, contact=None):
    f = e.last + 1
    e.vision.actions.append(dict(frame=f, contact=f if contact is None else contact,
                                 kind=kind, seat=seat, score=.99))


def pack(e, seat, group):
    e._commit(0, seat, tuple(group), None, 0, ())


REST = "B5 T4 W6 W7 W8".split()
OPENING = "B1 B2 B3 B5 B5 T2 T5 T7 T9 W1 W3 W5 W9".split()


def claim_setup(code="T1", seat=2, rest=None, *, empty=0):
    e = LongGameEngine()
    pack(e, 0, ("B7", "B8", "B9"))
    pack(e, 0, ("W2", "W3", "W4"))
    e.hand.rest = sorted(rest or [code, code, *REST])
    e.hand.opening_complete = True
    e.table.plays.append(Slot(0, 0, seat=seat, code=code, confirmed=0, empty=empty, ids={80}))
    return e


def exposed(n=3, code="T1"):
    return [tile(i, code, "hand" if i < n else "meld") for i in range(3)]


def take(e):
    action(e, "claim_river_to_meld")
    action(e, "contribute_hand_to_meld")


class Conservation(unittest.TestCase):
    def test_fourth_copy_in_run_does_not_upgrade_a_pung(self):
        for owner in (1, 2):
            with self.subTest(run_seat=owner):
                e = LongGameEngine()
                pack(e, owner, ("B2", "B3", "B4"))
                pack(e, 1, ["B3"] * 3)
                for f in range(4):
                    step(e, [tile(i, "B3", "meld", 1) for i in range(4)])
                    self.assertEqual(e.melds[1][-1], ["B3"] * 3)
                    self.assertIsNone(e.packs[-1].upgrade)
                    self.assertLessEqual(max(e._public().values()), 4)
                e._meld(4, 1, [], [("B3",) * 4], [])
                e._meld(5, 1, [], [("B3",) * 4], [])
                slot = Slot(6, 6, code="B4", seat=2, confirmed=6)
                e._commit(7, 3, ("B3", "B4", "B5"), slot, 7, ())
                self.assertIsNone(slot.taken)
                self.assertEqual(len(e.packs), 2)
                self.assertEqual(e._public()["B3"], 4)

    def test_provisional_correction_cannot_spend_a_fifth_copy(self):
        e = LongGameEngine()
        pack(e, 2, ["W3"] * 4)
        slot = Slot(0, 0, seat=0, code="W2", confirmed=0)
        e.table.plays.append(slot)
        e._commit(1, 1, ("W2",) * 3, slot, 1, (), provisional=True)
        group = ("W1", "W2", "W3")
        zones, _, _ = e.vision.step(2, None, dict(tiles=[tile(i, c, "meld", 1)
                                                         for i, c in enumerate(group)]))
        e._meld(2, 1, zones["meld"], [group], [])
        self.assertEqual(e.melds[1], [["W2"] * 3])
        self.assertEqual(e._public()["W3"], 4)

    def test_legal_upgrade_needs_two_frames(self):
        e = LongGameEngine()
        pack(e, 1, ["W2"] * 3)
        four = [tile(i, "W2", "meld", 1) for i in range(4)]
        step(e, four)
        self.assertEqual(len(e.melds[1][0]), 3)
        step(e, four)
        self.assertEqual(e.melds[1], [["W2"] * 4])
        self.assertEqual(e.packs[0].upgrade, 1)


class OwnClaims(unittest.TestCase):
    def test_unwitnessed_pung_retains_full_edge_until_delayed_contribution(self):
        e = claim_setup(empty=None)
        slot = e.table.plays[-1]
        step(e, [])
        action(e, "claim_river_to_meld")
        step(e, cards(REST[:2]))
        step(e, exposed() + cards(REST))
        self.assertFalse(e.active_hand)
        for _ in range(WINDOW + 1):
            step(e, cards(REST[:2]))
        self.assertIsNone(slot.taken)
        action(e, "contribute_hand_to_meld")
        step(e, [tile(4, slot.code)] + cards(REST))
        self.assertIsNone(slot.empty)
        self.assertEqual(len(e.melds[0]), 3)
        self.assertEqual(e.melds[0][-1], [slot.code] * 3)
        self.assertEqual((slot.taken, e.packs[-1].start, e.packs[-1].confirmed), (1, 1, e.last))
        self.assertEqual(e.active_hand, sorted(REST))
        self.assertEqual(e.trace[e.last]["visible"], sorted(REST))
        for ident in (0, 1, 2, 4):
            self.assertGreaterEqual(e.exposed[ident, slot.code], 2)

    def test_unwitnessed_edge_pung_needs_both_actions_and_missing_river_tile(self):
        for pickup, contribution, present in ((False, False, False), (True, False, False),
                                              (False, True, False), (True, True, True)):
            with self.subTest(pickup=pickup, contribution=contribution, present=present):
                e = claim_setup(empty=None)
                slot = e.table.plays[-1]
                e.table.slots.append(slot)
                river = [tile(80, slot.code, "river", slot.seat)] if present else []
                step(e, [])
                if pickup:
                    action(e, "claim_river_to_meld")
                if contribution:
                    action(e, "contribute_hand_to_meld")
                for visible in (REST[:2], REST):
                    step(e, exposed() + cards(visible) + river)
                    self.assertIsNone(slot.taken)
                    self.assertFalse(e.active_hand)
                    self.assertEqual(e.trace[e.last]["visible"], sorted(visible))
                self.assertEqual(slot.last == e.last, present)
                self.assertEqual(len(e.melds[0]), 2)

    def test_remote_full_edge_can_precede_pickup_but_upstream_draw_remains_live(self):
        for seat in (2, 3):
            with self.subTest(seat=seat):
                e = claim_setup(seat=seat, empty=None)
                slot = e.table.plays[-1]
                step(e, [])
                step(e, exposed() + cards(REST))
                self.assertIsNone(slot.taken)
                self.assertEqual(bool(e.active_hand), seat == 3)
                self.assertTrue(all(e.exposed[i, slot.code] < 2 for i in range(3)))
                if seat == 2:
                    take(e)
                    step(e, cards(REST[:2]))
                    self.assertEqual(slot.taken, 1)
                    self.assertEqual(e.active_hand, sorted(REST))

    def test_unwitnessed_pung_rejects_expired_edge_faces(self):
        e = claim_setup(empty=None)
        slot = e.table.plays[-1]
        step(e, [])
        action(e, "claim_river_to_meld")
        step(e, exposed() + cards(REST[:2]))
        for _ in range(2 * WINDOW):
            step(e, cards(REST[:2]))
        action(e, "contribute_hand_to_meld")
        step(e, exposed()[:1] + cards(REST))
        self.assertIsNone(slot.taken)
        self.assertEqual(len(e.melds[0]), 2)

    def test_unwitnessed_pung_falls_through_with_meld_reads_and_exact_hand(self):
        # c5/45aab1155c894d95: contribution without a visible river pickup.
        e = LongGameEngine()
        slot = Slot(0, 0, seat=2, code="W9", confirmed=0, empty=None)
        e.table.plays.append(slot)
        remaining = OPENING[:-2]
        e.hand.rest = sorted(remaining + [slot.code] * 2)
        e.hand.opening_complete = True
        step(e, [])
        action(e, "contribute_hand_to_meld")
        step(e, cards(remaining[:-1]))
        self.assertIsNone(slot.taken)
        with patch.object(KongEngine, "_meld", autospec=True, side_effect=KongEngine._meld) as inherited:
            step(e, exposed(0, slot.code)[:2] + cards(remaining))
        self.assertTrue(any(call.args[2] == 0 for call in inherited.call_args_list))
        self.assertIsNone(slot.empty)
        self.assertIsNone(e._pickup)
        self.assertIsNotNone(e._contribution)
        self.assertIsNotNone(slot.taken)
        self.assertEqual(e.melds[0], [[slot.code] * 3])
        self.assertEqual(e.active_hand, sorted(remaining))
        self.assertEqual(e.trace[e.last]["visible"], sorted(remaining))

    def test_unwitnessed_pung_needs_two_partial_samples(self):
        e = claim_setup(empty=None)
        slot = e.table.plays[-1]
        step(e, [])
        take(e)
        pair = exposed(1)[:2] + cards(REST[:2])
        step(e, pair)
        self.assertIsNone(slot.taken)
        step(e, pair)
        self.assertEqual(slot.taken, 1)
        self.assertEqual(e.active_hand, sorted(REST))

    def test_new_river_slot_cannot_inherit_a_pickup_or_full_sample(self):
        e = claim_setup(empty=None)
        first = e.table.plays[-1]
        step(e, [])
        action(e, "claim_river_to_meld")
        step(e, exposed() + cards(REST[:2]))
        action(e, "discard", 3)
        step(e, [tile(81, first.code, "river", 3)])
        second = e.table.plays[-1]
        self.assertIsNot(second, first)
        action(e, "contribute_hand_to_meld")
        step(e, cards(REST[:2]))
        self.assertIsNone(second.taken)
        step(e, exposed() + cards(REST[:2]))
        self.assertIsNone(second.taken)
        self.assertIsNone(first.taken)

    def test_unwitnessed_claim_cannot_turn_a_claimed_kong_into_a_pung(self):
        e = claim_setup(rest=["T1"] * 3 + REST[:-1], empty=None)
        slot = e.table.plays[-1]
        step(e, [])
        take(e)
        step(e, exposed() + cards(REST[:-1]))
        self.assertIsNone(slot.taken)
        step(e, [tile(i, slot.code, "meld") for i in range(4)] + cards(REST[:-1]))
        self.assertEqual(e.melds[0][-1], [slot.code] * 4)
        self.assertTrue(e.locked)

    def test_split_pung_keeps_remaining_hand_and_next_play(self):
        for n in (1, 2, 3):
            with self.subTest(hand_side=n):
                e = claim_setup()
                take(e)
                result = step(e, exposed(n) + cards(REST))
                self.assertEqual(e.melds[0][-1], ["T1"] * 3)
                self.assertEqual(e.expected, 4)
                self.assertEqual(e.table.plays[-1].taken, 0)
                self.assertEqual(e.active_hand, sorted(REST))
                self.assertIn(result["discard"], REST)
                self.assertIsInstance(e.exposed, Counter)
                for i in range(3):
                    self.assertGreaterEqual(e.exposed[i, "T1"], 2)
                rest = [c for c in REST if c != "T4"]
                step(e, exposed() + cards(rest) + [tile(30, "T4", "river")])
                self.assertEqual(e.standing_hand, sorted(rest))
                self.assertEqual(e.trace[1]["visible"], sorted(rest))
                action(e, "draw")
                result = step(e, exposed() + cards(rest + ["B8"]))
                self.assertIn(result["discard"], rest + ["B8"])
                self.assertEqual(e.active_hand, sorted(rest + ["B8"]))

    def test_full_observation_precedes_contribution(self):
        e = claim_setup()
        action(e, "claim_river_to_meld")
        step(e, exposed() + cards(REST[:2]))
        self.assertEqual(e.expected, 7)
        action(e, "contribute_hand_to_meld")
        step(e, [tile(4, "T1")] + cards(REST))
        self.assertEqual(e.active_hand, sorted(REST))
        self.assertEqual(e.trace[1]["visible"], sorted(REST))

    def test_two_faces_need_corroboration_and_consistent_remainder(self):
        e = claim_setup()
        take(e)
        pair = exposed(1)[:2]
        step(e, pair + cards(["B1"]))
        step(e, pair + cards(REST[:3]))
        self.assertEqual(e.expected, 7)
        step(e, pair + cards(REST[:3]))
        self.assertEqual(e.expected, 4)
        self.assertEqual(e.active_hand, sorted(REST))

    def test_repeated_exposure_without_motion_vs_unchanged_pair(self):
        e = claim_setup()
        for _ in range(3):
            step(e, cards(["T1", "T1", *REST]))
        self.assertEqual(e.expected, 7)
        self.assertIsNone(step(e, exposed() + cards(REST))["discard"])
        self.assertFalse(e.active_hand)
        step(e, exposed() + cards(REST))
        self.assertEqual(e.active_hand, sorted(REST))

    def test_unique_chi_reserves_a_concealed_duplicate(self):
        rest = "W4 W4 W6 B5 B6 T8 T9".split()
        e = claim_setup("W5", 3, rest)
        take(e)
        faces = cards(["W4", "W5", "W6"], 0, x=30)
        left = "W4 B5 B6 T8 T9".split()
        step(e, faces + cards(left, x=200))
        self.assertEqual(e.melds[0][-1], ["W4", "W5", "W6"])
        self.assertEqual(e.trace[0]["visible"], sorted(left))
        self.assertLess(e.exposed[10, "W4"], 2)

    def test_fourth_group_rebuilds_from_repeated_boundary_pair(self):
        e = claim_setup()
        take(e)
        step(e, exposed() + cards(REST))
        step(e, cards(["B5", "W6", "W7", "W8"]) + [tile(30, "T4", "river")])
        action(e, "discard", 3)
        step(e, [tile(31, "W9", "river", 3)])
        self.assertIn("CHI", e.live_calls[-1]["calls"])
        slot = e.table.plays[-1]
        slot.empty = 3
        take(e)
        partial = [tile(31, "W9"), tile(33, "W8")] + cards(["B5", "W6"])
        step(e, partial)
        self.assertIsNone(slot.taken)
        result = step(e, partial)
        self.assertEqual(e.expected, 1)
        self.assertEqual(e.melds[0][-1], ["W7", "W8", "W9"])
        self.assertEqual(e.active_hand, ["B5", "W6"])
        self.assertIn(result["discard"], e.active_hand)
        step(e, [tile(32, "W6", "river"), tile(10, "B5")])
        self.assertEqual(e.standing_hand, ["B5"])

    def test_ambiguous_chi_does_not_choose_a_run_from_boundary_alone(self):
        e = claim_setup("T4", 3, "T2 T3 T5 T6 B1 B5 W9".split())
        take(e)
        for _ in range(3):
            step(e, cards(["T2", "T3", "T4", "B5"]))
        self.assertIsNone(e.table.plays[-1].taken)
        self.assertEqual(e.expected, 7)

    def test_no_late_repair_without_pickup(self):
        e = claim_setup()
        step(e, [tile(30, "T4", "river")])
        for _ in range(3):
            step(e, cards(["B5", "W6", "W7", "W8"]))
        self.assertIsNone(e.table.plays[0].taken)
        self.assertEqual(e.expected, 7)

    def test_skipped_seat_repairs_only_after_two_consecutive_exact_hands(self):
        for seat in (1, 2):
            with self.subTest(seat=seat):
                e = claim_setup(seat=seat, empty=None)
                slot = e.table.plays[-1]
                step(e, [])
                action(e, "discard")
                step(e, [tile(30, REST[0], "river")])
                following = e.table.plays[-1]
                self.assertEqual(following.seat, 0)
                left = REST[1:]
                for visible in (left, left[:-1], left):
                    step(e, cards(visible))
                    self.assertIsNone(slot.taken)
                before = deepcopy(e.trace)
                self.assertIsNone(step(e, cards(left))["discard"])
                self.assertEqual(e.hand.heals, [e.last])
                self.assertEqual(e.standing_hand, sorted(left))
                self.assertFalse(e.active_hand)
                self.assertEqual(e.melds[0][-1], [slot.code] * 3)
                self.assertIsInstance(e.packs[-1].start, int)
                self.assertIsInstance(slot.taken, int)
                self.assertEqual(slot.taken, e.packs[-1].start)
                self.assertLess(slot.first, slot.taken)
                self.assertLessEqual(slot.taken, following.first)
                self.assertIsNone(slot.empty)
                self.assertEqual(before, {f: e.trace[f] for f in before})

    def test_upstream_without_empty_needs_both_actions_for_late_repair(self):
        for contribution in (False, True):
            with self.subTest(contribution=contribution):
                e = claim_setup(seat=3, empty=None)
                slot = e.table.plays[-1]
                step(e, [])
                action(e, "claim_river_to_meld")
                step(e, [])
                if contribution:
                    action(e, "contribute_hand_to_meld")
                for _ in range(WINDOW + 2):
                    step(e, cards(REST[:2]))
                action(e, "discard")
                step(e, [tile(30, REST[0], "river")])
                for _ in range(2):
                    step(e, cards(REST[1:]))
                self.assertEqual(slot.taken, 1 if contribution else None)
                self.assertEqual(len(e.melds[0]), 3 if contribution else 2)

    def test_skipped_seat_does_not_consume_an_observed_river_tile(self):
        for seen_at in ("landing", "repair"):
            with self.subTest(seen_at=seen_at):
                e = claim_setup(empty=None)
                slot = e.table.plays[-1]
                e.table.slots.append(slot)
                river = [tile(80, slot.code, "river", slot.seat)]
                step(e, [])
                action(e, "discard")
                step(e, [tile(30, REST[0], "river")] + (river if seen_at == "landing" else []))
                self.assertEqual(e.table.plays[-1].seat, 0)
                step(e, cards(REST[1:]))
                step(e, cards(REST[1:]) + (river if seen_at == "repair" else []))
                self.assertIsNone(slot.taken)
                self.assertFalse(e.hand.heals)

    def test_late_repair_cannot_choose_an_ambiguous_run_or_spend_a_kong(self):
        for code, seat, rest, left in (
                ("T4", 3, "T2 T3 T5 T6 B1 B5 W9", "T5 T6 B5 W9"),
                ("T1", 2, "T1 T1 T1 T6 B1 B5 W9", "T1 T6 B5 W9")):
            with self.subTest(seat=seat):
                e = claim_setup(code, seat, rest.split(), empty=None)
                slot = e.table.plays[-1]
                step(e, [])
                take(e)
                step(e, [])
                action(e, "discard")
                step(e, [tile(30, "B1", "river")])
                self.assertEqual(e.table.plays[-1].seat, 0)
                for _ in range(2):
                    step(e, cards(left.split()))
                self.assertIsNone(slot.taken)
                self.assertEqual(len(e.melds[0]), 2)

    def test_late_repair_after_occluded_claim_has_no_retroactive_tip(self):
        e = claim_setup()
        action(e, "claim_river_to_meld")
        step(e, [])
        step(e, [tile(30, "T4", "river")])
        self.assertEqual(e.expected, 7)
        left = ["B5", "W6", "W7", "W8"]
        for visible in (left, left[:-1], left):
            self.assertIsNone(step(e, cards(visible) + [tile(4, "T1")])["discard"])
            self.assertEqual(e.expected, 7)
        before = deepcopy(e.trace)
        self.assertIsNone(step(e, cards(left) + [tile(4, "T1")])["discard"])
        self.assertEqual(e.expected, 4)
        self.assertEqual(e.standing_hand, sorted(left))
        self.assertFalse(e.active_hand)
        self.assertEqual(e.rivers[0], ["T4"])
        self.assertEqual(e.rivers[2], [])
        self.assertEqual(e.hand.heals, [5])
        self.assertEqual(before, {f: e.trace[f] for f in before})

    def test_late_complete_strip_does_not_reopen_the_previous_turn(self):
        e = claim_setup()
        action(e, "claim_river_to_meld")
        step(e, [])
        step(e, [tile(30, "T4", "river")])
        left = ["B5", "W6", "W7", "W8"]
        step(e, exposed(0) + cards(left))
        self.assertEqual(e.expected, 7)
        step(e, exposed(0) + cards(left))
        self.assertEqual(e.expected, 4)
        self.assertFalse(e.hand.pending_claim)
        action(e, "draw")
        step(e, cards(left + ["B4"]))
        self.assertNotEqual(e.hand.reason, "self claim")
        self.assertEqual(e.active_hand, sorted(left + ["B4"]))

    def test_changed_track_on_ledge_vs_new_copy_at_different_location(self):
        e = claim_setup()
        take(e)
        step(e, cards(["T1"] * 3, 0, x=30) + cards(REST, x=200))
        left = ["B5", "W6", "W7", "W8"]
        step(e, cards(left, x=200) + [tile(30, "T4", "river")])
        step(e, [tile(90, "T1", x=30)])
        self.assertEqual(e.trace[2]["visible"], [])
        action(e, "draw")
        step(e, [tile(94, "T1", x=160)] + cards(left, x=200))
        self.assertEqual(e.trace[3]["visible"], sorted(left + ["T1"]))
        self.assertEqual(e.active_hand.count("T1"), 1)

    def test_new_fourth_tile_survives_and_aligned_upgrade_works(self):
        e = claim_setup()
        take(e)
        step(e, exposed() + cards(REST))
        left = ["B5", "W6", "W7", "W8"]
        step(e, cards(left) + [tile(30, "T4", "river")])
        action(e, "draw")
        step(e, exposed() + cards(left, x=200) + [tile(42, "T1", x=300)])
        self.assertEqual(e._visible["T1"], 1)
        self.assertEqual(e.active_hand.count("T1"), 1)
        self.assertEqual(e.kong_hint, dict(form="upgrade", tile="T1"))
        row = [tile(i, "T1", "meld", x=30+i*20) for i in range(3)]
        for _ in range(2):
            step(e, row + cards(left, x=200) + [tile(42, "T1", x=90)])
        self.assertEqual(e.melds[0][-1], ["T1"] * 4)
        self.assertEqual(e.standing_hand, sorted(left))
        self.assertTrue(e.locked)


class Activation(unittest.TestCase):
    def test_early_discard_does_not_silence_next_play(self):
        e = LongGameEngine(strip=False, action=False, soft=False)
        # Pixel mode defers a newly seen recommendation for one frame.
        image = np.zeros((1, 1, 3), dtype=np.uint8)
        hand = cards(OPENING + ["W2"])

        def frames():
            action(e, "discard")
            yield 0, image, dict(tiles=[])
            action(e, "discard", contact=0)
            yield 1, image, dict(tiles=hand)
            yield 2, image, dict(tiles=hand)

        with patch.object(source.vision, "Reader"), patch.object(source.v, "FacesV24Net"), \
                patch.object(source.v, "FinderV24Net"), \
                patch.object(source.v, "raw_video_stream", return_value=frames()):
            rows = [row for row, _ in source.observations(None, e)]
        self.assertEqual([row["active"] for row in rows], [False, True, True])
        self.assertIsNone(rows[1]["best"])
        self.assertIsNone(rows[1]["action"])
        self.assertEqual(e.vision.actions, [rows[0]["action"]])
        presenter = Presenter()
        presenter.step(rows[0])
        self.assertIsNone(presenter.step(rows[1])["tip"])
        tip = presenter.step(rows[2])["tip"]
        self.assertIn(rows[2]["best"], rows[2]["board"]["hand"])
        self.assertEqual((tip["kind"], tip["tile"], tip["start"]), ("play", rows[2]["best"], 2))

    def test_preserve_discards_outside_activation_and_other_actions(self):
        hand = cards(OPENING + ["W2"])
        for was_active, active, kind, seat, contact in (
                (True, True, "discard", 0, 0), (False, False, "discard", 0, 0),
                (False, True, "discard", 0, 1), (False, True, "discard", 2, 0),
                (False, True, "draw", 0, 0)):
            with self.subTest(was_active=was_active, active=active, kind=kind, seat=seat, contact=contact):
                e = LongGameEngine()
                step(e, hand if was_active else cards(OPENING))
                self.assertEqual(bool(e.active_hand), was_active)
                action(e, kind, seat, contact)
                events = deepcopy(e.vision.actions)
                step(e, hand if active else cards(OPENING))
                self.assertEqual(bool(e.active_hand), active)
                self.assertEqual(e.vision.actions, events)


class Landings(unittest.TestCase):
    def test_sort_crossing_after_complete_standing_hand(self):
        e = LongGameEngine()
        step(e, cards(OPENING))
        self.assertEqual(e.standing_hand, sorted(OPENING))
        self.assertFalse(e.active_hand)
        action(e, "rearrange")
        for _ in range(2):
            step(e, [tile(9, "W1", "river")])
        self.assertFalse(e.table.plays)
        action(e, "discard")
        step(e, [tile(9, "W1", "river")])
        self.assertEqual(e.rivers[0], ["W1"])

    def test_immediate_empty_and_clear_hand_cancel_only_unclaimed_opening(self):
        for claimed in (False, True):
            e = LongGameEngine()
            step(e, cards(OPENING))
            wall = e.wall_remaining
            action(e, "discard")
            step(e, [tile(9, "W1", "river")])
            e.table.plays[0].empty = 2
            if claimed:
                action(e, "claim_river_to_meld", seat=2)
            step(e, cards(OPENING))
            self.assertEqual(len(e.table.plays), int(claimed))
            if not claimed:
                self.assertEqual(e.standing_hand, sorted(OPENING))
                self.assertEqual(e.wall_remaining, wall)
                self.assertIsNone(e._last_self)
                self.assertFalse(e.table.slots)
                self.assertEqual(e.trace[1]["live"]["view"]["rivers"][0], ["W1"])

    def test_simultaneous_birds_including_equal_faces(self):
        for code in ("B5", "T2"):
            e = LongGameEngine()
            e.hand.rest = OPENING.copy()
            birds = [tile(1, "B5", "river", 3), tile(2, code, "river", 3)]
            step(e, birds)
            step(e, birds[:1])
            self.assertFalse(e.table.plays)
            self.assertFalse(e.live_calls)

    def test_separate_unconfirmed_flips_and_reentry_recovery(self):
        e = LongGameEngine()
        e.hand.rest = OPENING.copy()
        step(e, [tile(1, "W1", "river", 0)])
        step(e, [tile(2, "W1", "river", 3)])
        self.assertFalse(e.table.plays)
        action(e, "discard", 3)
        step(e, [tile(2, "W1", "river", 3)])
        self.assertEqual(e.rivers[3], ["W1"])

        e = LongGameEngine()
        e.hand.rest = OPENING.copy()
        e.table.plays.append(Slot(0, 0, seat=1, code="T6", confirmed=0))
        e.hand.opening_complete = True
        for _ in range(9):
            step(e, [])
        returning = [tile(9, "W2", "river", 2), tile(10, "B5", "river", 3)]
        step(e, returning)
        step(e, returning)
        self.assertEqual([s.seat for s in e.table.plays], [1, 2, 3])
        self.assertEqual(len(e.recovered), 2)
        self.assertFalse(e.live_calls)

    def test_skip_requires_claim_or_discard_evidence(self):
        for mode in ("skip", "next", "claimed", "pickup", "discard", "return"):
            with self.subTest(mode=mode):
                e = LongGameEngine()
                e.hand.rest = OPENING.copy()
                prev = Slot(0, 0, seat=1, code="T3", confirmed=0)
                e.table.plays.append(prev)
                if mode == "claimed":
                    prev.taken = 0
                elif mode == "pickup":
                    action(e, "claim_river_to_meld", seat=3)
                elif mode == "discard":
                    action(e, "discard", seat=3)
                elif mode == "return":
                    e.returned = 0
                seat = 2 if mode == "next" else 3
                slot = Slot(1, 1, seat=seat, code="B5", confidence=.99)
                e._landing(slot, 1)
                e._alert(slot, 2)
                self.assertEqual(len(e.live_calls), int(mode != "skip"))
                if e.live_calls:
                    self.assertIn("PENG", e.live_calls[0]["calls"])

    def test_fieldwise_prefix_invariance(self):
        frames = [exposed() + cards(REST[:2]), exposed(2) + cards(REST),
                  cards(REST) + exposed(), [tile(40, "T4", "river")],
                  cards(["B5", "W6", "W7", "W8"]), [tile(41, "W1", "river", 1)]]

        def run(prefix):
            e = claim_setup()
            outputs = []
            for f, tiles in enumerate(prefix):
                if f == 0:
                    action(e, "claim_river_to_meld")
                if f == 1:
                    action(e, "contribute_hand_to_meld")
                outputs.append(step(e, tiles))
            return outputs, e.trace, e.live_calls

        outputs, trace, calls = run(frames)
        for n in range(1, len(frames)):
            self.assertEqual(run(frames[:n]), (outputs[:n], {i: trace[i] for i in range(n)},
                                               [a for a in calls if a["frame"] < n]))


class RegressionProtocol(unittest.TestCase):
    def test_only_the_engine_changes(self):
        a, b = map(regress.options, regress.VERSIONS)
        self.assertIs(a.pop("engine_factory"), KongEngine)
        self.assertIs(b.pop("engine_factory"), LongGameEngine)
        self.assertEqual(a, b)
        self.assertIs(a["finder_backend"], regress.benchmark.StaticFinder)
        self.assertIs(a["faces_backend"], regress.benchmark.StaticFaces)
        self.assertTrue(a["watch_grip"])

    def test_cannot_write_under_previous_runs(self):
        with self.assertRaisesRegex(ValueError, "protected"):
            regress._output(regress.studio.HOME / "runs" / "candidate" / "new")

    def test_no_grading_if_second_engine_or_batch_verification_fails(self):
        clip = regress.Clip("dev", "example", Path("test/video.mp4"), "digest")
        for failure in ("engine", "batch"):
            with patch.object(regress, "_runtime", return_value={}), \
                    patch.object(regress, "clips", return_value=[clip]), \
                    patch.object(regress, "_output", return_value=Path("unused")), \
                    patch.object(regress, "seal") as seal, patch.object(regress, "sha"), \
                    patch.object(regress, "_load"), patch.object(regress, "predict") as predict, \
                    patch.object(regress.trial, "verify_batch", side_effect=ValueError("batch")), \
                    patch.object(regress.scoring, "audit") as grade, patch("builtins.print"):
                if failure == "engine":
                    predict.side_effect = [None, ValueError("engine")]
                with self.assertRaisesRegex(ValueError, failure):
                    regress.run(Path("unused"), ("dev",))
                self.assertEqual(predict.call_count, 2)
                paths = [call.args[0].name for call in seal.call_args_list]
                self.assertEqual("sealed.json" in paths, failure == "batch")
                grade.assert_not_called()

    def test_streaks_denominators_and_frame_weighted_timing(self):
        def sample(flags, times):
            turns = [dict(exact=flag, hand=flag, meld=True, river=True, first=None,
                          illegal=False, stale=False, best="B5", first_correct=False)
                     for flag in flags]
            game = dict(turns=turns, calls=[], frames=len(times), absent=[], extra_calls=[],
                        extra_plays=[], supplements=dict(windows=[], outside=[]))
            return game, times, 50

        a = sample([True, False, False], [10, 20, 200])
        b = sample([False, True], [210, 60])
        s = regress.summarize([a, b])
        self.assertEqual((s["turns"], s["b10_comparable"], s["legal_first"]), (5, 5, 0))
        self.assertEqual((s["error_runs"], s["mean_error_run"], s["max_consecutive_errors"]),
                         (2, 1.5, 2))
        self.assertEqual((s["mean_ms"], s["max_ms"], s["over_200"]), (100, 210, 1))


# Gate 2 fixtures stay in memory. No queue, renderer or inference process is started.
from brain.vision.companion_v14 import blind


class BlindSelection(unittest.TestCase):
    def test_historical_walls_include_all_fifteen_v13_games(self):
        old_home = blind.v13_studio.HOME
        previous = blind.read(blind.ROOT / "build/companion/v13/selection.json")
        walls = {row["wall"] for row in previous}
        self.assertEqual(len(walls), 15)
        excluded = blind.exclusions()
        self.assertEqual(excluded, sorted(set(excluded)))
        self.assertGreaterEqual(len(excluded), 366)
        self.assertTrue(walls.issubset(excluded))
        self.assertEqual(blind.v13_studio.HOME, old_home)

    def test_exclusions_skip_only_this_queue_even_on_resume(self):
        cards = list(range(27)) * 4
        external = blind.ROOT / "outputs/virtual-table/example/record.json"
        internal = blind.HOME / "long/example/record.json"

        def history(path):
            if path.name == "excluded-walls.json":
                return {"count": 326, "walls": [f"prior-{i}" for i in range(326)]}
            if path.name == "selection.json":
                return [dict(wall=f"v23-{i}") for i in range(20)]
            if path.name.endswith(".meta.json"):
                return dict(train_walls=[f"train-{i}" for i in range(5)], calibration_walls=[])
            self.assertEqual(path, external)
            return {"wall": cards}

        with patch.object(Path, "rglob", return_value=[external, internal]), \
                patch.object(Path, "exists", return_value=True), \
                patch.object(blind.v13_studio, "read", side_effect=history):
            self.assertIn(blind.wall_id(cards), blind.exclusions())
            cards[0] = 1
            with self.assertRaisesRegex(ValueError, "invalid wall"):
                blind.exclusions()

    def test_slots_seats_and_seed_ranges(self):
        slots = list(blind.slots())
        self.assertEqual(len(slots), 13)
        self.assertEqual(slots[:10], [("long", f"v14-long-{i:02}", 7500000 + 10000*i, i % 4)
                                      for i in range(10)])
        self.assertEqual(slots[10:], [("kong", "v14-claimed", 7200000, 1),
                                      ("kong", "v14-concealed", 7210000, 2),
                                      ("kong", "v14-upgrade", 7220000, 3)])
        self.assertEqual({s[-1] for s in slots}, set(range(4)))
        for _, _, start, _ in slots:
            for _, _, old, _ in blind.v13_studio.slots():
                self.assertTrue(start + 50000 <= old or old + 10000 <= start)
        self.assertEqual(blind.FORMAT, [1024, 576, 5])

    @staticmethod
    def game(n, *events):
        plays = [dict(seat=1, action="PLAY", time=2*i, end=2*i+1) for i in range(n)]
        return dict(events=plays + list(events))

    def test_match_minimum_own_plays(self):
        for name in ("long", "v14-long-09"):
            self.assertFalse(blind.match(self.game(9, dict(seat=2, action="PLAY")), name, 1))
            self.assertTrue(blind.match(self.game(10), name, 1))
        for name, action, source_seat in (("claimed", "BU", 0), ("concealed", "OPEN", 1),
                                          ("upgrade", "UPGRADE", 1)):
            event = dict(seat=1, action=action, end=3, source=source_seat)
            self.assertFalse(blind.match(self.game(5, event), "v14-" + name, 1))
            self.assertTrue(blind.match(self.game(6, event), "v14-" + name, 1))

    def test_match_source_owner_and_strict_deadline(self):
        for action in ("BU", "OPEN", "UPGRADE", "PENG"):
            for src in (1, 3):
                for seat, end in ((1, 9.99), (1, 10), (1, 10.01), (2, 9)):
                    event = dict(seat=seat, action=action, end=end)
                    if action != "UPGRADE":
                        event["source"] = src
                    matched = {name for name in ("claimed", "concealed", "upgrade")
                               if blind.match(self.game(6, event), "v14-" + name, 1)}
                    expected = set()
                    if seat == 1 and end < 10 and action != "PENG":
                        expected.add("upgrade" if action == "UPGRADE" else
                                     "concealed" if src == 1 else "claimed")
                    self.assertEqual(matched, expected, event)

    def test_select_first_fresh_bucket_nine_match(self):
        keys = ["00000008", "00000009", "00000013", "0000001d", "00000027"]
        start = 7500000
        game = self.game(10)
        game["record"] = dict(wall=keys[3], version="cs-v1")
        with patch.object(blind.plan, "wall", side_effect=lambda seed: keys[seed-start]), \
                patch.object(blind, "wall_id", side_effect=lambda key: key), \
                patch.object(blind.plan, "build_legacy", side_effect=[self.game(9), game]) as build:
            self.assertEqual(blind.select("long", "v14-long-00", start, 1, {keys[1]}), (keys[3], game))
            self.assertEqual([c.args[0]["seed"] for c in build.call_args_list], [start+2, start+3])
            self.assertEqual(build.call_args.args[0],
                             dict(rule="cs", seat=1, seed=start+3, motion=start+4, camera=start+5,
                                  visual=start+6, layout="natural", room="random", style="random", light="random"))

    def test_roster_rejects_reuse_and_short_long_group(self):
        rows = [dict(clip=name, wall=str(i), group=group, turns=10 if group == "long" else 6)
                for i, (group, name, *_) in enumerate(blind.slots())]
        blind._check_roster(rows, {"excluded": []})
        with self.assertRaises(ValueError):
            blind._check_roster(rows, {"excluded": ["12"]})
        for field, bad in (("clip", rows[1]["clip"]), ("wall", "1"), ("turns", 9)):
            with self.assertRaises(ValueError):
                blind._check_roster([{**rows[0], field: bad}, *rows[1:]], {"excluded": []})

    def test_protected_paths_and_escape_are_rejected_before_creation(self):
        for relative in ("build/companion/v13", "brain/evidence", "brain/vision/companion_v13",
                         "brain/vision/companion_viewer", "brain/vision/companion", "build/companion/v14"):
            with self.subTest(relative=relative), patch.object(Path, "mkdir") as mkdir:
                with self.assertRaisesRegex(ValueError, "protected"):
                    blind.seal(blind.ROOT / relative / "forbidden.json", {})
                mkdir.assert_not_called()
        with self.assertRaisesRegex(ValueError, "protected"):
            blind._output(blind.HOME / "../../v13/test")
        with patch.object(Path, "resolve", return_value=blind.ROOT / "brain/evidence/test"):
            with self.assertRaisesRegex(ValueError, "protected"):
                blind._output(blind.HOME / "link")


class BlindBatch(unittest.TestCase):
    folder = blind.HOME / "runs/blind"
    rows = [dict(clip=f"{i:016x}", group=g, name=n) for i, (g, n, *_) in enumerate(blind.slots())]

    def test_evaluate_stops_on_each_possible_prediction_failure(self):
        # Exercise evaluate's entire batch barrier with all external work replaced.
        for failed in range(26):
            with self.subTest(failed=failed), patch.object(Path, "exists", return_value=False), \
                    patch.object(blind, "_verify_snapshot"), patch.object(blind, "seal") as seal, \
                    patch.object(blind, "predict", side_effect=[{}]*failed + [ValueError("worker")]) as predict, \
                    patch.object(blind, "verify_batch") as verify, patch.object(blind, "grade") as grade, \
                    patch.object(blind.scoring, "audit") as audit, patch("builtins.print"):
                with self.assertRaisesRegex(ValueError, "worker"):
                    blind._run_batch(self.folder, self.rows, "freeze")
                self.assertEqual(predict.call_count, failed+1)
                seal.assert_not_called()
                verify.assert_not_called()
                grade.assert_not_called()
                audit.assert_not_called()

    def test_evaluate_cannot_grade_if_batch_verification_fails(self):
        for resumed in (False, True):
            with self.subTest(resumed=resumed), patch.object(Path, "exists", return_value=resumed), \
                    patch.object(blind, "_verify_snapshot"), patch.object(blind, "seal") as seal, \
                    patch.object(blind, "predict", return_value={}) as predict, \
                    patch.object(blind, "_markers", return_value=[{}]*26), \
                    patch.object(blind, "verify_batch", side_effect=ValueError("bad batch")), \
                    patch.object(blind, "grade") as grade, patch.object(blind.scoring, "audit") as audit, \
                    patch("builtins.print"):
                with self.assertRaisesRegex(ValueError, "bad batch"):
                    blind._run_batch(self.folder, self.rows, "freeze")
                self.assertEqual(predict.call_count, 0 if resumed else 26)
                if not resumed:
                    seal.assert_called_once_with(self.folder / "sealed.json", [{}]*26)
                    self.assertEqual([c.args[2] for c in predict.call_args_list], ["v1.4", "v1.3"]*13)
                grade.assert_not_called()
                audit.assert_not_called()

    def test_grading_entry_requires_sealed_file_and_reverifies(self):
        for exists in (False, True):
            with patch.object(Path, "is_file", return_value=exists), \
                    patch.object(blind, "verify_batch", side_effect=ValueError("bad batch")) as verify, \
                    patch.object(blind.scoring, "audit") as audit:
                with self.assertRaisesRegex(ValueError, "bad batch" if exists else "not sealed"):
                    blind.grade(self.folder, self.rows, "freeze", "sealed")
                self.assertEqual(verify.call_count, int(exists))
                audit.assert_not_called()

    def test_verify_batch_rejects_missing_changed_or_swapped_members(self):
        import hashlib
        import io

        files = {"freeze.json": b"freeze"}
        digest = lambda name: hashlib.sha256(files[name]).hexdigest()
        freeze = digest("freeze.json")
        markers = []
        for i in range(26):
            name = f"prediction-{i:02}.json.gz"
            files[name] = str(i).encode()
            marker = dict(clip=self.rows[i//2]["clip"], version=("v1.4", "v1.3")[i%2],
                          freeze=freeze, prediction=digest(name))
            files[f"seal-{i:02}.json"] = blind._encode(marker)
            markers.append(marker)
        files["sealed.json"] = blind._encode(markers)

        def sealed(path):
            if path.name not in files:
                raise ValueError("missing member")
            return path

        with patch.object(blind, "_readonly", side_effect=sealed), \
                patch.object(Path, "open", autospec=True, side_effect=lambda p, *a, **k: io.BytesIO(files[p.name])), \
                patch.object(blind.scoring, "audit") as audit:
            self.assertEqual(blind.verify_batch(self.folder, self.rows, freeze), digest("sealed.json"))
            for name in ("seal-25.json", "prediction-00.json.gz", "prediction-13.json.gz", "sealed.json"):
                saved = files.pop(name)
                with self.assertRaises(ValueError):
                    blind.verify_batch(self.folder, self.rows, freeze)
                files[name] = saved + b"x"
                with self.assertRaises(ValueError):
                    blind.verify_batch(self.folder, self.rows, freeze)
                files[name] = saved
            files["sealed.json"] = blind._encode(markers[::-1])
            with self.assertRaises(ValueError):
                blind.verify_batch(self.folder, self.rows, freeze)
            with self.assertRaises(ValueError):
                blind.verify_batch(self.folder, self.rows[:-1], freeze)
            audit.assert_not_called()

    def test_sealed_prediction_resume_never_invokes_worker(self):
        with patch.object(Path, "exists", return_value=True), patch.object(blind, "_output", side_effect=lambda p: p), \
                patch.object(blind, "_marker", return_value={"prediction": "saved"}) as marker, \
                patch.object(blind, "_verify") as verify, patch.object(blind, "infer") as infer:
            self.assertEqual(blind.predict(self.folder, self.rows[0], "v1.4", "freeze", 0), marker.return_value)
            verify.assert_called_once_with(self.folder / "seal-00.json", marker.return_value)
            infer.assert_not_called()

    def test_worker_only_receives_anonymous_video_code_and_version(self):
        work = self.folder / "anon"
        video = blind.HOME / "long" / self.rows[0]["clip"] / "video.mp4"
        code, dest = self.folder / "code", self.folder / "prediction-00.json.gz"
        with patch.object(blind.tempfile, "TemporaryDirectory") as tmp, \
                patch.object(blind.os, "link") as link, patch.object(blind, "_readonly"), \
                patch.object(blind.subprocess, "run") as run:
            tmp.return_value.__enter__.return_value = str(work)
            blind.infer(code, video, "v1.4", dest)
            self.assertEqual([c.args for c in link.call_args_list],
                             [(video, work / "input.mp4"), (work / "out.json.gz", dest)])
            run.assert_called_once_with(
                [blind.sys.executable, "-B", "-I", "-c", blind.WORKER, str(code), "v1.4"],
                check=True, cwd=work, env=dict(PATH=blind.os.environ["PATH"], VECLIB_MAXIMUM_THREADS="1"))

    def test_status_can_read_linked_video_but_writer_cannot_modify_it(self):
        row = dict(self.rows[0], frames=15)
        video = blind._job(row) / "video.mp4"
        with patch.object(Path, "exists", autospec=True, side_effect=lambda p: p == video), \
                patch.object(Path, "is_file", autospec=True,
                             side_effect=lambda p: p.name in ("video.mp4", "selection.json", "render-receipt.json")), \
                patch.object(Path, "is_dir", autospec=True, side_effect=lambda p: p == blind.HOME), \
                patch.object(Path, "stat") as stat, patch.object(blind, "_readonly", side_effect=lambda p: p), \
                patch.object(blind, "_verify"), patch.object(blind, "read", return_value=[row]), \
                patch.object(blind, "sha", return_value="digest"), patch.object(blind.shutil, "disk_usage"), \
                patch.object(Path, "mkdir") as mkdir:
            stat.return_value.st_nlink = 2
            progress = blind.status()
            self.assertEqual((progress["rendered"], progress["frames"]), ("1/13", 15))
            with self.assertRaisesRegex(ValueError, "linked file"):
                blind._output(video)
            mkdir.assert_not_called()

    def test_missing_freeze_cannot_be_rebuilt_over_predictions(self):
        with patch.object(Path, "exists", return_value=False), \
                patch.object(Path, "glob", return_value=[self.folder / "prediction-00.json.gz"]), \
                patch.object(blind, "_manifest", return_value={}), patch.object(blind, "_copy") as copy, \
                patch.object(blind, "seal") as seal:
            with self.assertRaisesRegex(ValueError, "missing freeze"):
                blind.snapshot(self.folder, self.rows)
            copy.assert_not_called()
            seal.assert_not_called()


class BlindSummary(unittest.TestCase):
    @staticmethod
    def entry(group, name, version, flags):
        board = dict(hand=["W1"], rivers=[[], [], [], []], melds=[[], [], [], []])
        turns = [dict(frame=i, exact=ok, hand=ok, river=True, meld=True, illegal=False, stale=False,
                      first=None, first_correct=False, best="W1", look=False, expected=board,
                      observed=board if ok else dict(board, hand=[])) for i, ok in enumerate(flags)]
        score = dict(turns=turns, frames=len(flags), calls=[], extra_calls=[], extra_plays=[],
                     absent=[], looks=[], supplements=dict(draws=len(flags), windows=[], outside=[]))
        return dict(group=group, name=name, version=version, score=score, times=[10]*len(flags),
                    diagnostics=dict(recovery=[], peak_mb=100))

    def test_paired_group_denominators_and_cross_game_streaks(self):
        games = []
        for i, (group, name, *_) in enumerate(blind.slots()):
            for version in blind.VERSIONS:
                flags = [True] * (10 if group == "long" else 6)
                if version == "v1.4":
                    if i == 0:
                        flags[-2:] = [False, False]
                    if i == 1:
                        flags[0] = False
                    if i == 10:
                        flags[:3] = [False] * 3
                games.append(self.entry(group, name, version, flags))
        games[0]["diagnostics"]["recovery"] = [dict(turn=1, target_seen=0), dict(turn=2, target_seen=1)]
        games[0]["score"]["extra_calls"] = [dict(frame=5)]
        games[0]["score"]["extra_plays"] = [dict(start=8)]
        summary, errors = blind.summarize(games)
        self.assertEqual(set(summary), {"long", "kong", "all"})
        for group, count, n, lengths, persistence in (
                ("long", 10, 100, [2, 1], 4/3), ("kong", 3, 18, [3], 2),
                ("all", 13, 118, [2, 1, 3], 10/6)):
            new, old = summary[group]["v1.4"], summary[group]["v1.3"]
            self.assertEqual((new["games"], new["turns"], new["b10_comparable"]), (count, n, n))
            self.assertEqual(new["exact"], n - sum(lengths))
            self.assertEqual(new["streak_lengths"], lengths)
            self.assertEqual(new["max_consecutive_errors"], max(lengths))
            self.assertEqual(new["mean_streak"], sum(lengths) / len(lengths))
            self.assertAlmostEqual(new["mean_persistence_turns"], persistence)
            self.assertEqual(new["total_hidden_draws_before_play"], int(group != "kong"))
            self.assertEqual(new["extra_calls"], int(group != "kong"))
            self.assertEqual((old["games"], old["turns"], old["exact"]), (count, n, n))
            self.assertEqual(old["streak_lengths"], [])
            self.assertIsNone(old["mean_streak"])
            self.assertIsNone(old["mean_persistence_turns"])
        detail = errors["all"]["v1.4"]
        self.assertEqual(detail["games"][0]["errors"], [[9, 10]])
        self.assertEqual(detail["games"][1]["errors"], [[1, 1]])
        self.assertIsNone(detail["errors"][1]["next_exact"])
        self.assertEqual(detail["errors"][0]["changes"], {"hand": {"missing": {"W1": 1}, "extra": {}}})
        self.assertEqual(len(detail["extra_calls"]), 1)
        self.assertEqual(len(detail["extra_plays"]), 1)
        self.assertEqual(len(blind._comparison(summary).splitlines()), 7)

    def test_each_redline_is_independent(self):
        for field in ("illegal", "absent", "stale"):
            games = [self.entry(group, group, version, [True])
                     for group in ("long", "kong") for version in blind.VERSIONS]
            score = games[0]["score"]
            if field == "absent":
                score["absent"].append({"start": 0})
            else:
                score["turns"][0][field] = True
                if field == "illegal":
                    score["turns"][0]["first"] = {"tile": "T1"}
            summary, _ = blind.summarize(games)
            self.assertEqual(summary["all"]["v1.4"][field], 1)
            self.assertFalse(summary["all"]["v1.4"]["redlines_ok"])
            self.assertTrue(summary["kong"]["v1.4"]["redlines_ok"])
            self.assertTrue(summary["all"]["v1.3"]["redlines_ok"])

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

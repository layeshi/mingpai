"""V18 continuous observations at the boundary between a draw and a play."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_memory import evidence
from turn_memory import TurnMemory

from brain.tests.test_v09 import face, sample


def picture(f, hand, *, play=None, packs=(), public=(), **flags):
    tiles = [face(i, "hand", 0, c, x=30 + i * 14) for i, c in enumerate(hand, 1)]
    row = sample(f, *tiles, *public, play=play)
    row["memory"] = {
        "items": [evidence(t, row) for t in row["tiles"]],
        "updates": [],
        "packs": list(packs),
        "conflict": False,
        "hand_pending": False,
    }
    row.update(flags)
    return row


def held(row):
    return sorted(t["code"] for t in row["memory"]["items"] if t["zone"] == "hand")


FULL = [
    "B5",
    "B8",
    "B6",
    "W8",
    "B8",
    "W7",
    "W9",
    "B3",
    "W3",
    "T8",
    "T3",
    "W4",
    "B2",
    "T1",
]


class Turn(unittest.TestCase):
    def test_occluded_tile_is_not_the_discard(self):
        turn = TurnMemory()
        turn.step(picture(0, FULL))
        occluded = picture(1, FULL[:-1])
        raw = copy.deepcopy(occluded)
        result = turn.step(occluded)
        self.assertEqual(held(result), sorted(FULL))
        self.assertEqual(occluded, raw)
        self.assertEqual(result["memory"]["turn"]["state"], "pending")
        landing = face(42, "river", 0, "T8")
        rest = FULL.copy()
        rest.remove("T8")
        played = turn.step(picture(2, FULL[:-1], public=[landing], play=42))
        self.assertEqual(held(played), sorted(rest))
        self.assertEqual(held(result), sorted(FULL))

    def test_never_resurrect_a_played_copy_from_stale_memory(self):
        turn = TurnMemory()
        original = picture(0, FULL)
        turn.step(original)
        landing = face(65, "river", 0, "B8")
        played = picture(1, FULL, public=[landing], play=65)
        played["memory"]["items"] = original["memory"]["items"] + [
            evidence(landing, played)
        ]
        turn.step(played)
        later = dict(played, t_ms=400, frame=2, changes=[], tiles=[landing])
        self.assertEqual(held(turn.step(later)).count("B8"), 1)
        self.assertEqual(held(turn.step(picture(3, FULL))).count("B8"), 2)

    def test_draw_seen_once_between_two_partial_views(self):
        turn = TurnMemory()
        turn.step(picture(0, FULL[:-1]))
        draw = picture(1, FULL)
        draw["memory"]["items"].pop()
        self.assertEqual(held(turn.step(draw)), sorted(FULL))
        self.assertEqual(held(turn.step(picture(2, FULL[:-1]))), sorted(FULL))
        self.assertEqual(
            held(turn.step(picture(3, FULL[:-1], reset=True))), sorted(FULL[:-1])
        )

    def test_recent_chow_preserves_a_second_copy(self):
        turn = TurnMemory()
        before = [
            "B1",
            "B1",
            "B6",
            "B8",
            "B8",
            "B9",
            "T5",
            "W3",
            "W5",
            "W7",
            "W7",
            "W8",
            "W9",
        ]
        turn.step(picture(0, before))
        claim = picture(1, before)
        claim["memory"]["updates"] = [
            {"kind": "river_to_meld", "seat": 0, "id": 60, "code": "W9"}
        ]
        turn.step(claim)
        after = before[:10] + ["W9"]
        pack = {"pack": 1, "seat": 0, "codes": ["W7", "W8", "W9"], "ids": [11, 12, 60]}
        partial = picture(2, before[:9] + ["W9"], packs=[pack])
        partial["memory"]["updates"] = [dict(pack, kind="pack_confirmed")]
        self.assertEqual(held(turn.step(partial)), sorted(after))

    def test_confirmed_new_river_without_discard_event(self):
        turn = TurnMemory()
        initial = picture(0, FULL)
        turn.step(initial)
        new = face(55, "river", 0, "T8")
        missed = picture(1, [], public=[new])
        missed["memory"]["items"].extend(initial["memory"]["items"])
        self.assertNotIn("T8", held(turn.step(missed)))
        self.assertFalse(missed["changes"])

    def test_expiry_exchange_duplicate_and_stream_boundaries(self):
        for flag in ("timeout", "segment", "hand_pending", "reset"):
            turn = TurnMemory()
            turn.step(picture(0, FULL))
            dup = turn.step(picture(1, [], duplicate=True))
            self.assertEqual(held(dup), sorted(FULL))
            partial = picture(2, FULL[:-1])
            if flag == "timeout":
                partial["t_ms"] = 1000
            elif flag == "hand_pending":
                partial["memory"]["hand_pending"] = True
            elif flag == "segment":
                partial["segment"] = 2
            else:
                partial["reset"] = True
            self.assertEqual(held(turn.step(partial)), sorted(FULL[:-1]), flag)

    def test_late_river_after_occlusion_deducts_only_from_the_old_complete_hand(self):
        turn = TurnMemory()
        initial = picture(0, FULL)
        turn.step(initial)

        def later(f, *public):
            r = picture(f, [], public=public)
            r["memory"]["items"].extend(initial["memory"]["items"])
            return turn.step(r)

        for i in range(1, 11):
            result = later(i)
        # After 2 seconds it cannot be a new decision. A delayed confirmed
        # landing can still retire a stale copy from the standing inventory.
        self.assertEqual(result["memory"]["turn"]["state"], "stale")
        landing = face(71, "river", 0, "T8")
        self.assertNotIn("T8", held(later(11, landing)))
        for i in range(12, 38):
            self.assertNotIn("T8", held(later(i, landing)))
        self.assertIn("T8", held(turn.step(picture(38, FULL, public=[landing]))))

    def test_reappearing_old_river_is_not_new_departure(self):
        turn = TurnMemory()
        initial = picture(0, FULL, public=[face(65, "river", 0, "B8")])
        turn.step(initial)
        for f in range(1, 9):
            public = [face(78, "river", 0, "B8")] if f == 8 else []
            row = picture(f, [], public=public)
            row["memory"]["items"].extend(
                t for t in initial["memory"]["items"] if t["zone"] == "hand"
            )
            self.assertEqual(held(turn.step(row)), sorted(FULL))

    def test_conflicting_complete_hand_is_never_extended_through_occlusion(self):
        turn = TurnMemory()
        # The raw inventory conflicts. Retain the conflict itself, not an
        # extra copy in subsequent frames once the prior layer has corrected it.
        other = [face(41 + i, "river", 1, "T1") for i in range(4)]
        conflicting = picture(0, FULL, public=other)
        conflicting["memory"]["conflict"] = True
        observed = turn.step(conflicting)
        self.assertTrue(observed["memory"]["conflict"])
        self.assertNotEqual(observed["memory"]["turn"]["state"], "ready")
        follow = turn.step(picture(1, FULL[:-1], public=other))
        self.assertNotIn("T1", held(follow))
        self.assertFalse(follow["memory"]["conflict"])

    def test_public_only_dispute_does_not_erase_independent_hand_evidence(self):
        turn = TurnMemory()
        others = [face(60 + i, "meld", 3, "T7") for i in range(5)]
        raw = picture(0, FULL, public=others)
        raw["memory"]["conflict"] = True
        self.assertNotEqual(turn.step(raw)["memory"]["turn"]["state"], "ready")
        partial = turn.step(picture(1, FULL[:-1], public=others[:4]))
        self.assertEqual(held(partial), sorted(FULL))
        self.assertEqual(partial["memory"]["turn"]["state"], "pending")


class PublicTransfer(unittest.TestCase):
    def transfer(self, interrupted=False, revisit=False, two=True):
        state = TurnMemory()
        old = face(77, "river", 2, "B7")
        initial = picture(0, [], public=[old], play=77)
        state.step(initial)
        origin = initial["memory"]["items"][0]
        pack = {"pack": 2, "seat": 3, "codes": ["B7"] * 3, "ids": [80, 81, 82]}
        group = [face(k, "meld", 3, "B7") for k in pack["ids"]]
        first = picture(1, [])
        first["memory"]["items"].append(origin)
        first["changes"] = [
            {
                "id": 77,
                "kind": "transfer",
                "previous": "river",
                "zone": "meld",
                "seat": 2,
                "code": None,
            }
        ]
        state.step(first)
        second = picture(2, [], public=[face(80, "river", 3, "B7")], play=80)
        second["memory"]["items"].append(origin)
        if interrupted:
            second["changes"].append(
                {"id": 90, "kind": "discard", "code": "B2", "seat": 0}
            )
        state.step(second)
        third = picture(3, [], public=group)
        third["memory"]["items"].append(origin)
        third["changes"] = [
            {
                "kind": "transfer",
                "id": i,
                "code": "B7",
                "seat": 3,
                "previous": "river",
                "zone": "meld",
            }
            for i in ([80, 81] if two else [80])
        ]
        state.step(third)
        last = picture(4, [], public=group, packs=[pack])
        last["memory"]["items"].append(origin)
        if revisit:
            last["tiles"].append(old)
        last["memory"]["updates"] = [dict(pack, kind="pack_confirmed")]
        raw = copy.deepcopy(last)
        result = state.step(last)
        self.assertEqual(last, raw)
        after = picture(5, [], public=group, packs=[pack])
        after["memory"]["items"].append(origin)
        return result, state.step(after)

    def test_track_departure_followed_by_two_river_to_meld_crossings(self):
        current, following = self.transfer()
        for r in (current, following):
            self.assertEqual(len(r["memory"]["items"]), 3)
        proof = next(
            u for u in current["memory"]["updates"] if u["kind"] == "relinked_set"
        )
        self.assertEqual(proof["removed"]["id"], 77)
        self.assertEqual(proof["crossings"], [80, 81])

    def test_ambiguous_transfers_leave_the_origin_in_its_river(self):
        for kw in ({"interrupted": True}, {"revisit": True}, {"two": False}):
            current, following = self.transfer(**kw)
            self.assertEqual(len(current["memory"]["items"]), 4)
            self.assertEqual(len(following["memory"]["items"]), 4)


class SeatReview(unittest.TestCase):
    def test_stable_later_seat_only_applies_when_next_discard_agrees(self):
        for receiver, expected in [(0, 3), (2, 1)]:
            state = TurnMemory()
            source = face(21, "river", 1, "W8")
            row = picture(0, [], public=[source], play=21)
            state.step(row)
            original = row["memory"]["items"][0]
            for f in range(1, 12):
                visible = [face(21, "river", 3, "W8")]
                if f == 10:
                    visible.append(face(32, "river", receiver, "B2"))
                r = picture(f, [], public=visible, play=32 if f == 10 else None)
                r["memory"]["items"][0] = original
                output = state.step(r)
                seen = next(t for t in output["memory"]["items"] if t["id"] == 21)
                self.assertEqual(seen["seat"], expected if f >= 10 else 1)
            self.assertEqual(original["seat"], 1)

    def test_unknown_discard_cannot_witness_turn_order(self):
        state = TurnMemory()
        missing = picture(0, [])
        missing["changes"] = [{"kind": "discard", "id": 44, "code": None, "seat": None}]
        state.step(missing)
        valid = picture(1, [], public=[face(9, "river", 1, "T1")], play=9)
        self.assertEqual(state.step(valid)["memory"]["updates"], [])

"""Position checks must preserve measured copies and disclose uncertainty."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_memory import evidence, readable
from blind import PROFILES, profiles_from
from packs import Pack
from position_check import PositionInventory, separate
from position_review import Check
from reconcile_audit import verify_change, verify_play
from v15c import Observer

from brain.tests.test_v09 import face, sample
from brain.tests.test_v13 import named


def triple(start, seat=0, code="W4", first=120):
    return [face(start + i, "meld", seat, code, first + i * 15) for i in range(3)]


def registered(n, tiles):
    return Pack(
        n,
        tiles[0]["seat"],
        tuple(t["code"] for t in tiles),
        [evidence(t, sample(1)) for t in tiles],
        0,
        1,
        200,
    )


class Groups(unittest.TestCase):
    def test_new_set_requires_two_views_and_separation_from_hand(self):
        for case in (
            "complete",
            "same_line",
            "early",
            "missing",
            "uncertain",
            "wrong_shape",
        ):
            with self.subTest(case=case):
                inv = PositionInventory()
                inv.full_start = True
                if case != "early":
                    inv.played_ids.add(99)
                group = triple(1)
                if case == "missing":
                    group.pop()
                if case == "uncertain":
                    group[-1]["state"] = "uncertain"
                if case == "wrong_shape":
                    group[-1]["code"] = "B3"
                hand = [
                    face(
                        10 + i,
                        "hand",
                        0,
                        "T" + str(i + 1),
                        (165 if case == "same_line" else 240) + 15 * i,
                    )
                    for i in range(6)
                ]
                rows = [sample(f, *group, *hand) for f in (0, 1)]
                rows[0]["memory"] = inv.step(rows[0])
                self.assertFalse(inv.packs)
                rows[1]["memory"] = inv.step(rows[1])
                self.assertEqual(len(inv.packs), int(case == "complete"))
                if case == "complete":
                    note = next(
                        u
                        for u in rows[-1]["memory"]["updates"]
                        if u["kind"] == "separate_row"
                    )
                    verify_change(rows, note)
                    self.assertFalse(rows[-1]["changes"])

    def test_four_matching_faces_split_only_with_two_distinct_groups(self):
        chow = [face(i, "meld", 1, "B" + str(i + 6), 80 + i * 15) for i in range(1, 4)]
        pung = triple(4, 1, "B8", 175)
        known = [registered(1, chow), registered(2, pung)]
        tiles = [dict(v, id=v["id"] + 10) for v in chow + pung]
        result = separate(known, 1, "B8", tiles, sample(2))
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0][1], ("B7", "B8", "B9"))
        self.assertEqual(result[1][1], ("B8",) * 3)
        self.assertEqual(len(result[0][3] | result[1][3]), 6)
        self.assertIsNone(separate(known[:1], 1, "B8", tiles, sample(2)))
        self.assertIsNone(separate(known, 1, "B8", tiles[1:], sample(2)))
        # A true fourth member adjoining the three must remain eligible.
        tiles[1] = face(12, "meld", 1, "B8", 220)
        self.assertIsNone(separate(known, 1, "B8", tiles, sample(2)))

    def test_short_location_only_changes_after_the_receiving_group(self):
        for case in ("confirmed", "returned", "other_play", "weak", "old_copy"):
            with self.subTest(case=case):
                inv = PositionInventory()
                src = named(1, 1, "W4")
                other = named(2, 1, "W4", 200)
                if case == "weak":
                    src["zone_score"] = 0.8
                group = triple(5, 2)
                rows = [
                    sample(0, other) if case == "old_copy" else sample(0),
                    sample(1, other) if case == "old_copy" else sample(1),
                    sample(2, src),
                    sample(3, dict(src, seat_score=0.84)),
                    sample(4),
                    sample(5, named(20, 2, "T4"), play=20)
                    if case == "other_play"
                    else sample(5),
                    sample(6, *group),
                    sample(7, *group, *([src] if case == "returned" else [])),
                ]
                for row in rows:
                    row["memory"] = inv.step(row)
                updates = rows[-1]["memory"]["updates"]
                match = [u for u in updates if u["kind"] == "brief_arrival"]
                self.assertEqual(bool(match), case == "confirmed")
                if match:
                    verify_change(rows, match[0])
                    self.assertNotIn(1, {v["id"] for v in rows[-1]["memory"]["items"]})
                    self.assertFalse(any(r["changes"] for r in rows))
                    with self.assertRaises(ValueError):
                        verify_change(rows, dict(match[0], prior=[]))

    def test_edge_read_needs_a_new_pack_and_aligned_weak_face(self):
        for case in ("weak", "clear", "established", "not_adjacent", "same_name"):
            inv = PositionInventory()
            peers = triple(1, 2)
            pack = registered(1, peers)
            inv.packs = [pack]
            inv.notes = []
            if case != "established":
                inv.just_taken[1] = 200
            t = face(
                4,
                "meld",
                2,
                "W4" if case == "same_name" else "W2",
                300 if case == "not_adjacent" else 165,
            )
            t.update(state="clear" if case == "clear" else "small", confidence=0.85)
            row = sample(1, *peers, t)
            items = [evidence(t, row)]
            inv._partial(row, items)
            self.assertEqual(not items, case == "weak")
            self.assertEqual(t["code"], "W4" if case == "same_name" else "W2")

    def test_inconsistent_fifth_copy_is_not_trimmed(self):
        inv = PositionInventory()
        seen = [face(i, "river", i % 4, "T2", i * 60) for i in range(1, 6)]
        inv.step(sample(0, *seen))
        state = inv.step(sample(1, *seen))
        self.assertTrue(state["conflict"])
        self.assertEqual(len(state["items"]), 5)


class Positions(unittest.TestCase):
    def test_reveal_does_not_refresh_an_old_reading(self):
        c = Check()
        old = named(1, 2, "W9")
        c.renewed[1] = evidence(old, sample(0))
        uncertain = dict(
            old,
            code=None,
            zone="unknown",
            seat=None,
            event_uncertain=True,
            review_reason="reveal",
        )
        raw = sample(2, uncertain)
        copy_before = copy.deepcopy(raw)
        r = c.step(raw)
        self.assertEqual(raw, copy_before)
        t = r["tiles"][0]
        self.assertFalse(readable(t))
        self.assertEqual(t["held_location"]["frame"], 0)
        self.assertFalse(r["changes"])
        self.assertNotIn("held_location", c.step(sample(24, uncertain))["tiles"][0])

    def test_reentry_disentangles_an_old_and_a_new_face(self):
        for case in ("known", "far", "no_previous", "weak"):
            c = Check()
            first = named(1, 3, "T1", 120, 12)
            rows = [
                c.step(sample(0, first, play=1))
                if case != "no_previous"
                else c.step(sample(0))
            ]
            returned = dict(first, id=2)
            new = named(3, 3, "B1", 210 if case == "far" else 135, 1)
            rows.append(c.step(sample(1, new, returned)))
            tiles = [
                dict(
                    t,
                    seen=t["seen"] + 1,
                    zone="unknown",
                    seat=None,
                    review_reason="multiple",
                    event_uncertain=True,
                )
                for t in (new, returned)
            ]
            if case == "weak":
                tiles[0]["river_scores"] = [0, 0, 0, 0.45]
            rows.append(c.step(sample(2, *tiles)))
            self.assertEqual(len(rows[-1]["changes"]), int(case == "known"))
            if case == "known":
                e = rows[-1]["changes"][0]
                self.assertEqual(e["id"], 3)
                verify_play(rows, e)
                self.assertEqual(e["reported_ms"], 400)

    def test_confirmed_transfer_still_needs_two_aligned_readings(self):
        for case in ("match", "unnamed", "other", "far", "private"):
            c = Check()
            c.inventory.calls_seen["W4"] = {"frame": 0, "ms": 0, "id": 1}
            a, b, d = triple(1)
            b.update(zone="unknown", seat=None)
            d.update(zone="unknown", seat=None)
            if case == "unnamed":
                d["code"] = None
            if case == "other":
                d["code"] = "W5"
            if case == "private":
                d["state"] = "private"
            if case == "far":
                d["quad"] = face(3, x=320)["quad"]
            data = c.step(sample(2, a, b, d))
            self.assertEqual(
                sum(bool(t.get("called_peers")) for t in data["tiles"]),
                2 if case == "match" else 0,
            )

    def test_turn_does_not_use_later_time_as_earlier_report(self):
        c = Check()
        a = named(1, 2, "B8", 120, 2)
        rows = [
            c.step(
                sample(0, dict(a, state="carried", zone="moving", seat=None, code=None))
            )
        ]
        rows.extend(c.step(sample(f, a)) for f in (1, 2))
        rows.append(c.step(sample(3, named(1, 0, "B8", 280, 5), play=1)))
        e = rows[-1]["changes"][0]
        self.assertEqual((e["seat"], e["reported_ms"]), (2, 600))
        verify_play(rows, e)

    def test_pending_pair_waits_for_confirmation(self):
        for paired in (True, False):
            c = Check()
            first = named(1, 2, "B4")
            b = named(2, 2, "W3", 120)
            row = sample(0, first, dict(b, code=None, state="uncertain"), play=1)
            row["changes"][0]["basis"] = "short_landing"
            pending = c.step(row)
            self.assertFalse(pending["changes"])
            result = c.step(sample(1, first, *([b] if paired else [])))
            if paired:
                self.assertFalse(result["changes"])
                self.assertEqual(len(result["reviews"]), 2)
            else:
                self.assertEqual(result["changes"][0]["reported_ms"], 200)

    def test_version_reset_and_duplicate(self):
        self.assertEqual(
            set(PROFILES["v15c"][1]) - set(PROFILES["v15b"][1]),
            {"position_review.py", "position_check.py", "v15c.py"},
        )
        self.assertEqual(profiles_from("v15"), ("v15", "v15b", "v15c", "v16", "v17", "v18", "v182"))
        obs = Observer()
        obs.step(sample(0))
        prior = obs.check
        self.assertTrue(obs.step(sample(0))["duplicate"])
        self.assertEqual(len(prior.history), 1)
        self.assertTrue(obs.step(sample(1, reset=True))["reset"])
        self.assertIsNot(prior, obs.check)


if __name__ == "__main__":
    unittest.main()

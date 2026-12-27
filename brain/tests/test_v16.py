"""V16 must preserve physical copies, observation time and counterevidence."""

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from action_audit import pack_members
from action_memory import evidence
from blind import PROFILES
from recovery import Recovery, RecoveryInventory
from recovery_packs import Staggered, independent
from recovery_river import Chow, Landings
from v16 import Observer

from brain.tests.test_v09 import face, sample
from brain.tests.test_v13 import named
from brain.tests.test_v15c import registered, triple


def exposed(start=10):
    return triple(start, seat=2, code="T4", first=100)


def full_hand(codes):
    return [face(i + 1, "hand", 0, c, 120 + 15 * i) for i, c in enumerate(codes)]


def names(n=14):
    return ["W" + str(i % 9 + 1) for i in range(n)]


class Upgrades(unittest.TestCase):
    def setUp(self):
        self.inv = RecoveryInventory()
        self.group = exposed()
        self.fourth = face(22, "meld", 2, "T4", 145)
        self.registry = {}
        self.f = 0
        self.picture()
        self.picture()

    def picture(self, *tiles):
        row = sample(self.f, *self.group, *tiles)
        self.f += 1
        state = self.inv.step(row)
        pack_members(dict(state, frame=row["frame"], t_ms=row["t_ms"]), self.registry)
        return state

    def test_aligned_upgrade_then_missing_is_not_a_retraction(self):
        self.assertEqual(self.picture(self.fourth)["packs"][0]["kind"], "pung")
        state = self.picture(self.fourth)
        self.assertEqual(state["packs"][0]["kind"], "kong")
        self.assertIn("fourth_checked", [v["kind"] for v in state["updates"]])
        for _ in range(6):
            self.assertEqual(self.picture()["packs"][0]["kind"], "kong")

    def test_detached_single_read_is_not_a_fourth(self):
        t = face(22, "meld", 2, "T4", 225)
        self.picture(t)
        state = self.picture(dict(t, code=None, state="uncertain"))
        self.assertEqual(state["packs"][0]["kind"], "pung")
        self.assertTrue(any(v["kind"] == "kong_pending" for v in state["updates"]))

    def test_confirmed_other_name_restores_pung_with_same_number(self):
        self.picture(self.fourth)
        self.picture(self.fourth)
        other = dict(self.fourth, code="T5")
        for _ in range(2):
            self.assertEqual(self.picture(other)["packs"][0]["kind"], "kong")
        self.picture()
        for _ in range(3):
            m = self.picture(other)
        note = next(u for u in m["updates"] if u["kind"] == "kong_reverted")
        self.assertEqual([u["frame"] for u in note["contrary"]], [7, 8, 9])
        self.assertEqual([(g["kind"], g["pack"]) for g in m["packs"]], [("pung", 1)])
        self.assertEqual(sum(v["code"] == "T4" for v in m["items"]), 3)

    def test_independent_copy_in_river_survives(self):
        river = named(88, 1, "T4", 300)
        self.picture(river)
        m = self.picture(river)
        self.assertEqual(sum(v["code"] == "T4" for v in m["items"]), 4)
        self.assertEqual(m["packs"][0]["kind"], "pung")

    def test_counts_alone_never_suppress_a_fifth_reading(self):
        self.picture(self.fourth)
        self.picture(self.fourth)
        river = named(88, 1, "T4", 300)
        self.picture(self.fourth, river)
        self.assertTrue(self.picture(self.fourth, river)["conflict"])


class Groups(unittest.TestCase):
    def test_disjoint_positions_and_hand_gap_required(self):
        a = triple(1, first=55)
        b = triple(10, code="B9", first=100)
        pack = registered(1, a)
        proposals = [(0, pack.codes, pack.witnesses, pack.ids)]
        held = [face(30 + i, "hand", 0, "T4", 200 + 15 * i) for i in range(6)]
        self.assertEqual(
            independent(sample(2, *a, *b, *held), [pack], proposals)[3], {10, 11, 12}
        )
        for tiles in (
            a + b[:2] + held,
            a + b + [face(99, "hand", 0, "T4", 145), *held],
            a + b + held[:2],
        ):
            self.assertIsNone(independent(sample(2, *tiles), [pack], proposals))
        self.assertIsNone(independent(sample(2, *a, *b, *held), [pack], []))

    def triangle(self, order, claim=10):
        c = Staggered()
        call = {2: {"kind": "river_to_meld", "id": claim, "ms": 0, "code": "T4"}}
        result = []
        for i, pair in enumerate(order, 1):
            tiles = [face(j, "meld", 2, "T4", x) for j, x in pair]
            result.extend(c.step(sample(i, *tiles), call, [], []))
        return result

    def test_three_pairs_can_prove_three_slots(self):
        ((g, pairs),) = self.triangle(
            [[(10, 100), (12, 130)], [(10, 100), (11, 115)], [(11, 115), (12, 130)]]
        )
        self.assertEqual(g[3], {10, 11, 12})
        self.assertEqual(len(pairs), 3)
        self.assertEqual([t["frame"] for t in g[2]], [2, 3, 3])

    def test_two_positions_and_renumbering_remain_two(self):
        self.assertFalse(
            self.triangle(
                [[(10, 100), (12, 115)], [(10, 100), (11, 115)], [(11, 100), (12, 115)]]
            )
        )
        self.assertFalse(
            self.triangle(
                [
                    [(10, 100), (12, 130)],
                    [(10, 100), (11, 115)],
                    [(11, 115), (12, 130)],
                ],
                99,
            )
        )


class Held(unittest.TestCase):
    def test_edge_names_require_two_real_views_without_changing_input(self):
        op = Recovery()
        a = full_hand(names())
        a[0].update(zone="unknown", seat=None, seat_score=None)
        original = copy.deepcopy(a)
        self.assertEqual(op.step(sample(1, *a))["tiles"][0]["zone"], "unknown")
        self.assertEqual(op.step(sample(2, *a))["tiles"][0]["zone"], "hand")
        self.assertEqual(original, a)
        a[0].update(code=None)
        self.assertIsNone(op.step(sample(3, *a))["tiles"][0]["code"])

    def test_gap_or_wrong_row_does_not_create_a_hand(self):
        for offset in (40, 140):
            a = full_hand(names())
            a[0] = face(1, "meld", 0, a[0]["code"], 120 - offset)
            op = Recovery()
            for f in range(2):
                self.assertEqual(op.step(sample(f, *a))["tiles"][0]["zone"], "meld")

    def test_stale_hand_expires_and_new_view_is_required(self):
        inv = RecoveryInventory()
        tiles = full_hand(names())
        for f in (0, 1):
            inv.step(sample(f, *tiles))
        self.assertEqual({v["ms"] for v in inv.step(sample(99))["items"]}, {200})
        self.assertFalse(inv.step(sample(102))["items"])
        self.assertFalse(inv.step(sample(103, *tiles[:4]))["items"])
        self.assertEqual(len(inv.step(sample(104, *tiles[:4]))["items"]), 4)

    def test_exchange_requires_thirteen_current_faces(self):
        inv = RecoveryInventory()
        cards = names(13)
        for f in (0, 1):
            inv.step(sample(f, *full_hand(cards)))
        cards[:3] = ["B3", "B5", "B8"]
        row = inv.step(sample(2, *full_hand(cards)))
        self.assertIn("exchange_row", [u["kind"] for u in row["updates"]])
        self.assertEqual({v["ms"] for v in row["items"]}, {400})
        self.assertFalse(
            any(
                u["kind"] == "exchange_row"
                for u in inv.step(sample(3, *full_hand(names(12))))["updates"]
            )
        )


class Locations(unittest.TestCase):
    def test_chow_requires_departure_two_backs_and_distinct_arrivals(self):
        c = Chow()
        src = evidence(named(1, 2, "W2"), sample(1))
        arrival = face(5, "meld", 3, "W2", 115)
        p = SimpleNamespace(
            source=src,
            masked=2,
            existing=set(),
            old_seats=set(),
            arrivals={3: [evidence(arrival, sample(f)) for f in (4, 5)]},
        )
        backs = [dict(face(i, "hand", 3, None), surface="back") for i in (6, 7)]
        c.take(sample(3, face(1, "moving", None, None), *backs), p, [src])
        row = sample(
            6, face(6, "meld", 3, "W1", 100), arrival, face(7, "meld", 3, "W3", 130)
        )
        self.assertEqual(c.take(row, p, [src])["removed"], src)
        self.assertIsNone(c.take(row, p, [src, dict(src, id=8)]))
        self.assertIsNone(c.take(sample(7, *row["tiles"], named(1, 2, "W2")), p, [src]))
        p.masked = None
        self.assertIsNone(c.take(row, p, [src]))

    def test_hand_gap_needs_an_older_copy_in_view(self):
        for companion in (False, True):
            land = Landings()
            old = named(3, 3, "B8", 180)
            back = dict(face(5, "hand", 3, None), surface="back")
            land.step(sample(0, old, back, play=3))
            land.step(sample(6, old, back))
            for f in range(7, 10):
                add = named(5, 3, "B8", 153)
                if f == 7:
                    add.update(inferred_link=True, link_reason="hand_gap")
                row = sample(f, add, *([old] if companion else []))
                land.step(row)
                self.assertEqual(len(row["changes"]), int(companion and f == 9))
            if companion:
                self.assertEqual(row["changes"][0]["reported_ms"], 1800)

    def test_real_swap_uses_other_positions_and_keeps_ids_after_confirmation(self):
        land = Landings()
        old = named(1, 2, "B8", 190)
        markers = []
        for n, (x, y) in enumerate(
            [(30, 15), (180, 10), (260, 15), (260, 150), (190, 160), (20, 170)]
        ):
            a = named(10 + n, 3, "T4", x)
            a["quad"] = [[u, v + y - 60] for u, v in a["quad"]]
            markers.append(a)
        land.step(sample(0, old, *markers, play=1))
        land.step(sample(6, old, *markers))
        for f in (7, 8, 9, 10):
            row = sample(
                f,
                named(1, 1, "B8", 210),
                named(2, 2, "B8", 190),
                *markers,
                play=2 if f == 9 else None,
            )
            land.step(row)
            if f == 9:
                self.assertEqual(
                    [(e["id"], e["seat"], e["reported_ms"]) for e in row["changes"]],
                    [(2, 1, 1800)],
                )
            if f >= 9:
                self.assertEqual([t["id"] for t in row["tiles"][:2]], [2, 1])

    def test_duplicate_and_discontinuity(self):
        self.assertTrue(set(PROFILES["v15c"][1]) < set(PROFILES["v16"][1]))
        obs = Observer()
        obs.step(sample(0))
        prior = obs.recovery
        self.assertTrue(obs.step(sample(0))["duplicate"])
        self.assertEqual(len(prior.landings.history), 1)
        self.assertTrue(obs.step(sample(1, reset=True))["reset"])
        self.assertIsNot(prior, obs.recovery)
        disabled = Recovery(("river",))
        disabled.step(sample(1, reset=True))
        self.assertIn("river", disabled.inventory.disabled)

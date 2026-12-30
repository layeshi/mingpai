import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from draw_witness import DrawWitness
from soft_faces import SoftEvidencePool


def tile(i, code, pos, zone="hand", y=100):
    return {
        "id": i,
        "code": code,
        "seat": 0,
        "zone": zone,
        "score": 0.98,
        "surface": "face",
        "state": "clear" if code else "uncertain",
        "confidence": 0.999 if code else 0.65,
        "zone_score": 0.99,
        "seat_score": 0.99,
        "quad": [[pos * 32 + x, y + dy] for x, dy in ((0, 0), (31, 0), (31, 35), (0, 35))],
    }


def row(f, edge=False, hand=None):
    if hand is None:
        hand = [
            tile(i, c, i)
            for i, c in enumerate(
                ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "B1", "B2", "B3", "B3"]
            )
        ]
    items = [
        {"id": t["id"], "code": t["code"], "zone": "hand", "seat": 0, "frame": f, "ms": 200 * f}
        for t in hand
    ]
    return {
        "frame": f,
        "t_ms": 200 * f,
        "segment": 1,
        "reset": False,
        "changes": [],
        "tiles": hand + ([tile(13, edge, 13)] if edge is not False else []),
        "memory": {"items": items, "packs": [], "updates": [], "turn": {"state": "observing"}},
    }


def transfer(i, source):
    return {"kind": "transfer", "previous": source, "zone": "meld", "seat": 0, "id": i}


def call_rows(source="B3", seat=1, pair=(11, 12)):
    start = row(0)
    start["changes"] = [{"kind": "discard", "id": 24, "seat": seat, "code": source}]
    old = start["tiles"]
    rest = [t for t in old if t["id"] not in pair]
    rest = [tile(t["id"], t["code"], j) for j, t in enumerate(rest)]
    meld = [tile(i, old[i]["code"], j, "meld", 0) for j, i in enumerate(pair)]
    meld.append(tile(24, source, 2, "meld", 0))
    after = row(1, hand=rest)
    after["changes"] = [transfer(24, "river")] + [transfer(i, "hand") for i in pair]
    after["tiles"].extend(meld)
    after["memory"]["items"].extend(meld)
    after["memory"]["packs"] = [{"seat": 0}]
    last = copy.deepcopy(after)
    last.update(frame=2, t_ms=400, changes=[])
    return start, after, last


class DrawWitnessTests(unittest.TestCase):
    def start(self, **settings):
        obs = DrawWitness(**settings)
        first = row(0)
        before = copy.deepcopy(first)
        self.assertIsNone(obs.step(first))
        self.assertEqual(first, before)
        return obs

    def test_repeat_and_reacquired_old_tile(self):
        for renumber in (False, True):
            obs = self.start()
            r = row(1)
            if renumber:
                r["tiles"][-1]["id"] = 88
            self.assertIsNone(obs.step(r))
        r = row(1, "B3")
        r["tiles"][-1]["quad"] = r["tiles"][-2]["quad"]
        self.assertIsNone(self.start().step(r))

    def test_same_name_but_distinct_slot(self):
        v = self.start().step(row(1, "B3"))
        self.assertEqual(v["entrant"]["id"], 13)
        self.assertEqual(len(v["hand"]), 14)
        self.assertEqual(v["hand"].count("B3"), 3)

    def test_draw_then_discard_same_and_no_retroactive_selection(self):
        def replay(played):
            obs = self.start()
            candidate = obs.step(row(1, "T9"))
            frozen = copy.deepcopy(candidate)
            end = row(2)
            end["changes"] = [{"kind": "discard", "seat": 0, "id": 13, "code": played}]
            self.assertIsNone(obs.step(end))
            self.assertEqual(candidate, frozen)
            self.assertIsNone(obs.anchor)
            return candidate

        self.assertEqual(replay("T9"), replay("B3"))
        self.assertEqual(replay("T9"), replay("T1"))  # even absent from the hand

    def test_reordering_change_and_moved_slot(self):
        for mode in ("sort", "same_name_swap", "change", "move", "new_memory"):
            with self.subTest(mode=mode):
                obs = self.start()
                r = row(1, "B4")
                h = r["tiles"]
                if mode in ("sort", "same_name_swap"):
                    i = 11 if mode == "same_name_swap" else 0
                    h[i]["quad"], h[i + 1]["quad"] = h[i + 1]["quad"], h[i]["quad"]
                elif mode == "change":
                    h[4]["code"] = "B8"
                elif mode == "move":
                    h[3]["quad"] = tile(3, "W4", 3, y=122)["quad"]
                else:
                    r["memory"]["items"][0]["code"] = "B8"
                self.assertIsNone(obs.step(r))
                self.assertIsNone(obs.step(row(2, "B4")))

    def test_cross_zone_reuse_and_four_copy_limit(self):
        for i in (1, 13):
            obs = self.start()
            r = row(1, "B4")
            r["memory"]["items"].append({"id": i, "code": "B4", "zone": "river"})
            self.assertIsNone(obs.step(r))
        r = row(1, "B3")
        r["memory"]["items"].extend({"id": i, "code": "B3", "zone": "river"} for i in (33, 34))
        self.assertIsNone(self.start().step(r))
        r = row(0)
        r["tiles"].append(tile(13, "T1", 0, "river", 0))
        obs = DrawWitness()
        obs.step(r)
        self.assertIsNone(obs.step(row(1, "T1")))

    def test_early_departure_and_stream_break(self):
        for mode in ("reset", "segment", "duplicate", "time", "discard", "transfer", "pending"):
            with self.subTest(mode=mode):
                obs = self.start()
                self.assertIsNone(obs.step(row(1, None)))
                r = row(2, "B5")
                if mode == "time":
                    r["t_ms"] += 1000
                elif mode == "discard":
                    r["changes"] = [{"kind": "discard", "seat": 0}]
                elif mode == "transfer":
                    r["changes"] = [
                        {"kind": "transfer", "previous": "hand", "seat": 0, "zone": "river"}
                    ]
                elif mode == "pending":
                    r["memory"]["hand_pending"] = True
                else:
                    r[mode] = 2
                self.assertIsNone(obs.step(r))
                self.assertIsNone(obs.step(row(3, "B5")))

    def test_no_face_no_fill_even_after_landing(self):
        obs = self.start(soft=True)
        for f in range(1, 8):
            r = row(f, None)
            if f > 3:
                r["tiles"][-1]["surface"] = "back"
            self.assertIsNone(obs.step(r))
        end = row(8)
        end["changes"] = [{"kind": "discard", "seat": 0, "id": 13, "code": "W1"}]
        self.assertIsNone(obs.step(end))

    def test_soft_only_entrant_needs_independent_pixels(self):
        obs = self.start(soft=True)
        pool = SoftEvidencePool()
        p = np.zeros(28)
        p[:2] = 0.85, 0.15
        for f in range(1, 4):
            vote = pool.add(p, np.full((32, 32, 3), f * 30, np.uint8))
            v = obs.step(row(f, None), {13: (None, vote, None)})
            if f < 3:
                self.assertIsNone(v)
        self.assertTrue(v["used_soft"])
        self.assertEqual(v["hand"][-1], "W1")

    def test_pending_edge_can_be_briefly_occluded(self):
        obs = self.start()
        obs.step(row(1, None))
        r = row(2, "B5")
        del r["tiles"][5:8]
        self.assertEqual(obs.step(r)["hand"][-1], "B5")
        self.assertIsNone(self.start().step(r))

    def test_pung_and_chow_require_source_two_transfers_and_stable_rest(self):
        for source, seat, pair, kind in (("B3", 1, (11, 12), "PENG"), ("W3", 3, (0, 1), "CHI")):
            obs = DrawWitness(draws=False)
            a, b, c = call_rows(source, seat, pair)
            self.assertIsNone(obs.step(a))
            self.assertIsNone(obs.step(b))
            proposal = obs.step(c)
            self.assertEqual(proposal["action"], kind)
            self.assertEqual(len(proposal["hand"]), 11)
            self.assertEqual([i for i, _ in proposal["contributions"]], list(pair))
            self.assertEqual(proposal["stable"], [1, 2])

    def test_invalid_call(self):
        for mode in ("source", "one", "unstable", "wrong_identity", "wrong_seat", "gap"):
            with self.subTest(mode=mode):
                a, b, c = call_rows("W3", 3, (0, 1))
                if mode == "source":
                    a["changes"] = []
                elif mode == "one":
                    b["changes"].pop()
                elif mode == "unstable":
                    c["tiles"][0]["code"] = "T1"
                elif mode == "wrong_identity":
                    for r in (b, c):
                        r["tiles"][-1]["id"] = 99
                elif mode == "wrong_seat":
                    a["changes"][0]["seat"] = 2
                else:
                    c["frame"] = 4
                obs = DrawWitness()
                self.assertEqual([obs.step(r) for r in (a, b, c)], [None] * 3)


if __name__ == "__main__":
    unittest.main()

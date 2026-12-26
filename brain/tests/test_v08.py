"""V08 controls with artificial observations and no footage or answer file."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "vision/tiles"
sys.path.insert(0, str(HERE))
from action_audit import delivery, provenance
from action_memory import Inventory
from blind import PROFILES
from discards import score_discards
from handoff import Handoff
from landings import Landings
from ledger import replay
from tracking import snapshot
from v08 import Observer

H = np.eye(3).tolist()


def tile(i, zone="river", seat=1, code="T2", x=130, seen=5):
    return {
        "id": i,
        "zone": zone,
        "seat": seat,
        "code": code,
        "seen": seen,
        "quad": [[x - 10, 60], [x + 10, 60], [x + 10, 80], [x - 10, 80]],
        "surface": "face" if code else "back",
        "state": "clear",
        "seat_score": 0.99,
        "zone_score": 0.99,
    }


def row(f, *tiles, plays=(), reset=False):
    return {
        "frame": f,
        "t_ms": 200 * f,
        "size": [640, 360],
        "segment": 1 + int(reset),
        "reset": reset,
        "motion": H if f and not reset else None,
        "tiles": list(tiles),
        "groups": snapshot(tiles),
        "reviews": [],
        "changes": [
            {
                "kind": "discard",
                "id": t["id"],
                "seat": t["seat"],
                "code": t["code"],
                "t_ms": 200 * f,
            }
            for t in tiles
            if t["id"] in plays
        ],
    }


class LandingsTest(unittest.TestCase):
    def setUp(self):
        self.gate = Landings()

    def observe(self, f, *tiles, plays=()):
        r = row(f, *tiles, plays=plays)
        self.gate.step(r, r)
        return r

    def test_wait_resume_and_expire(self):
        first = self.observe(0, tile(1), plays=[1])
        self.assertEqual(first["changes"], [])
        self.assertTrue(first["tiles"][0]["pending_landing"])
        self.observe(1)
        self.observe(2, tile(1, code="W1"))
        (event,) = self.observe(3, tile(1))["changes"]
        self.assertEqual((event["t_ms"], event["reported_ms"]), (0, 600))
        self.assertFalse(self.observe(4, tile(1), plays=[1])["changes"])
        self.observe(5, tile(2, seat=2), plays=[2])
        for f in range(6, 11):
            self.observe(f)
        self.assertFalse(self.observe(11, tile(2, seat=2))["changes"])

    def test_bird_pair_on_consecutive_frames(self):
        self.observe(0, tile(1), plays=[1])
        r = self.observe(1, tile(1), tile(2, code="T1"), plays=[2])
        self.assertEqual(r["changes"], [])
        self.assertEqual(r["reviews"], [{"reason": "multiple", "seat": 1, "count": 2}])
        self.assertTrue(all(t["event_uncertain"] for t in r["tiles"]))
        self.assertFalse(self.observe(2, tile(2, code="T1"))["changes"])

    def test_opening_does_not_block_other_player(self):
        r = self.observe(
            0,
            *(tile(j, "hand") for j in range(3, 7)),
            tile(1),
            tile(2, seat=2),
            plays=[1, 2],
        )
        self.assertIsNone(r["tiles"][-2]["code"])
        self.assertEqual(r["reviews"][0]["reason"], "reveal")
        self.assertEqual(
            [e["seat"] for e in self.observe(1, tile(1), tile(2, seat=2))["changes"]],
            [2],
        )

    def test_vacated_wall_requires_positive_history(self):
        for old in (None, tile(9, "river", code="W1"), tile(9, "wall", None, None)):
            with self.subTest(old=old):
                self.gate = Landings()
                for f in range(2):
                    self.observe(f, *([old] if old else []))
                self.observe(2)
                for f in range(3, 6):
                    r = self.observe(
                        f,
                        tile(1, seen=f - 2),
                        tile(2, "hand", 1, None, 240),
                        tile(3, "hand", 1, None, 260),
                    )
                if old and old["zone"] == "wall":
                    self.assertEqual(r["changes"][0]["basis"], "vacated_wall")
                else:
                    self.assertFalse(r["changes"])


class ContinuityTest(unittest.TestCase):
    def vacancy(self, centres=(110,), cut=False):
        h = Handoff()

        def hands(missing):
            return [
                tile(x, "hand", 1, None, x)
                for c in centres
                for x in (c - 20, c, c + 20)
                if not (missing and x == c)
            ]

        for f in range(3):
            h.step(row(f, *hands(f > 0)), H)
        result = row(3, *hands(True), tile(10, seen=1), plays=[10])
        h.step(result, None if cut else H)
        return h, result

    def test_gap_needs_unique_supported_slot_and_camera(self):
        h, r = self.vacancy()
        self.assertEqual(r["tiles"][-1]["link_reason"], "hand_gap")
        self.assertEqual(r["changes"][0]["id"], 110)
        again = row(4, tile(10), tile(110, "hand", 1, None))
        h.step(again, H)
        self.assertEqual(again["tiles"][0]["id"], 110)
        self.assertNotEqual(again["tiles"][1]["id"], 110)
        for _, r in (self.vacancy((110, 250)), self.vacancy(cut=True)):
            self.assertEqual(r["tiles"][-1]["id"], 10)

    def test_draw_needs_an_established_row_and_play(self):
        for play, arrivals, linked in (
            (False, 1, False),
            (True, 2, False),
            (True, 1, True),
        ):
            h = Handoff()
            for f in range(6):
                tiles = [tile(i, "hand", 1, None, 300 + 20 * i) for i in range(1, 8)]
                tiles.append(tile(20, "wall", None, None, 100, 8))
                if not f:
                    tiles.append(tile(21, "wall", None, None, 120, 8))
                if play:
                    tiles.append(tile(22))
                if f == 5:
                    tiles.extend(
                        tile(i, "hand", 1, None, 300 + 20 * i, 1)
                        for i in range(8, 8 + arrivals)
                    )
                h.step(row(f, *tiles), H)
            self.assertEqual(tiles[-1].get("link_reason") == "wall_gap", linked)
            self.assertIsNone(tiles[-1]["code"])

    def test_duplicate_frame_and_cut(self):
        stream = Observer()
        stream.step(row(0))
        stream.tracker.previous["reviews"] = [{"reason": "reveal", "seat": 1}]
        stream.gate.pending[1] = {"seat": 2, "code": "T2", "t_ms": 0}
        repeat = stream.step(row(0))
        self.assertTrue(repeat["duplicate"])
        self.assertFalse(repeat["reviews"] or repeat["changes"])
        self.assertIn(1, stream.gate.pending)
        self.assertTrue(stream.step(row(1, reset=True))["reset"])
        self.assertFalse(stream.gate.pending)


class AuditTest(unittest.TestCase):
    def test_estimate_inside_window_but_report_outside(self):
        ref = {"time": 1.0, "seat": 1, "code": "T2", "seen": 2}
        event = {
            "kind": "discard",
            "seat": 1,
            "code": "T2",
            "t_ms": 2200,
            "reported_ms": 2600,
            "id": 1,
        }
        counts, rows = score_discards([ref], [dict(event, frame=13, segment=1)])
        report = {"discards": {"counts": counts, "rows": rows}}
        r = row(13, tile(1))
        r["changes"] = [event]
        result = delivery(report, [r])
        self.assertEqual(counts["visible_correct"], 1)
        self.assertEqual(result["at_report"]["visible_correct"], 0)
        self.assertEqual(result["held"]["median_ms"], 400)
        self.assertEqual(result["outside_window"], [{"frame": 13, "ms": 1600}])

    def test_memory_witness_must_be_same_segment_and_same_code(self):
        old = row(0, tile(1))
        src = {"frame": 0, "ms": 0, "seat": 1, "zone": "river", "code": "T2", "id": 1}
        for reset, code in [(True, "T2"), (False, "W9"), (False, "T2")]:
            new = row(1, reset=reset)
            witness = [json.dumps(old), json.dumps(new)]
            memo = [dict(old, items=[]), dict(new, items=[dict(src, code=code)])]
            if reset or code != "T2":
                with self.assertRaises(ValueError):
                    provenance(witness, memo)
            else:
                self.assertEqual(provenance(witness, memo)["public_stale"], 1)


class MemoryTest(unittest.TestCase):
    def test_public_duplicates_claim_reset_and_privacy(self):
        inv = Inventory()
        for f in range(2):
            m = inv.step(
                row(
                    f,
                    tile(1),
                    tile(2),
                    tile(3, "hand"),
                    tile(4, "wall", None, None),
                    dict(tile(5), event_uncertain=True),
                )
            )
        self.assertEqual(len(m["items"]), 2)
        for f in range(2, 4):
            m = inv.step(row(f, tile(8)))
        self.assertEqual(len(m["items"]), 2)
        for f in range(4, 6):
            m = inv.step(row(f, tile(1, "meld", 2)))
        self.assertEqual(
            {t["id"]: t["zone"] for t in m["items"]}, {1: "meld", 2: "river"}
        )
        self.assertEqual(inv.step(row(6))["stale"], 2)
        self.assertFalse(inv.step(row(7, reset=True))["items"])

    def test_known_hand_departure_and_separate_expiry(self):
        inv = Inventory()
        hand = [tile(i, "hand", 0, f"W{(i - 1) % 9 + 1}") for i in range(1, 15)]
        for f in range(2):
            inv.step(row(f, *hand))
        played = tile(1, "river", 0, "W1")
        m = inv.step(row(2, played, plays=[1]))
        self.assertEqual(len(m["items"]), 14)
        self.assertEqual(m["stale"], 13)
        self.assertEqual(m["completeness"], "unknown")
        self.assertEqual([t["id"] for t in inv.step(row(102))["items"]], [1])
        self.assertFalse(inv.step(row(153))["items"])

    def test_quads_reduce_expected_hand_size_once_per_pack(self):
        inv = Inventory()
        hand = [tile(i, "hand", 0, f"W{i}") for i in range(1, 5)]
        quads = [tile(i + 10, "meld", 0, "B" + str(i // 4 + 1)) for i in range(12)]
        for f in range(2):
            inv.step(row(f, *hand, *quads))
        self.assertEqual(len(inv.step(row(2))["items"]), 16)

    def test_replay_rejects_modified_memory_and_report_time(self):
        self.assertFalse(
            set(PROFILES["v08"][1]) & {"assessment.py", "ledger.py", "action_rounds.py"}
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tracks"
            observation = row(0, tile(1), plays=[1])
            observation["changes"][0]["reported_ms"] = 0
            observation["memory"] = Inventory().step(observation)

            def check(filename, version="v08"):
                path.write_text(json.dumps(observation) + "\n")
                replay(path, path.with_name(filename), version)

            check("valid")
            with self.assertRaises(ValueError):
                check("legacy", "v07")
            observation["changes"][0]["reported_ms"] = 200
            with self.assertRaises(ValueError):
                check("future")
            observation["changes"][0]["reported_ms"] = 0
            observation["memory"]["items"][0]["code"] = "B7"
            with self.assertRaises(ValueError):
                check("forged")


if __name__ == "__main__":
    unittest.main()

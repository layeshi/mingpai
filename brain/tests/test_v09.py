"""V09 uses only visible observations and never fills a missing set by rule."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "vision/tiles"
sys.path.insert(0, str(HERE))
from action_audit import provenance
from blind import PROFILES
from claim_audit import scores
from ledger import replay
from meld_focus import Focus
from melds import ClaimInventory, MeldVotes
from opening import possible_exchange
from tracking import snapshot
from v09 import Observer


def face(i, zone="river", seat=1, code="T2", x=100):
    return {
        "id": i,
        "zone": zone,
        "seat": seat,
        "code": code,
        "surface": "face",
        "state": "clear" if code else "small",
        "confidence": 0.995 if code else None,
        "zone_score": 0.99,
        "seat_score": 0.99,
        "seen": 3,
        "score": 0.98,
        "quad": [[x - 7, 60], [x + 7, 60], [x + 7, 74], [x - 7, 74]],
    }


def sample(f, *tiles, play=None, reset=False):
    ms = 200 * f
    changes = []
    if play is not None:
        t = next(v for v in tiles if v["id"] == play)
        changes = [
            {
                "kind": "discard",
                "id": play,
                "seat": t["seat"],
                "code": t["code"],
                "t_ms": ms,
                "reported_ms": ms,
            }
        ]
    return {
        "frame": f,
        "t_ms": ms,
        "reset": reset,
        "size": [640, 360],
        "segment": 1 + int(reset),
        "changes": changes,
        "tiles": list(tiles),
        "groups": snapshot(tiles),
        "reviews": [],
        "motion": None if reset or not f else [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    }


def claim_stream():
    rows = [
        sample(0, face(1), face(2, x=200)),
        sample(1, face(1), face(2, x=200), play=1),
    ]
    rows.extend(sample(i, face(1, "meld", 3, None)) for i in (2, 3))
    state = ClaimInventory()
    for r in rows:
        r["memory"] = state.step(r)
    return rows


class PublicEvidence(unittest.TestCase):
    def test_only_the_claimed_copy_moves(self):
        records = claim_stream()
        self.assertFalse(records[2]["memory"]["updates"])
        state = records[3]["memory"]
        self.assertEqual(
            {t["id"]: t["zone"] for t in state["items"]}, {1: "meld", 2: "river"}
        )
        self.assertEqual(state["updates"][0]["origin_frame"], 1)
        moved = next(t for t in state["items"] if t["id"] == 1)
        self.assertEqual(
            (moved["frame"], moved["ms"], moved["move"]["frame"]), (1, 200, 3)
        )
        self.assertIsNone(records[3]["tiles"][0]["code"])
        self.assertEqual(records[3]["groups"][0]["known"], 0)
        self.assertEqual(len(records[1]["memory"]["items"]), 2)

    def test_no_relocation_on_weak_or_conflicting_evidence(self):
        cases = [
            face(9, "meld", 2),
            face(1, "meld", 1),
            face(1, "meld", 2, "B4"),
            dict(face(1, "meld", 2, None), surface="back"),
            dict(face(1, "meld", 2, None), event_uncertain=True),
            dict(face(1, "meld", 2, None), zone_score=0.61),
        ]
        for t in cases:
            with self.subTest(item=t):
                state = ClaimInventory()
                state.step(sample(0, face(1), play=1))
                for f in (1, 2):
                    self.assertFalse(state.step(sample(f, t))["updates"])

    def test_reset_new_discard_and_expiration(self):
        for row in (sample(1, reset=True), sample(1, face(5), play=5), sample(16)):
            state = ClaimInventory()
            state.step(sample(0, face(1), play=1))
            state.step(row)
            for f in range(row["frame"] + 1, row["frame"] + 3):
                self.assertFalse(
                    state.step(sample(f, face(1, "meld", 2, None)))["updates"]
                )

    def test_incompatible_singleton_cannot_start_another_set(self):
        state = ClaimInventory()
        state.step(sample(0, face(1), play=1))
        for f in range(1, 5):
            m = state.step(
                sample(f, face(1, "meld", 2, None), face(3, "meld", 2, "W4"))
            )
        self.assertEqual([t["code"] for t in m["items"]], ["T2"])
        self.assertFalse(state.step(sample(151))["items"])

    def test_audit_needs_two_landing_frames_and_name_source(self):
        rows = claim_stream()

        def verify(rows):
            return provenance(
                map(json.dumps, rows), [dict(r, **r["memory"]) for r in rows]
            )

        self.assertEqual(verify(rows)["transfers"], 1)
        for index, field, value in [
            (1, "code", "B4"),
            (2, "seat", 2),
            (3, "surface", "back"),
        ]:
            bad = copy.deepcopy(rows)
            bad[index]["tiles"][0][field] = value
            with self.assertRaises(ValueError):
                verify(bad)
        rows[3]["memory"]["items"][0]["frame"] = 30
        with self.assertRaises(ValueError):
            verify(rows)

    def test_replay_requires_the_exact_memory_update(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / "frames"
            rows = claim_stream()

            def run(name):
                source.write_text("".join(json.dumps(r) + "\n" for r in rows))
                replay(source, folder / name, "v09")

            run("ok")
            rows[-1]["memory"]["updates"] = []
            with self.assertRaises(ValueError):
                run("bad")
        self.assertNotIn("claim_audit.py", PROFILES["v09"][1])
        self.assertNotIn("claim_rounds.py", PROFILES["v09"][1])
        self.assertNotIn("ledger.py", PROFILES["v09"][1])

    def test_claim_does_not_credit_incomplete_set(self):
        report = {
            "state": {
                "claims": [
                    {
                        "extra_in_river": 0,
                        "meld_complete": False,
                        "source_observed": True,
                    },
                    {
                        "extra_in_river": 1,
                        "meld_complete": True,
                        "source_observed": True,
                    },
                ],
                "positions": [],
            }
        }
        self.assertEqual(scores(report)["both"], 0)
        self.assertEqual(scores(report)["calls"], 2)


class OpeningHand(unittest.TestCase):
    def hand(self, changed=False):
        names = ["T1", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9"]
        names += ["W1", "W1", "W2"] if changed else ["B7", "B8", "B9"]
        return [face(i + 1, "hand", 0, code) for i, code in enumerate(names)]

    def build(self, disturb=True):
        state = ClaimInventory()
        backs = [
            dict(face(100 * s + i, "hand", s, None), surface="back")
            for i in range(12)
            for s in (1, 2)
        ]
        for f in (0, 1):
            state.step(sample(f, *self.hand(), *backs))
        for f in range(2, 6):
            moving = (
                [face(50 + k, "moving", None, None) for k in range(3)]
                if disturb
                else []
            )
            m = state.step(sample(f, *backs[:20], *moving))
        return state, m

    def test_unreadable_exchange_invalidates_old_row(self):
        state, m = self.build()
        self.assertTrue(m["hand_pending"])
        self.assertEqual(m["items"], [])
        m = state.step(sample(6, *self.hand(True)[:4]))
        self.assertTrue(m["hand_pending"])
        self.assertEqual(len(m["items"]), 4)
        self.assertFalse(m["updates"])
        m = state.step(sample(7, *self.hand(True)))
        (u,) = m["updates"]
        self.assertEqual(u["removed"], ["B7", "B8", "B9"])
        self.assertEqual(u["added"], ["W1", "W1", "W2"])
        self.assertFalse(m["hand_pending"])

    def test_one_weak_row_cannot_confirm_replacement(self):
        state, _ = self.build()
        hand = self.hand(True)
        hand[0]["confidence"] = 0.88
        m = state.step(sample(6, *hand))
        self.assertTrue(m["hand_pending"])
        self.assertFalse(m["updates"])
        self.assertFalse(possible_exchange(["W1", "T1", "T2"], ["B7", "B8", "B9"]))
        m = state.step(sample(7, *hand))
        self.assertFalse(m["hand_pending"])

    def test_ordinary_pan_preserves_the_hand(self):
        _, m = self.build(False)
        self.assertEqual(len(m["items"]), 13)
        self.assertFalse(m["hand_pending"])


class LocalReading(unittest.TestCase):
    def test_tiny_face_requires_agreement_and_public_seat(self):
        for seat, exposed in ((2, False), (None, False), (2, True)):
            stream = MeldVotes()
            for f in (0, 1):
                t = face(1, "meld", seat, None)
                others = (
                    [face(i, "hand", 2, None) for i in range(2, 6)] if exposed else []
                )
                stream.step(sample(f, t, *others), {1: ("B1", 0.99)})
                self.assertEqual(
                    t["code"], "B1" if f and seat and not exposed else None
                )

    def test_never_fill_a_gap_without_its_own_box(self):
        focus = Focus()
        focus.remember(
            [{"kind": "river_to_meld", "id": 1, "code": "T2", "seat": 2, "ms": 0}]
        )
        for f, middle in enumerate((None, "W3", "T2", "T2")):
            group = {i: face(i, "meld", 2, None, x) for i, x in ((1, 100), (2, 134))}
            boxes = [face(i, "meld", 2, "T2", x) for i, x in ((1, 100), (2, 134))]
            if middle:
                boxes.append(face(3, "meld", 2, middle, 117))
            r = sample(f, *group.values())
            focus.merge(r, group, boxes)
            self.assertEqual(len(r["tiles"]), 2 + int(middle == "T2"))
            if middle == "T2":
                self.assertEqual(r["tiles"][-1]["zoom_repeat"], f == 3)
                self.assertEqual(r["tiles"][-1]["between"], [1, 2])

    def test_duplicate_cannot_reannounce_and_cut_clears_focus(self):
        stream = Observer()
        r = stream.step(sample(0))
        r["memory"]["updates"].append({"kind": "hand_unsettled"})
        self.assertFalse(stream.step(sample(0))["memory"]["updates"])
        stream.focus.anchor = {"id": 1}
        self.assertTrue(stream.step(sample(1, reset=True))["reset"])
        self.assertIsNone(stream.focus.anchor)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for causal occupancy review (task 04)."""

import copy
import gzip
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "brain/vision/tiles"))

from occupancy_review import OccupancyReview


def _quad(cx, cy, w=24.0, h=12.0):
    hw, hh = w * 0.5, h * 0.5
    return [
        [cx - hw, cy - hh],
        [cx + hw, cy - hh],
        [cx + hw, cy + hh],
        [cx - hw, cy + hh],
    ]


def _tile(
    tid,
    code,
    zone,
    seat,
    *,
    state="clear",
    confidence=0.99,
    zone_score=0.99,
    seat_score=1.0,
    surface="face",
    cx=300.0,
    cy=300.0,
    w=24.0,
    h=12.0,
    border=False,
    event_uncertain=False,
    region_conflict=False,
):
    t = {
        "id": tid,
        "code": code,
        "zone": zone,
        "seat": seat,
        "state": state,
        "confidence": confidence,
        "zone_score": zone_score,
        "seat_score": seat_score,
        "surface": surface,
        "quad": _quad(cx, cy, w, h),
    }
    if border:
        t["border"] = True
    if event_uncertain:
        t["event_uncertain"] = True
    if region_conflict:
        t["region_conflict"] = True
    return t


def _item(tid, code, zone, seat, frame, ms=None, pack=None):
    it = {
        "id": tid,
        "code": code,
        "zone": zone,
        "seat": seat,
        "frame": frame,
        "ms": float(frame * 200) if ms is None else float(ms),
    }
    if pack is not None:
        it["pack"] = pack
    return it


def _pack(num, seat, codes, ids, frame, kind=None):
    if kind is None:
        if len(codes) == 4:
            kind = "kong"
        elif len(set(codes)) == 1:
            kind = "pung"
        else:
            kind = "chow"
    return {
        "pack": num,
        "seat": seat,
        "kind": kind,
        "codes": list(codes),
        "ids": list(ids),
        "first_frame": max(0, frame - 1),
        "frame": frame,
        "ms": float(frame * 200),
        "disputed": False,
    }


def _row(
    frame,
    items,
    *,
    t_ms=None,
    segment=0,
    reset=False,
    duplicate=False,
    tiles=None,
    changes=None,
    updates=None,
    packs=None,
    turn=None,
    hand_pending=False,
    extra=None,
):
    now = float(frame * 200) if t_ms is None else float(t_ms)
    counts = Counter(t["code"] for t in items)
    conflict = any(n > 4 for n in counts.values())
    if turn is None:
        turn = {"state": "conflict"} if conflict else {"state": "observing"}
    row = {
        "frame": frame,
        "t_ms": now,
        "segment": segment,
        "size": [1024, 576],
        "reset": reset,
        "duplicate": duplicate,
        "tiles": list(tiles or []),
        "changes": list(changes or []),
        "reviews": [],
        "groups": [],
        "memory": {
            "items": list(items),
            "stale": sum(t["ms"] < now for t in items),
            "pending": 0,
            "conflict": conflict,
            "completeness": "unknown",
            "updates": list(updates or []),
            "hand_pending": hand_pending,
            "packs": list(packs or []),
            "turn": dict(turn),
        },
    }
    if extra:
        row.update(extra)
    return row


def _hand_items(codes, start_id, frame):
    return [
        _item(start_id + idx, code, "hand", 0, frame) for idx, code in enumerate(codes)
    ]


def _dev_sources():
    # Only the local archived observation files are necessary, no videos.
    path = ROOT / "brain/evidence/vision-joint/blind-games.json.gz"
    if not path.is_file():
        return {}
    with gzip.open(path) as f:
        games = json.load(f)
    return {
        str(g["seed"]): ROOT / "build/v184/new/sealed" / g["clip"] / "v19.tracks.gz"
        for g in games
        if g["group"] == "regular"
    }


class OccupancyReviewTests(unittest.TestCase):
    def test_own_pung_stale_hand_residue_and_native_release(self):
        """Own pung via separate_row with direct river->meld transfer clears 2 stale hand copies and releases on native refresh."""
        review = OccupancyReview()
        base_hand = [
            "W2",
            "W2",
            "W4",
            "W5",
            "W5",
            "W7",
            "W8",
            "T2",
            "T2",
            "T3",
            "T8",
            "T9",
            "T9",
        ]
        stale_hand = _hand_items(base_hand, 10, 100)

        # f110: seat 2 discards W2 (id=310)
        r1 = _row(
            110,
            [_item(310, "W2", "river", 2, 110)] + stale_hand,
            changes=[
                {
                    "kind": "discard",
                    "id": 310,
                    "seat": 2,
                    "code": "W2",
                    "t_ms": 22000.0,
                    "reported_ms": 22000.0,
                }
            ],
            tiles=[_tile(310, "W2", "river", 2)],
        )
        out1 = review.step(r1)
        self.assertFalse(out1["memory"]["conflict"])

        # f111: id=310 transfers river -> meld seat 0
        r2 = _row(
            111,
            [_item(310, "W2", "river", 2, 110)] + stale_hand,
            changes=[
                {
                    "kind": "transfer",
                    "id": 310,
                    "previous": "river",
                    "zone": "meld",
                    "seat": 0,
                    "code": "W2",
                    "t_ms": 22200.0,
                }
            ],
            tiles=[_tile(310, "W2", "meld", 0)],
        )
        review.step(r2)

        # f112: pack 1 confirmed via separate_row, stale 13-tile hand still retains both old W2s (ids 10, 11)
        meld_items = [
            _item(310, "W2", "meld", 0, 112, pack=1),
            _item(321, "W2", "meld", 0, 112, pack=1),
            _item(326, "W2", "meld", 0, 112, pack=1),
        ]
        pack1 = _pack(1, 0, ["W2", "W2", "W2"], [310, 321, 326], 112)
        r3 = _row(
            112,
            meld_items + stale_hand,
            packs=[pack1],
            updates=[
                {
                    "kind": "separate_row",
                    "frame": 112,
                    "ms": 22400.0,
                    "arrivals": meld_items,
                    "first_frame": 111,
                    "hand": 400,
                },
                {
                    "kind": "pack_confirmed",
                    "pack": 1,
                    "seat": 0,
                    "codes": ["W2", "W2", "W2"],
                    "ids": [310, 321, 326],
                    "first_frame": 111,
                    "frame": 112,
                    "ms": 22400.0,
                    "previous": [],
                },
            ],
            tiles=[
                _tile(310, "W2", "meld", 0, cx=120, cy=400),
                _tile(321, "W2", "meld", 0, cx=150, cy=400),
                _tile(326, "W2", "meld", 0, cx=180, cy=400),
                _tile(400, "W4", "hand", 0, cx=350, cy=450),
            ],
            extra={"custom_flag": "keep_me"},
        )
        orig_r3 = copy.deepcopy(r3)
        out3 = review.step(r3)
        # Input must not be mutated and all fields preserved
        self.assertEqual(r3, orig_r3)
        self.assertEqual(out3["custom_flag"], "keep_me")
        self.assertFalse(out3["memory"]["conflict"])
        # Stale hand was NOT refreshed on this frame, so turn must be stale (never forged ready)
        self.assertEqual(out3["memory"]["turn"]["state"], "stale")
        hand_out = [t for t in out3["memory"]["items"] if t["zone"] == "hand"]
        self.assertEqual(len(hand_out), 11)
        self.assertEqual(Counter(t["code"] for t in out3["memory"]["items"])["W2"], 3)
        self.assertIn("occupancyReview", out3)
        self.assertTrue(out3["occupancyReview"]["removed"])

        # f113: native observer still emits stale 13-tile hand; suppression persists without double subtraction
        r4 = _row(113, meld_items + stale_hand, packs=[pack1])
        out4 = review.step(r4)
        self.assertFalse(out4["memory"]["conflict"])
        self.assertEqual(
            len([t for t in out4["memory"]["items"] if t["zone"] == "hand"]), 11
        )

        # f114: native observer updates hand to 10 fresh tiles (after discarding T8); suppression releases
        fresh_hand = _hand_items(
            ["W4", "W5", "W5", "W7", "W8", "T2", "T2", "T3", "T9", "T9"], 500, 114
        )
        r5 = _row(114, meld_items + fresh_hand, packs=[pack1])
        out5 = review.step(r5)
        self.assertFalse(out5["memory"]["conflict"])
        self.assertEqual(
            len([t for t in out5["memory"]["items"] if t["zone"] == "hand"]), 10
        )
        self.assertTrue(out5["occupancyReview"]["released"])
        self.assertEqual(out5["occupancyReview"]["activeCount"], 0)

    def test_own_chow_removes_only_two_actual_contributed_tiles(self):
        """After seat 0 eats W5 from seat 3 (W4-W5-W6), only W4 and W6 are withdrawn; seat 0's own W5 remains."""
        review = OccupancyReview()
        # Seat 0 holds W4, W5 (extra!), W6 plus 10 others; rivers also have 3 W4 so stale W4 causes count=5
        base_hand = [
            "W4",
            "W5",
            "W6",
            "B1",
            "B2",
            "B3",
            "B5",
            "B6",
            "B7",
            "T2",
            "T3",
            "T4",
            "T9",
        ]
        stale_hand = _hand_items(base_hand, 10, 50)
        other_w4_rivers = [
            _item(1, "W4", "river", 1, 20),
            _item(2, "W4", "river", 2, 30),
            _item(3, "W4", "river", 3, 40),
        ]

        # f60: left seat (seat 3) discards W5 (id=200)
        review.step(
            _row(
                60,
                other_w4_rivers + [_item(200, "W5", "river", 3, 60)] + stale_hand,
                changes=[
                    {
                        "kind": "discard",
                        "id": 200,
                        "seat": 3,
                        "code": "W5",
                        "t_ms": 12000.0,
                        "reported_ms": 12000.0,
                    }
                ],
                tiles=[_tile(200, "W5", "river", 3)],
            )
        )
        # f61: id=200 transfers river -> meld seat 0
        review.step(
            _row(
                61,
                other_w4_rivers + [_item(200, "W5", "river", 3, 60)] + stale_hand,
                changes=[
                    {
                        "kind": "transfer",
                        "id": 200,
                        "previous": "river",
                        "zone": "meld",
                        "seat": 0,
                        "code": "W5",
                        "t_ms": 12200.0,
                    }
                ],
                tiles=[_tile(200, "W5", "meld", 0)],
            )
        )
        # f62: chow W4-W5-W6 confirmed; stale hand still has W4, W5, W6 -> W4 count = 5 (3 rivers + 1 meld + 1 stale hand)
        meld_items = [
            _item(201, "W4", "meld", 0, 62, pack=1),
            _item(200, "W5", "meld", 0, 62, pack=1),
            _item(202, "W6", "meld", 0, 62, pack=1),
        ]
        pack1 = _pack(1, 0, ["W4", "W5", "W6"], [201, 200, 202], 62, kind="chow")
        out = review.step(
            _row(
                62,
                other_w4_rivers + meld_items + stale_hand,
                packs=[pack1],
                updates=[
                    {
                        "kind": "pack_confirmed",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["W4", "W5", "W6"],
                        "ids": [201, 200, 202],
                        "first_frame": 61,
                        "frame": 62,
                        "ms": 12400.0,
                        "previous": [],
                    }
                ],
            )
        )
        self.assertFalse(out["memory"]["conflict"])
        hand_codes = Counter(
            t["code"] for t in out["memory"]["items"] if t["zone"] == "hand"
        )
        self.assertEqual(sum(hand_codes.values()), 11)
        self.assertEqual(hand_codes["W4"], 0)
        self.assertEqual(hand_codes["W6"], 0)
        # Seat 0's own W5 was NOT contributed to the chow and MUST remain!
        self.assertEqual(hand_codes["W5"], 1)
        # All 3 legal W4s in rivers are preserved!
        river_w4 = [
            t
            for t in out["memory"]["items"]
            if t["zone"] == "river" and t["code"] == "W4"
        ]
        self.assertEqual(len(river_w4), 3)

    def test_chow_from_non_left_seat_rejected_and_stays_paused(self):
        """A chow cannot be claimed from seat 1 or 2; insufficient legal source keeps conflict paused."""
        review = OccupancyReview()
        stale_hand = _hand_items(
            [
                "W4",
                "W5",
                "W6",
                "B1",
                "B2",
                "B3",
                "B5",
                "B6",
                "B7",
                "T2",
                "T3",
                "T4",
                "T9",
            ],
            10,
            50,
        )
        other_w4 = [
            _item(1, "W4", "river", 1, 20),
            _item(2, "W4", "river", 2, 30),
            _item(3, "W4", "river", 3, 40),
        ]
        review.step(
            _row(
                60,
                other_w4 + [_item(200, "W5", "river", 1, 60)] + stale_hand,
                changes=[
                    {
                        "kind": "discard",
                        "id": 200,
                        "seat": 1,
                        "code": "W5",
                        "t_ms": 12000.0,
                        "reported_ms": 12000.0,
                    }
                ],
            )
        )
        review.step(
            _row(
                61,
                other_w4 + [_item(200, "W5", "river", 1, 60)] + stale_hand,
                changes=[
                    {
                        "kind": "transfer",
                        "id": 200,
                        "previous": "river",
                        "zone": "meld",
                        "seat": 0,
                        "code": "W5",
                        "t_ms": 12200.0,
                    }
                ],
            )
        )
        meld_items = [
            _item(201, "W4", "meld", 0, 62, pack=1),
            _item(200, "W5", "meld", 0, 62, pack=1),
            _item(202, "W6", "meld", 0, 62, pack=1),
        ]
        pack1 = _pack(1, 0, ["W4", "W5", "W6"], [201, 200, 202], 62, kind="chow")
        out = review.step(
            _row(
                62,
                other_w4 + meld_items + stale_hand,
                packs=[pack1],
                updates=[
                    {
                        "kind": "pack_confirmed",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["W4", "W5", "W6"],
                        "ids": [201, 200, 202],
                        "first_frame": 61,
                        "frame": 62,
                        "ms": 12400.0,
                        "previous": [],
                    }
                ],
            )
        )
        self.assertTrue(out["memory"]["conflict"])
        self.assertEqual(out["memory"]["turn"]["state"], "conflict")
        self.assertEqual(
            len(out["memory"]["items"]), len(other_w4 + meld_items + stale_hand)
        )

    def test_in_progress_call_renumbered_tile_protects_fourth_in_other_river(self):
        """Renumbered hand tile (351->442) enters meld after river_to_meld while 4th B9 stays in seat 3 river."""
        review = OccupancyReview()
        pack_prev = _pack(2, 0, ["T7", "T8", "T9"], [101, 102, 103], 100, kind="chow")
        prev_meld = [
            _item(101, "T7", "meld", 0, 100, pack=2),
            _item(102, "T8", "meld", 0, 100, pack=2),
            _item(103, "T9", "meld", 0, 100, pack=2),
        ]
        river_fourth = _item(217, "B9", "river", 3, 180)
        stale_hand = [
            _item(351, "B9", "hand", 0, 160),
            _item(398, "B9", "hand", 0, 160),
            *_hand_items(["W3", "W5", "B8", "B8", "T1", "T1", "T4", "T5"], 360, 160),
        ]

        # f190: seat 1 discards B9 (430), seat 3 river 217 visible, 398 visible in hand
        review.step(
            _row(
                190,
                prev_meld
                + [river_fourth, _item(430, "B9", "river", 1, 190)]
                + stale_hand,
                packs=[pack_prev],
                changes=[
                    {
                        "kind": "discard",
                        "id": 430,
                        "seat": 1,
                        "code": "B9",
                        "t_ms": 38000.0,
                        "reported_ms": 38000.0,
                    }
                ],
                tiles=[
                    _tile(217, "B9", "river", 3),
                    _tile(430, "B9", "river", 1),
                    _tile(398, "B9", "hand", 0),
                ],
            )
        )
        # f191: renumbered tile 442 clearly observed in hand seat 0 (replacing unseen 351)
        review.step(
            _row(
                191,
                prev_meld
                + [river_fourth, _item(430, "B9", "river", 1, 190)]
                + stale_hand,
                packs=[pack_prev],
                tiles=[
                    _tile(217, "B9", "river", 3),
                    _tile(442, "B9", "hand", 0),
                    _tile(398, "B9", "hand", 0),
                ],
            )
        )
        # f192: river_to_meld for 430 (seat 0)
        review.step(
            _row(
                192,
                prev_meld + [river_fourth] + stale_hand,
                packs=[pack_prev],
                updates=[
                    {
                        "kind": "river_to_meld",
                        "id": 430,
                        "code": "B9",
                        "source": 1,
                        "seat": 0,
                        "frame": 192,
                        "origin_frame": 190,
                        "ms": 38400.0,
                    }
                ],
                tiles=[
                    _tile(217, "B9", "river", 3),
                    _tile(430, "B9", "meld", 0),
                    _tile(398, "B9", "hand", 0),
                ],
            )
        )
        # f193: 430 and 442 both confirmed in meld seat 0 while 398 is moving -> 5 B9s in memory!
        r_conflict = _row(
            193,
            prev_meld
            + [
                _item(430, "B9", "meld", 0, 193),
                _item(442, "B9", "meld", 0, 193),
                _item(217, "B9", "river", 3, 193),
            ]
            + stale_hand,
            packs=[pack_prev],
            tiles=[
                _tile(217, "B9", "river", 3),
                _tile(430, "B9", "meld", 0),
                _tile(442, "B9", "meld", 0),
                _tile(398, "B9", "moving", None),
            ],
        )
        out = review.step(r_conflict)
        self.assertFalse(out["memory"]["conflict"])
        b9_items = [t for t in out["memory"]["items"] if t["code"] == "B9"]
        self.assertEqual(len(b9_items), 4)
        # Seat 3's river 217 MUST be preserved!
        self.assertTrue(
            any(
                t["id"] == 217 and t["zone"] == "river" and t["seat"] == 3
                for t in b9_items
            )
        )
        # Moving hand tile 398 MUST be preserved; only stale unseen 351 is withdrawn!
        self.assertTrue(any(t["id"] == 398 and t["zone"] == "hand" for t in b9_items))
        self.assertFalse(any(t["id"] == 351 for t in b9_items))

        # f194: native pack_confirmed + hand_to_pack natively drops 351 and 398 -> suppression releases cleanly
        pack3 = _pack(3, 0, ["B9", "B9", "B9"], [398, 430, 442], 194)
        meld_b9 = [
            _item(398, "B9", "meld", 0, 194, pack=3),
            _item(430, "B9", "meld", 0, 194, pack=3),
            _item(442, "B9", "meld", 0, 194, pack=3),
        ]
        hand_after = [t for t in stale_hand if t["id"] not in (351, 398)]
        out_rel = review.step(
            _row(
                194,
                prev_meld + meld_b9 + [_item(217, "B9", "river", 3, 194)] + hand_after,
                packs=[pack_prev, pack3],
                updates=[
                    {
                        "kind": "pack_confirmed",
                        "pack": 3,
                        "seat": 0,
                        "codes": ["B9", "B9", "B9"],
                        "ids": [398, 430, 442],
                        "first_frame": 193,
                        "frame": 194,
                        "ms": 38800.0,
                        "previous": [],
                    },
                    {
                        "kind": "hand_to_pack",
                        "pack": 3,
                        "seat": 0,
                        "removed": [_item(351, "B9", "hand", 0, 160)],
                        "codes": ["B9", "B9", "B9"],
                        "frame": 194,
                        "ms": 38800.0,
                    },
                ],
                turn={"state": "stale"},
            )
        )
        self.assertFalse(out_rel["memory"]["conflict"])
        self.assertTrue(out_rel["occupancyReview"]["released"])
        self.assertEqual(out_rel["occupancyReview"]["activeCount"], 0)
        self.assertEqual(
            len([t for t in out_rel["memory"]["items"] if t["code"] == "B9"]), 4
        )

    def test_unknown_source_pack_stays_paused(self):
        """Pack confirmed without any causal external river source MUST remain conflict/paused."""
        review = OccupancyReview()
        stale_hand = _hand_items(
            [
                "W2",
                "W2",
                "W4",
                "W5",
                "W5",
                "W7",
                "W8",
                "T2",
                "T2",
                "T3",
                "T8",
                "T9",
                "T9",
            ],
            10,
            100,
        )
        review.step(_row(110, stale_hand))
        meld_items = [
            _item(310, "W2", "meld", 0, 111, pack=1),
            _item(321, "W2", "meld", 0, 111, pack=1),
            _item(326, "W2", "meld", 0, 111, pack=1),
        ]
        pack1 = _pack(1, 0, ["W2", "W2", "W2"], [310, 321, 326], 111)
        out = review.step(
            _row(
                111,
                meld_items + stale_hand,
                packs=[pack1],
                updates=[
                    {
                        "kind": "separate_row",
                        "frame": 111,
                        "ms": 22200.0,
                        "arrivals": meld_items,
                        "first_frame": 110,
                        "hand": 400,
                    },
                    {
                        "kind": "pack_confirmed",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["W2", "W2", "W2"],
                        "ids": [310, 321, 326],
                        "first_frame": 110,
                        "frame": 111,
                        "ms": 22200.0,
                        "previous": [],
                    },
                ],
            )
        )
        self.assertTrue(out["memory"]["conflict"])
        self.assertEqual(out["memory"]["turn"]["state"], "conflict")
        self.assertEqual(len(out["memory"]["items"]), len(meld_items + stale_hand))

    def test_projection_overlap_contradicted_unconfirmed_opponent_meld_and_fresh_ready(
        self,
    ):
        """Overlapping self-contradicted unconfirmed seat-3 meld W5 is removed, protecting seat-3 river W5 and restoring fresh ready."""
        review = OccupancyReview()
        pack_w5 = _pack(2, 0, ["W5", "W5", "W5"], [594, 595, 596], 449)
        pack_w2 = _pack(1, 0, ["W2", "W2", "W2"], [597, 598, 599], 251)
        own_packs_items = [
            _item(597, "W2", "meld", 0, 500, pack=1),
            _item(598, "W2", "meld", 0, 500, pack=1),
            _item(599, "W2", "meld", 0, 500, pack=1),
            _item(594, "W5", "meld", 0, 500, pack=2),
            _item(595, "W5", "meld", 0, 500, pack=2),
            _item(596, "W5", "meld", 0, 500, pack=2),
        ]
        # f500: track 517 overlaps neighbor 546 (W4) while read as W5
        review.step(
            _row(
                500,
                own_packs_items
                + [_item(546, "W4", "meld", 3, 500), _item(517, "W5", "meld", 3, 500)],
                packs=[pack_w2, pack_w5],
                tiles=[
                    _tile(546, "W4", "meld", 3, cx=300.0, cy=200.0, w=25.0, h=10.0),
                    _tile(517, "W5", "meld", 3, cx=302.0, cy=194.0, w=25.0, h=16.0),
                ],
            )
        )
        # f501: track 517 itself flips to W4 in meld seat 3
        review.step(
            _row(
                501,
                own_packs_items
                + [_item(546, "W4", "meld", 3, 501), _item(517, "W4", "meld", 3, 501)],
                packs=[pack_w2, pack_w5],
                tiles=[
                    _tile(546, "W4", "meld", 3, cx=300.0, cy=200.0, w=25.0, h=10.0),
                    _tile(
                        517,
                        "W4",
                        "meld",
                        3,
                        cx=302.0,
                        cy=194.0,
                        w=25.0,
                        h=14.0,
                        state="uncertain",
                        confidence=0.86,
                    ),
                ],
            )
        )
        # f502: seat 3 discards real 4th W5 (id=543); track 517 flips back to W5 while own 8-tile hand is freshly observed!
        fresh_hand8 = _hand_items(
            ["W7", "W8", "T1", "T2", "T3", "T8", "T9", "T9"], 610, 502
        )
        out = review.step(
            _row(
                502,
                own_packs_items
                + [
                    _item(546, "W4", "meld", 3, 501),
                    _item(517, "W5", "meld", 3, 502),
                    _item(543, "W5", "river", 3, 502),
                ]
                + fresh_hand8,
                packs=[pack_w2, pack_w5],
                tiles=[
                    _tile(543, "W5", "river", 3, cx=600.0, cy=300.0),
                    _tile(546, "W4", "meld", 3, cx=300.0, cy=200.0, w=25.0, h=10.0),
                    _tile(517, "W5", "meld", 3, cx=302.0, cy=194.0, w=25.0, h=16.0),
                ],
            )
        )
        self.assertFalse(out["memory"]["conflict"])
        # Fresh 8-tile hand with unmodified own items restores ready state
        self.assertEqual(
            out["memory"]["turn"], {"state": "ready", "frame": 502, "ms": 100400.0}
        )
        # Real 4th W5 in seat 3 river and unconfirmed W4 meld tile 546 MUST remain (no fake W4 invented for 517!)
        w5_items = [t for t in out["memory"]["items"] if t["code"] == "W5"]
        self.assertEqual(len(w5_items), 4)
        self.assertTrue(
            any(
                t["id"] == 543 and t["zone"] == "river" and t["seat"] == 3
                for t in w5_items
            )
        )
        self.assertFalse(any(t["id"] == 517 for t in out["memory"]["items"]))
        self.assertEqual(
            [
                t["id"]
                for t in out["memory"]["items"]
                if t["zone"] == "meld" and t["seat"] == 3
            ],
            [546],
        )

        # f503: 517 natively flips back to W4 -> suppression releases cleanly
        out_rel = review.step(
            _row(
                503,
                own_packs_items
                + [
                    _item(546, "W4", "meld", 3, 503),
                    _item(517, "W4", "meld", 3, 503),
                    _item(543, "W5", "river", 3, 503),
                ]
                + fresh_hand8,
                packs=[pack_w2, pack_w5],
            )
        )
        self.assertFalse(out_rel["memory"]["conflict"])
        self.assertTrue(out_rel["occupancyReview"]["released"])

    def test_two_consecutive_misreads_without_contradiction_or_overlap_stays_paused(
        self,
    ):
        """Counterexample (like 2160752 reading T7 as T1 for 2 frames): clean non-overlapping non-contradicted misread MUST stay paused."""
        review = OccupancyReview()
        pack_t1 = _pack(1, 0, ["T1", "T1", "T1"], [10, 11, 12], 50)
        pack_items = [
            _item(10, "T1", "meld", 0, 100, pack=1),
            _item(11, "T1", "meld", 0, 100, pack=1),
            _item(12, "T1", "meld", 0, 100, pack=1),
        ]
        river_t1 = _item(20, "T1", "river", 2, 90)
        # Seat 3 unconfirmed meld track 99 cleanly misread as T1 on 2 consecutive frames with NO prior alternate code and NO overlap
        review.step(
            _row(
                100,
                pack_items + [river_t1],
                packs=[pack_t1],
                tiles=[
                    _tile(20, "T1", "river", 2, cx=500, cy=250),
                    _tile(99, "T1", "meld", 3, cx=200, cy=150, w=24, h=12),
                    _tile(98, "T3", "meld", 3, cx=200, cy=180, w=24, h=12),
                ],
            )
        )
        out = review.step(
            _row(
                101,
                pack_items + [river_t1, _item(99, "T1", "meld", 3, 101)],
                packs=[pack_t1],
                tiles=[
                    _tile(20, "T1", "river", 2, cx=500, cy=250),
                    _tile(99, "T1", "meld", 3, cx=200, cy=150, w=24, h=12),
                    _tile(98, "T3", "meld", 3, cx=200, cy=180, w=24, h=12),
                ],
            )
        )
        self.assertTrue(out["memory"]["conflict"])
        self.assertEqual(out["memory"]["turn"]["state"], "conflict")
        self.assertEqual(Counter(t["code"] for t in out["memory"]["items"])["T1"], 5)

    def test_two_consecutive_hand_misreads_2160752_style_stays_paused(self):
        """Counterexample (2160752): hand edge tile T7 misread as T1 on 2 consecutive frames causing T1=5 MUST stay paused."""
        review = OccupancyReview()
        pack_t1 = _pack(1, 2, ["T1", "T1", "T1"], [10, 11, 12], 40)
        public_t1 = [
            _item(10, "T1", "meld", 2, 175, pack=1),
            _item(11, "T1", "meld", 2, 175, pack=1),
            _item(12, "T1", "meld", 2, 175, pack=1),
            _item(20, "T1", "river", 3, 170),
        ]
        # 14-tile hand where edge tile id=88 (really T7) is misread as T1 on f176 and f177 -> T1=5
        hand_f176 = _hand_items(
            [
                "W1",
                "W2",
                "W3",
                "W5",
                "W6",
                "W7",
                "B2",
                "B3",
                "B4",
                "B8",
                "B8",
                "T3",
                "T4",
            ],
            70,
            176,
        ) + [_item(88, "T1", "hand", 0, 176)]
        hand_f177 = _hand_items(
            [
                "W1",
                "W2",
                "W3",
                "W5",
                "W6",
                "W7",
                "B2",
                "B3",
                "B4",
                "B8",
                "B8",
                "T3",
                "T4",
            ],
            70,
            177,
        ) + [_item(88, "T1", "hand", 0, 177)]
        out1 = review.step(
            _row(
                176,
                public_t1 + hand_f176,
                packs=[pack_t1],
                tiles=[
                    _tile(88, "T1", "hand", 0, cx=800, cy=480),
                    _tile(20, "T1", "river", 3),
                ],
            )
        )
        out2 = review.step(
            _row(
                177,
                public_t1 + hand_f177,
                packs=[pack_t1],
                tiles=[
                    _tile(88, "T1", "hand", 0, cx=800, cy=480),
                    _tile(20, "T1", "river", 3),
                ],
            )
        )
        for out in (out1, out2):
            self.assertTrue(out["memory"]["conflict"])
            self.assertEqual(out["memory"]["turn"]["state"], "conflict")
            self.assertEqual(
                Counter(t["code"] for t in out["memory"]["items"])["T1"], 5
            )
            # Legal 4th T1 in seat 3 river MUST remain untouched
            self.assertTrue(
                any(
                    t["id"] == 20 and t["zone"] == "river"
                    for t in out["memory"]["items"]
                )
            )

    def test_partial_current_hand_may_not_be_promoted_after_correction(self):
        review = OccupancyReview()
        hand = _hand_items(
            [
                "W1",
                "W2",
                "W3",
                "W4",
                "W5",
                "W6",
                "W7",
                "W8",
                "W9",
                "T1",
                "T2",
                "T3",
                "T4",
                "T5",
            ],
            100,
            15,
        )
        row = _row(15, hand)
        row["memory"]["turn"] = {"state": "conflict"}
        hand[0] = dict(hand[0], frame=14, ms=2800)
        decision = review._recompute_turn(row, row["memory"], hand, hand, False)
        self.assertEqual(decision["state"], "stale")

    def test_two_distinct_same_face_pickups_must_not_be_merged(self):
        review = OccupancyReview()
        review.seat_calls[0] = [
            {
                "kind": "river_to_meld",
                "id": track,
                "code": "W3",
                "source": seat,
                "seat": 0,
                "ms": 1500,
                "frame": 7,
                "pack": None,
            }
            for track, seat in [(110, 2), (120, 1)]
        ]
        pack = _pack(3, 0, ["W3"] * 3, [17, 18, 19], 10)
        row = _row(10, [], packs=[pack])
        self.assertIsNone(review._resolve_own_pack_source(row, pack, row["memory"]))

    def test_renumbered_river_to_meld_before_pack_confirmed(self):
        """When external tile is renumbered between river_to_meld and pack_confirmed, stale hand residue still resolves cleanly."""
        review = OccupancyReview()
        stale_hand = _hand_items(
            [
                "B4",
                "B4",
                "W1",
                "W2",
                "W3",
                "W5",
                "W6",
                "W7",
                "T2",
                "T3",
                "T4",
                "T8",
                "T9",
            ],
            10,
            80,
        )
        review.step(
            _row(
                90,
                stale_hand,
                updates=[
                    {
                        "kind": "river_to_meld",
                        "id": 300,
                        "code": "B4",
                        "source": 2,
                        "seat": 0,
                        "frame": 90,
                        "origin_frame": 88,
                        "ms": 18000.0,
                    }
                ],
            )
        )
        # All 3 meld tracks get fresh IDs [401, 402, 403] (300 renumbered) when pack 1 confirms
        meld_items = [_item(i, "B4", "meld", 0, 92, pack=1) for i in (401, 402, 403)]
        pack1 = _pack(1, 0, ["B4", "B4", "B4"], [401, 402, 403], 92)
        out = review.step(
            _row(
                92,
                meld_items + stale_hand,
                packs=[pack1],
                updates=[
                    {
                        "kind": "pack_confirmed",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["B4", "B4", "B4"],
                        "ids": [401, 402, 403],
                        "first_frame": 91,
                        "frame": 92,
                        "ms": 18400.0,
                        "previous": [],
                    }
                ],
            )
        )
        self.assertFalse(out["memory"]["conflict"])
        self.assertEqual(
            len([t for t in out["memory"]["items"] if t["zone"] == "hand"]), 11
        )
        self.assertEqual(Counter(t["code"] for t in out["memory"]["items"])["B4"], 3)

    def test_added_kong_stale_hand_and_legal_fourth_in_hand_protection(self):
        """Legal 4th copy in hand (no upgrade) is protected; after pack_upgraded + fourth_checked, 1 stale copy is withdrawn once."""
        review = OccupancyReview()
        pack1 = _pack(1, 0, ["W9", "W9", "W9"], [644, 650, 652], 100)
        meld3 = [
            _item(644, "W9", "meld", 0, 120, pack=1),
            _item(650, "W9", "meld", 0, 120, pack=1),
            _item(652, "W9", "meld", 0, 120, pack=1),
        ]
        hand_with_4th = [_item(500, "W9", "hand", 0, 120)] + _hand_items(
            ["W1", "W2", "W3", "B2", "B3", "B4", "T5", "T6", "T7", "T8"], 501, 120
        )

        # f120: legal 4th W9 in hand (count=4) -> completely untouched
        out_legal = review.step(
            _row(
                120,
                meld3 + hand_with_4th,
                packs=[pack1],
                tiles=[_tile(500, "W9", "hand", 0, cx=700, cy=480)],
                turn={"state": "ready", "frame": 120, "ms": 24000.0},
            )
        )
        self.assertFalse(out_legal["memory"]["conflict"])
        self.assertEqual(
            Counter(t["code"] for t in out_legal["memory"]["items"])["W9"], 4
        )
        self.assertEqual(out_legal["memory"]["turn"]["state"], "ready")

        # f121: renumbered 660 transfers hand->meld and upgrades pack 1 to kong, while stale 500 remains in hand -> count=5
        pack1_kong = _pack(
            1, 0, ["W9", "W9", "W9", "W9"], [644, 650, 652, 660], 121, kind="kong"
        )
        meld4 = [_item(i, "W9", "meld", 0, 121, pack=1) for i in (644, 650, 652, 660)]
        out_kong = review.step(
            _row(
                121,
                meld4 + hand_with_4th,
                packs=[pack1_kong],
                changes=[
                    {
                        "kind": "transfer",
                        "id": 660,
                        "previous": "hand",
                        "zone": "meld",
                        "seat": 0,
                        "code": "W9",
                        "t_ms": 24200.0,
                    }
                ],
                updates=[
                    {
                        "kind": "fourth_checked",
                        "pack": 1,
                        "frame": 121,
                        "ms": 24200.0,
                        "observation": _item(660, "W9", "meld", 0, 121),
                    },
                    {
                        "kind": "pack_upgraded",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["W9", "W9", "W9", "W9"],
                        "ids": [644, 650, 652, 660],
                        "first_frame": 120,
                        "frame": 121,
                        "ms": 24200.0,
                        "previous": ["W9", "W9", "W9"],
                    },
                ],
                tiles=[_tile(660, "W9", "meld", 0)],
            )
        )
        self.assertFalse(out_kong["memory"]["conflict"])
        self.assertEqual(
            Counter(t["code"] for t in out_kong["memory"]["items"])["W9"], 4
        )
        self.assertEqual(
            len([t for t in out_kong["memory"]["items"] if t["zone"] == "hand"]), 10
        )

    def test_own_pung_preserves_legal_fourth_copy_visible_in_hand(self):
        """If seat 0 held 3 W2s and punged W2, only 2 unseen stale copies leave; the visible 4th copy stays in hand."""
        review = OccupancyReview()
        # 3 W2s in pre-call hand: ids 10, 11 (contributed), 12 (stays visible in hand!)
        stale_hand = _hand_items(
            [
                "W2",
                "W2",
                "W2",
                "W4",
                "W5",
                "W7",
                "W8",
                "T2",
                "T2",
                "T3",
                "T8",
                "T9",
                "T9",
            ],
            10,
            100,
        )
        review.step(
            _row(
                110,
                [_item(310, "W2", "river", 2, 110)] + stale_hand,
                changes=[
                    {
                        "kind": "discard",
                        "id": 310,
                        "seat": 2,
                        "code": "W2",
                        "t_ms": 22000.0,
                        "reported_ms": 22000.0,
                    }
                ],
            )
        )
        review.step(
            _row(
                111,
                [_item(310, "W2", "river", 2, 110)] + stale_hand,
                changes=[
                    {
                        "kind": "transfer",
                        "id": 310,
                        "previous": "river",
                        "zone": "meld",
                        "seat": 0,
                        "code": "W2",
                        "t_ms": 22200.0,
                    }
                ],
            )
        )
        meld_items = [_item(i, "W2", "meld", 0, 112, pack=1) for i in (310, 321, 326)]
        pack1 = _pack(1, 0, ["W2", "W2", "W2"], [310, 321, 326], 112)
        out = review.step(
            _row(
                112,
                meld_items + stale_hand,
                packs=[pack1],
                updates=[
                    {
                        "kind": "pack_confirmed",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["W2", "W2", "W2"],
                        "ids": [310, 321, 326],
                        "first_frame": 111,
                        "frame": 112,
                        "ms": 22400.0,
                        "previous": [],
                    }
                ],
                tiles=[_tile(12, "W2", "hand", 0, cx=500, cy=480)],
            )
        )
        self.assertFalse(out["memory"]["conflict"])
        hand_w2 = [
            t
            for t in out["memory"]["items"]
            if t["zone"] == "hand" and t["code"] == "W2"
        ]
        self.assertEqual([t["id"] for t in hand_w2], [12])
        self.assertEqual(Counter(t["code"] for t in out["memory"]["items"])["W2"], 4)

    def test_duplicate_frame_and_segment_reset_isolation(self):
        """Duplicate frames reuse reviewed memory without double action; reset/segment change/time gap clear prior state."""
        review = OccupancyReview()
        stale_hand = _hand_items(
            [
                "W2",
                "W2",
                "W4",
                "W5",
                "W5",
                "W7",
                "W8",
                "T2",
                "T2",
                "T3",
                "T8",
                "T9",
                "T9",
            ],
            10,
            100,
        )
        review.step(
            _row(
                110,
                [_item(310, "W2", "river", 2, 110)] + stale_hand,
                changes=[
                    {
                        "kind": "discard",
                        "id": 310,
                        "seat": 2,
                        "code": "W2",
                        "t_ms": 22000.0,
                        "reported_ms": 22000.0,
                    }
                ],
            )
        )
        review.step(
            _row(
                111,
                [_item(310, "W2", "river", 2, 110)] + stale_hand,
                changes=[
                    {
                        "kind": "transfer",
                        "id": 310,
                        "previous": "river",
                        "zone": "meld",
                        "seat": 0,
                        "code": "W2",
                        "t_ms": 22200.0,
                    }
                ],
            )
        )
        meld_items = [_item(i, "W2", "meld", 0, 112, pack=1) for i in (310, 321, 326)]
        pack1 = _pack(1, 0, ["W2", "W2", "W2"], [310, 321, 326], 112)
        out1 = review.step(
            _row(
                112,
                meld_items + stale_hand,
                packs=[pack1],
                updates=[
                    {
                        "kind": "pack_confirmed",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["W2", "W2", "W2"],
                        "ids": [310, 321, 326],
                        "first_frame": 111,
                        "frame": 112,
                        "ms": 22400.0,
                        "previous": [],
                    }
                ],
            )
        )
        self.assertFalse(out1["memory"]["conflict"])

        # Duplicate frame should reuse reviewed memory with updates=[] and never subtract again
        out_dup = review.step(
            _row(
                113,
                meld_items + stale_hand,
                t_ms=22600.0,
                duplicate=True,
                packs=[pack1],
            )
        )
        self.assertFalse(out_dup["memory"]["conflict"])
        self.assertEqual(out_dup["memory"]["updates"], [])
        self.assertEqual(
            len([t for t in out_dup["memory"]["items"] if t["zone"] == "hand"]), 11
        )

        # Segment change MUST wipe prior discard/transfer evidence, so an unproven pack in segment 1 stays paused!
        out_seg = review.step(
            _row(
                114,
                meld_items + stale_hand,
                t_ms=22800.0,
                segment=1,
                packs=[pack1],
                updates=[
                    {
                        "kind": "pack_confirmed",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["W2", "W2", "W2"],
                        "ids": [310, 321, 326],
                        "first_frame": 113,
                        "frame": 114,
                        "ms": 22800.0,
                        "previous": [],
                    }
                ],
            )
        )
        self.assertTrue(out_seg["memory"]["conflict"])
        self.assertEqual(
            len([t for t in out_seg["memory"]["items"] if t["zone"] == "hand"]), 13
        )

        # Time gap > 700ms MUST also reset state
        review.step(
            _row(
                115,
                [_item(410, "B3", "river", 2, 115)],
                t_ms=23000.0,
                segment=1,
                changes=[
                    {
                        "kind": "discard",
                        "id": 410,
                        "seat": 2,
                        "code": "B3",
                        "t_ms": 23000.0,
                        "reported_ms": 23000.0,
                    }
                ],
            )
        )
        review.step(
            _row(
                116,
                [_item(410, "B3", "river", 2, 115)],
                t_ms=23200.0,
                segment=1,
                changes=[
                    {
                        "kind": "transfer",
                        "id": 410,
                        "previous": "river",
                        "zone": "meld",
                        "seat": 0,
                        "code": "B3",
                        "t_ms": 23200.0,
                    }
                ],
            )
        )
        b3_hand = _hand_items(
            [
                "B3",
                "B3",
                "W4",
                "W5",
                "W5",
                "W7",
                "W8",
                "T2",
                "T2",
                "T3",
                "T8",
                "T9",
                "T9",
            ],
            700,
            100,
        )
        b3_meld = (
            [
                _item(i, "B3", "meld", 0, 120, t_ms=25000.0, pack=1)
                for i in (410, 720, 721)
            ]
            if False
            else [
                _item(i, "B3", "meld", 0, 120, ms=25000.0, pack=1)
                for i in (410, 720, 721)
            ]
        )
        out_gap = review.step(
            _row(
                120,
                b3_meld + b3_hand,
                t_ms=25000.0,  # 1800ms gap > 700ms -> resets segment state!
                segment=1,
                packs=[_pack(1, 0, ["B3", "B3", "B3"], [410, 720, 721], 120)],
                updates=[
                    {
                        "kind": "pack_confirmed",
                        "pack": 1,
                        "seat": 0,
                        "codes": ["B3", "B3", "B3"],
                        "ids": [410, 720, 721],
                        "first_frame": 119,
                        "frame": 120,
                        "ms": 25000.0,
                        "previous": [],
                    }
                ],
            )
        )
        self.assertTrue(out_gap["memory"]["conflict"])

    def test_ambiguous_river_over_occupancy_never_deletes_oldest(self):
        """Five copies across confirmed pack and two rivers with no causal flaw MUST remain conflict and keep earliest record."""
        review = OccupancyReview()
        pack1 = _pack(1, 1, ["B5", "B5", "B5"], [1, 2, 3], 40)
        items = [
            _item(1, "B5", "meld", 1, 50, pack=1),
            _item(2, "B5", "meld", 1, 50, pack=1),
            _item(3, "B5", "meld", 1, 50, pack=1),
            _item(10, "B5", "river", 2, 10),
            _item(20, "B5", "river", 3, 50),
        ]
        out = review.step(_row(50, items, packs=[pack1]))
        self.assertTrue(out["memory"]["conflict"])
        self.assertEqual(out["memory"]["turn"]["state"], "conflict")
        self.assertEqual(len(out["memory"]["items"]), 5)
        self.assertTrue(any(t["id"] == 10 for t in out["memory"]["items"]))

    def test_dev_games_conflict_resolution_protection_and_prefix_consistency(self):
        """Verify 3030432, 2920315, 3060131 resolve all 156 conflicts, preserve legal 4th rivers, release natively, and satisfy prefix consistency."""
        sources = _dev_sources()
        if not sources or not all(p.is_file() for p in sources.values()):
            self.skipTest("需要本机的 V19 封存观测")
        self.assertEqual(len(sources), 16)

        for game, expected_orig_cf, protect_river in (
            ("2920315", 10, None),
            ("3030432", 142, (543, "W5", 3)),
            ("3060131", 4, (217, "B9", 3)),
        ):
            path = sources[game]
            with gzip.open(path, "rt") as f:
                rows = [json.loads(line) for line in f]
            review = OccupancyReview()
            orig_cf = 0
            after_cf = 0
            outputs = []
            for row in rows:
                orig_cf += int(row["memory"]["conflict"])
                out = review.step(row)
                outputs.append(out)
                mem = out["memory"]
                items = mem["items"]
                # Strict causal & uniqueness invariants
                self.assertEqual(len({t["id"] for t in items}), len(items))
                self.assertTrue(
                    all(
                        t["frame"] <= row["frame"] and t["ms"] <= row["t_ms"]
                        for t in items
                    )
                )
                counts = Counter(t["code"] for t in items)
                self.assertEqual(mem["conflict"], any(n > 4 for n in counts.values()))
                after_cf += int(mem["conflict"])
                if protect_river is not None:
                    rid, rcode, rseat = protect_river
                    if any(
                        t["id"] == rid
                        and t["zone"] == "river"
                        and t["seat"] == rseat
                        and t["code"] == rcode
                        for t in row["memory"]["items"]
                    ):
                        self.assertTrue(
                            any(
                                t["id"] == rid
                                and t["zone"] == "river"
                                and t["seat"] == rseat
                                and t["code"] == rcode
                                for t in items
                            ),
                            f"{game} f{row['frame']}: protected river tile {protect_river} was lost",
                        )
            self.assertEqual(orig_cf, expected_orig_cf)
            self.assertEqual(after_cf, 0)

            # Prefix consistency check at key frames
            for cut in (len(rows) // 2, len(rows) - 1):
                pref = OccupancyReview()
                last_out = None
                for row in rows[: cut + 1]:
                    last_out = pref.step(row)
                self.assertEqual(last_out, outputs[cut])

        # Verify 3030432 f522 restores fresh ready while preserving seat-3 W4 unconfirmed meld
        with gzip.open(sources["3030432"], "rt") as f:
            rows_303 = [json.loads(line) for line in f]
        rev = OccupancyReview()
        outs = [rev.step(r) for r in rows_303]
        self.assertEqual(
            outs[522]["memory"]["turn"],
            {"state": "ready", "frame": 522, "ms": rows_303[522]["t_ms"]},
        )
        self.assertTrue(
            any(
                t["zone"] == "meld" and t["seat"] == 3 and t["code"] == "W4"
                for t in outs[522]["memory"]["items"]
            )
        )
        # Native release checks
        self.assertTrue(outs[293]["occupancyReview"]["released"])
        self.assertTrue(outs[581]["occupancyReview"]["released"])
        self.assertTrue(outs[597]["occupancyReview"]["released"])

        # Verify 3060131 releases cleanly at f406 and matches native f408..f409
        with gzip.open(sources["3060131"], "rt") as f:
            rows_306 = [json.loads(line) for line in f]
        rev = OccupancyReview()
        outs_306 = [rev.step(r) for r in rows_306]
        self.assertTrue(outs_306[406]["occupancyReview"]["released"])
        self.assertEqual(outs_306[409]["memory"], rows_306[409]["memory"])

    def test_dev_clean_games_memory_completely_unchanged(self):
        """All 13 conflict-free dev games must have identical memory output on every single frame."""
        sources = _dev_sources()
        if not sources or not all(p.is_file() for p in sources.values()):
            self.skipTest("需要本机的 V19 封存观测")
        self.assertEqual(len(sources), 16)
        for seed, path in sources.items():
            if seed in ("2920315", "3030432", "3060131"):
                continue
            review = OccupancyReview()
            with gzip.open(path, "rt") as f:
                for line in f:
                    row = json.loads(line)
                    out = review.step(row)
                    self.assertEqual(
                        out["memory"],
                        row["memory"],
                        f"unexpected change in {path.name} f{row['frame']}",
                    )


if __name__ == "__main__":
    unittest.main()

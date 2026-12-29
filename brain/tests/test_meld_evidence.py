"""Positive and negative unit tests for causal cross-frame meld evidence."""

import copy
import gzip
import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TILES_DIR = ROOT / "brain" / "vision" / "tiles"
if str(TILES_DIR) not in sys.path:
    sys.path.insert(0, str(TILES_DIR))

from meld_evidence import MeldEvidence  # noqa: E402

ANCHOR_COORDS = [
    (1, 0, "W1", 320.0, 380.0),
    (2, 0, "W2", 520.0, 390.0),
    (3, 1, "B1", 680.0, 260.0),
    (4, 2, "T1", 490.0, 170.0),
    (5, 3, "T2", 260.0, 240.0),
]


def rect_quad(cx, cy, w=20.0, h=28.0):
    hw, hh = w * 0.5, h * 0.5
    return [
        [round(cx - hw, 2), round(cy - hh, 2)],
        [round(cx + hw, 2), round(cy - hh, 2)],
        [round(cx + hw, 2), round(cy + hh, 2)],
        [round(cx - hw, 2), round(cy + hh, 2)],
    ]


def make_tile(
    tid,
    zone,
    seat,
    code,
    cx,
    cy,
    *,
    w=20.0,
    h=28.0,
    state="clear",
    confidence=0.98,
    zone_score=0.98,
    seat_score=0.99,
    surface="face",
    border=False,
    inferred_link=False,
    old_id=None,
    distant_read=False,
    multi_frame=False,
    consistent_reads=None,
    event_uncertain=False,
    region_conflict=False,
    seat_pending=None,
):
    tile = {
        "id": tid,
        "zone": zone,
        "seat": seat,
        "code": code,
        "surface": surface,
        "state": state,
        "confidence": confidence if code is not None else 0.0,
        "score": 0.95,
        "zone_score": zone_score,
        "seat_score": seat_score,
        "quad": rect_quad(cx, cy, w=w, h=h),
        "border": border,
        "inferred_link": inferred_link,
        "seen": 3,
        "status": "matched",
    }
    if old_id is not None:
        tile["old_id"] = old_id
    if distant_read:
        tile["distant_read"] = True
    if multi_frame:
        tile["multi_frame"] = True
    if consistent_reads is not None:
        tile["consistent_reads"] = consistent_reads
    if event_uncertain:
        tile["event_uncertain"] = True
    if region_conflict:
        tile["region_conflict"] = True
    if seat_pending is not None:
        tile["seat_pending"] = seat_pending
    return tile


def make_anchors(dx=0.0, dy=0.0, scale=1.0, anchor_spec=ANCHOR_COORDS):
    tiles = []
    items = []
    for tid, seat, code, x, y in anchor_spec:
        tx = x * scale + dx
        ty = y * scale + dy
        tiles.append(
            make_tile(
                tid,
                "river",
                seat,
                code,
                tx,
                ty,
                w=22.0 * scale,
                h=30.0 * scale,
            )
        )
        items.append(
            {
                "id": tid,
                "code": code,
                "zone": "river",
                "seat": seat,
                "ms": 0.0,
                "frame": 0,
            }
        )
    return tiles, items


def make_row(
    frame,
    t_ms,
    tiles,
    *,
    segment=1,
    reset=False,
    duplicate=False,
    changes=None,
    packs=None,
    items=None,
    updates=None,
    extra=None,
):
    mem_items = list(items) if items is not None else []
    counts = Counter(it["code"] for it in mem_items)
    row = {
        "frame": frame,
        "t_ms": float(t_ms),
        "segment": segment,
        "reset": reset,
        "size": [1024, 576],
        "tiles": tiles,
        "groups": [],
        "changes": list(changes or []),
        "reviews": [],
        "overlap_suppressed": 0,
        "memory": {
            "items": mem_items,
            "packs": list(packs or []),
            "updates": list(updates or []),
            "stale": sum(it["ms"] < t_ms for it in mem_items),
            "pending": 0,
            "conflict": any(v > 4 for v in counts.values()),
            "completeness": "unknown",
            "hand_pending": False,
            "turn": {"state": "observing"},
        },
    }
    if duplicate:
        row["duplicate"] = True
    if extra:
        row.update(extra)
    return row


def assert_row_invariants(testcase, raw_before, raw_after, out):
    testcase.assertEqual(raw_before, raw_after, "Input row must not be mutated")
    for k in raw_before:
        testcase.assertIn(k, out, f"Missing original key {k}")
    mem = out["memory"]
    raw_mem = raw_before["memory"]
    # Hand and river items must remain untouched.
    raw_hr = [it for it in raw_mem["items"] if it["zone"] in ("hand", "river")]
    out_hr = [it for it in mem["items"] if it["zone"] in ("hand", "river")]
    testcase.assertEqual(raw_hr, out_hr, "Hand and river items must never be modified")
    # Unique IDs in memory.items.
    ids = [it["id"] for it in mem["items"]]
    testcase.assertEqual(
        len(ids), len(set(ids)), f"Duplicate IDs in memory.items: {ids}"
    )
    # No future timestamps.
    for it in mem["items"]:
        testcase.assertLessEqual(it["frame"], out["frame"])
        testcase.assertLessEqual(it["ms"], out["t_ms"])
    for p in mem["packs"]:
        testcase.assertLessEqual(p["first_frame"], out["frame"])
        testcase.assertLessEqual(p["frame"], out["frame"])
        testcase.assertLessEqual(p["ms"], out["t_ms"])
        testcase.assertEqual(len(p["ids"]), len(set(p["ids"])))
    for u in mem["updates"]:
        if u["kind"] == "pack_confirmed":
            testcase.assertEqual(u["frame"], out["frame"])
            testcase.assertEqual(u["ms"], out["t_ms"])
            testcase.assertLessEqual(u["first_frame"], out["frame"])
            # Matching pack and items must exist for practice.js.
            pack = next((p for p in mem["packs"] if p["pack"] == u["pack"]), None)
            testcase.assertIsNotNone(pack)
            pack_items = [it for it in mem["items"] if it.get("pack") == u["pack"]]
            testcase.assertEqual(len(pack_items), len(u["codes"]))
    # Never introduce a >4 tile count violation.
    raw_over = any(
        v > 4 for v in Counter(it["code"] for it in raw_mem["items"]).values()
    )
    out_over = any(v > 4 for v in Counter(it["code"] for it in mem["items"]).values())
    if not raw_over:
        testcase.assertFalse(out_over, f"Introduced >4 tile over-limit: {mem['items']}")


def pack_events(rows):
    out = []
    for r in rows:
        for u in r["memory"]["updates"]:
            if u["kind"] in ("pack_confirmed", "pack_upgraded", "pack_corrected"):
                out.append((r["frame"], u))
    return out


class TestMeldEvidenceUnit(unittest.TestCase):
    def _run_stream(self, rows):
        eng = MeldEvidence()
        outs = []
        for raw in rows:
            snap = copy.deepcopy(raw)
            out = eng.step(raw)
            assert_row_invariants(self, snap, raw, out)
            outs.append(out)
        return outs

    def test_input_immutability_and_field_preservation(self):
        anchors, a_items = make_anchors()
        row = make_row(
            0,
            0,
            anchors,
            items=a_items,
            extra={"custom_flag": {"nested": [1, 2, 3]}},
        )
        snap = copy.deepcopy(row)
        eng = MeldEvidence()
        out = eng.step(row)
        assert_row_invariants(self, snap, row, out)
        self.assertEqual(out["custom_flag"], {"nested": [1, 2, 3]})
        self.assertIn("meldReview", out)

    def test_strictly_causal_prefix_invariance(self):
        # Build a stream where a split pung confirms at frame 5, plus later frames.
        rows = []
        for f in range(8):
            dx = -12.0 * f
            anchors, a_items = make_anchors(dx=dx, dy=4.0 * f)
            tiles = list(anchors)
            if f in (1, 2, 3):
                tiles.append(
                    make_tile(10, "meld", 3, "W8", 220.0 + dx, 150.0 + 4.0 * f)
                )
                tiles.append(
                    make_tile(20, "meld", 3, "W8", 242.0 + dx, 150.0 + 4.0 * f)
                )
            if f in (4, 5, 6):
                tiles.append(
                    make_tile(20, "meld", 3, "W8", 242.0 + dx, 150.0 + 4.0 * f)
                )
                tiles.append(
                    make_tile(30, "meld", 3, "W8", 264.0 + dx, 150.0 + 4.0 * f)
                )
            rows.append(make_row(f, f * 200, tiles, items=a_items))

        full_out = self._run_stream(rows)
        prefix_out = self._run_stream(rows[:5])
        self.assertEqual(prefix_out, full_out[:5])
        # Confirmation must NOT happen before frame 5 (second frame of right pair).
        self.assertEqual(pack_events(full_out[:5]), [])
        events = pack_events(full_out)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], 5)
        self.assertEqual(events[0][1]["codes"], ["W8", "W8", "W8"])

    def test_positive_three_same_tiles_only_two_tracker_ids(self):
        """Three distinct spatial positions of W8 using only 2 tracker IDs {10, 20}."""
        rows = []
        for f in range(7):
            dx = -10.0 * f
            anchors, a_items = make_anchors(dx=dx, dy=0.0)
            tiles = list(anchors)
            if f in (1, 2):
                # Left (220) = id 10, Mid (242) = id 20
                tiles.append(make_tile(10, "meld", 3, "W8", 220.0 + dx, 150.0))
                tiles.append(make_tile(20, "meld", 3, "W8", 242.0 + dx, 150.0))
            elif f in (3, 4):
                # Mid (242) = id 20, Right (264) = REUSED id 10!
                tiles.append(make_tile(20, "meld", 3, "W8", 242.0 + dx, 150.0))
                tiles.append(make_tile(10, "meld", 3, "W8", 264.0 + dx, 150.0))
            rows.append(make_row(f, f * 200, tiles, items=a_items))

        outs = self._run_stream(rows)
        events = pack_events(outs)
        self.assertEqual(len(events), 1, f"Expected 1 confirmed pack, got {events}")
        frame, u = events[0]
        self.assertEqual(frame, 4)
        self.assertEqual(u["seat"], 3)
        self.assertEqual(u["codes"], ["W8", "W8", "W8"])
        self.assertEqual(len(set(u["ids"])), 3)
        # Persists on subsequent frames 5 and 6 without re-emitting pack_confirmed.
        for out in outs[5:]:
            self.assertEqual(len(out["memory"]["packs"]), 1)
            self.assertEqual(out["memory"]["packs"][0]["pack"], u["pack"])
            self.assertEqual(
                [x for x in out["memory"]["updates"] if x["kind"] == "pack_confirmed"],
                [],
            )

    def test_negative_same_entity_many_tracker_ids_never_confirms(self):
        """One or two physical tiles churning through 6 tracker IDs must NOT confirm."""
        rows = []
        for f in range(8):
            anchors, a_items = make_anchors(dx=5.0 * f, dy=0.0)
            tiles = list(anchors)
            # Only TWO physical spots (220 and 242), changing tracker IDs every frame!
            tiles.append(
                make_tile(100 + f * 2, "meld", 3, "W8", 220.0 + 5.0 * f, 150.0)
            )
            tiles.append(
                make_tile(101 + f * 2, "meld", 3, "W8", 242.0 + 5.0 * f, 150.0)
            )
            rows.append(make_row(f, f * 200, tiles, items=a_items))

        outs = self._run_stream(rows)
        self.assertEqual(pack_events(outs), [])
        self.assertTrue(any(out["meldReview"] for out in outs[2:]))

    def test_negative_two_tiles_same_side_shifted_not_three(self):
        """Two observations on the same side of pivot (not opposite sides) must NOT confirm."""
        rows = []
        for f in range(7):
            anchors, a_items = make_anchors(dx=-6.0 * f, dy=0.0)
            tiles = list(anchors)
            if f in (1, 2):
                tiles.append(make_tile(10, "meld", 2, "B5", 400.0 - 6.0 * f, 120.0))
                tiles.append(make_tile(20, "meld", 2, "B5", 422.0 - 6.0 * f, 120.0))
            elif f in (3, 4):
                # Same side (+x from 400), slightly jittered, with a new ID 30.
                tiles.append(make_tile(10, "meld", 2, "B5", 400.0 - 6.0 * f, 120.0))
                tiles.append(make_tile(30, "meld", 2, "B5", 424.0 - 6.0 * f, 120.0))
            rows.append(make_row(f, f * 200, tiles, items=a_items))

        outs = self._run_stream(rows)
        self.assertEqual(pack_events(outs), [])

    def test_negative_head_turn_reanchor_drops_old_coordinates(self):
        """After leaving the table and re-anchoring, pre-turn pair must not fuse with post-turn pair."""
        rows = []
        # Frames 0..2: original table plane, observe (Left, Mid)
        for f in range(3):
            anchors, a_items = make_anchors()
            tiles = list(anchors)
            if f in (1, 2):
                tiles.append(make_tile(10, "meld", 3, "W8", 220.0, 150.0))
                tiles.append(make_tile(20, "meld", 3, "W8", 242.0, 150.0))
            rows.append(make_row(f, f * 200, tiles, items=a_items))
        # Frame 3: camera leaves table (no planar tiles at all -> plane lost)
        rows.append(make_row(3, 600, [], items=[]))
        # Frames 4..6: segment reset / re-anchored with new anchors, observe (Mid, Right)
        new_anchors_spec = [
            (51, 0, "T4", 310.0, 400.0),
            (52, 0, "T5", 510.0, 410.0),
            (53, 1, "B7", 690.0, 270.0),
            (54, 2, "W3", 480.0, 160.0),
            (55, 3, "W6", 250.0, 250.0),
        ]
        for f in range(4, 7):
            anchors, a_items = make_anchors(anchor_spec=new_anchors_spec)
            tiles = list(anchors)
            if f in (5, 6):
                tiles.append(make_tile(20, "meld", 3, "W8", 242.0, 150.0))
                tiles.append(make_tile(30, "meld", 3, "W8", 264.0, 150.0))
            rows.append(
                make_row(f, f * 200, tiles, segment=2, reset=(f == 4), items=a_items)
            )

        outs = self._run_stream(rows)
        self.assertEqual(pack_events(outs), [])

    def test_negative_plane_reanchored_without_reset_flag(self):
        """If the plane re-anchors mid-segment (e.g., transient bootstrap replaced), old coords are discarded."""
        rows = []
        # Bootstrap with only 2 transient anchors at f=0..1 + pair (Left, Mid)
        small_anchors = [(1, 0, "W1", 320.0, 380.0), (2, 0, "W2", 520.0, 390.0)]
        for f in (0, 1):
            anchors, a_items = make_anchors(anchor_spec=small_anchors)
            tiles = list(anchors)
            tiles.append(make_tile(10, "meld", 3, "W8", 220.0, 150.0))
            tiles.append(make_tile(20, "meld", 3, "W8", 242.0, 150.0))
            rows.append(make_row(f, f * 200, tiles, items=a_items))
        # f=2..3: completely new 5 anchors (forces _TablePlaneRegisterer to reset/reanchor) + (Mid, Right)
        new_anchors = [
            (61, 0, "T4", 310.0, 400.0),
            (62, 0, "T5", 510.0, 410.0),
            (63, 1, "B7", 690.0, 270.0),
            (64, 2, "W3", 480.0, 160.0),
            (65, 3, "W6", 250.0, 250.0),
        ]
        for f in (2, 3):
            anchors, a_items = make_anchors(anchor_spec=new_anchors)
            tiles = list(anchors)
            tiles.append(make_tile(20, "meld", 3, "W8", 242.0, 150.0))
            tiles.append(make_tile(30, "meld", 3, "W8", 264.0, 150.0))
            rows.append(make_row(f, f * 200, tiles, items=a_items))

        outs = self._run_stream(rows)
        self.assertEqual(pack_events(outs), [])

    def test_duplicate_frames_do_not_inflate_evidence_or_double_confirm(self):
        """Duplicate frames cannot turn a 1-frame reading into multi-frame corroboration."""
        anchors, a_items = make_anchors()
        triple = [
            make_tile(10, "meld", 3, "B7", 220.0, 150.0),
            make_tile(11, "meld", 3, "B8", 242.0, 150.0),
            make_tile(12, "meld", 3, "B9", 264.0, 150.0),
        ]
        rows = [
            make_row(0, 0, anchors, items=a_items),
            # Only ONE real frame of the triple (f=1), followed by duplicate frames!
            make_row(1, 200, anchors + triple, items=a_items),
            make_row(2, 400, anchors + triple, duplicate=True, items=a_items),
            make_row(3, 600, anchors + triple, duplicate=True, items=a_items),
        ]
        outs = self._run_stream(rows)
        self.assertEqual(pack_events(outs), [])

    def test_negative_third_tile_unread_never_fabricated(self):
        """Three aligned positions where middle tile is always unread must stay in meldReview."""
        rows = []
        for f in range(6):
            anchors, a_items = make_anchors()
            tiles = list(anchors) + [
                make_tile(10, "meld", 3, "W9", 220.0, 150.0),
                make_tile(11, "meld", 3, None, 242.0, 150.0, state="uncertain"),
                make_tile(12, "meld", 3, "W9", 264.0, 150.0),
            ]
            rows.append(make_row(f, f * 200, tiles, items=a_items))
        outs = self._run_stream(rows)
        self.assertEqual(pack_events(outs), [])
        reviews = [rev for out in outs for rev in out["meldReview"]]
        self.assertTrue(any(r["seat"] == 3 for r in reviews))

    def test_negative_third_tile_disputed_contrary_face(self):
        """Three aligned positions where middle tile reads clearly as W5 must not confirm W4 pung."""
        rows = []
        for f in range(6):
            anchors, a_items = make_anchors()
            tiles = list(anchors) + [
                make_tile(10, "meld", 3, "W4", 220.0, 150.0),
                make_tile(11, "meld", 3, "W5", 242.0, 150.0, confidence=0.99),
                make_tile(12, "meld", 3, "W4", 264.0, 150.0),
            ]
            rows.append(make_row(f, f * 200, tiles, items=a_items))
        outs = self._run_stream(rows)
        self.assertEqual(pack_events(outs), [])
        reviews = [rev for out in outs for rev in out["meldReview"]]
        self.assertTrue(
            any(r["seat"] == 3 and r["kind"] == "face_dispute" for r in reviews)
        )

    def test_negative_fourth_tile_adjacent_and_post_meld_kong(self):
        """Existing pung + adjacent 4th tile must NOT emit a second pung; native kong upgrade passes cleanly."""
        rows = []
        pung_pack = {
            "pack": 1,
            "seat": 1,
            "kind": "pung",
            "codes": ["T8", "T8", "T8"],
            "ids": [10, 11, 12],
            "first_frame": 0,
            "frame": 0,
            "ms": 0.0,
            "disputed": False,
        }
        pung_items = [
            {
                "id": 10,
                "code": "T8",
                "zone": "meld",
                "seat": 1,
                "ms": 0.0,
                "frame": 0,
                "pack": 1,
            },
            {
                "id": 11,
                "code": "T8",
                "zone": "meld",
                "seat": 1,
                "ms": 0.0,
                "frame": 0,
                "pack": 1,
            },
            {
                "id": 12,
                "code": "T8",
                "zone": "meld",
                "seat": 1,
                "ms": 0.0,
                "frame": 0,
                "pack": 1,
            },
        ]
        for f in range(6):
            anchors, a_items = make_anchors()
            tiles = list(anchors) + [
                make_tile(10 if f < 2 else 110, "meld", 1, "T8", 680.0, 160.0),
                make_tile(11 if f < 2 else 111, "meld", 1, "T8", 702.0, 160.0),
                make_tile(12 if f < 2 else 112, "meld", 1, "T8", 724.0, 160.0),
            ]
            if f >= 2:
                # 4th T8 added adjacent to the existing pung (even with ID churn!)
                tiles.append(make_tile(113, "meld", 1, "T8", 746.0, 160.0))
            packs = [copy.deepcopy(pung_pack)]
            items = list(a_items) + copy.deepcopy(pung_items)
            updates = []
            if f == 5:
                # Native upgrades pack 1 to kong
                packs[0]["kind"] = "kong"
                packs[0]["codes"] = ["T8", "T8", "T8", "T8"]
                packs[0]["ids"] = [110, 111, 112, 113]
                packs[0]["frame"] = 5
                packs[0]["ms"] = 1000.0
                items = list(a_items) + [
                    {
                        "id": i,
                        "code": "T8",
                        "zone": "meld",
                        "seat": 1,
                        "ms": 1000.0,
                        "frame": 5,
                        "pack": 1,
                    }
                    for i in (110, 111, 112, 113)
                ]
                updates.append(
                    {
                        "pack": 1,
                        "seat": 1,
                        "kind": "pack_upgraded",
                        "codes": ["T8", "T8", "T8", "T8"],
                        "ids": [110, 111, 112, 113],
                        "first_frame": 4,
                        "frame": 5,
                        "ms": 1000.0,
                        "previous": ["T8", "T8", "T8"],
                    }
                )
            rows.append(
                make_row(f, f * 200, tiles, packs=packs, items=items, updates=updates)
            )

        outs = self._run_stream(rows)
        # Must NOT emit any spurious pack_confirmed; only native pack_upgraded at f=5!
        confirmed = [e for e in pack_events(outs) if e[1]["kind"] == "pack_confirmed"]
        upgraded = [e for e in pack_events(outs) if e[1]["kind"] == "pack_upgraded"]
        self.assertEqual(confirmed, [])
        self.assertEqual(len(upgraded), 1)
        self.assertEqual(upgraded[0][0], 5)
        # Frames 2..4 should flag fourth_tile in meldReview.
        self.assertTrue(
            any(
                r["kind"] == "fourth_tile" and r["seat"] == 1
                for out in outs[2:5]
                for r in out["meldReview"]
            )
        )

    def test_positive_late_native_dedup_and_kong_upgrade_remapping(self):
        """Synthetic pack confirmed early -> retained -> late native pack_confirmed deduped -> later kong upgrade remapped."""
        rows = []
        for f in range(9):
            anchors, a_items = make_anchors()
            tiles = list(anchors)
            if f in (1, 2):
                tiles.append(make_tile(10, "meld", 3, "W8", 220.0, 150.0))
                tiles.append(make_tile(20, "meld", 3, "W8", 242.0, 150.0))
            elif f in (3, 4):
                tiles.append(make_tile(20, "meld", 3, "W8", 242.0, 150.0))
                tiles.append(make_tile(30, "meld", 3, "W8", 264.0, 150.0))
            elif f >= 5:
                tiles.append(make_tile(10, "meld", 3, "W8", 220.0, 150.0))
                tiles.append(make_tile(20, "meld", 3, "W8", 242.0, 150.0))
                tiles.append(make_tile(30, "meld", 3, "W8", 264.0, 150.0))
            if f >= 7:
                tiles.append(make_tile(40, "meld", 3, "W8", 286.0, 150.0))

            packs = []
            items = list(a_items)
            updates = []
            if f == 5:
                # Native still hasn't confirmed yet, only ungrouped meld items with churned ID 99
                items.append(
                    {
                        "id": 99,
                        "code": "W8",
                        "zone": "meld",
                        "seat": 3,
                        "ms": 1000.0,
                        "frame": 5,
                    }
                )
            elif f == 6:
                # Native catches up late as pack=1!
                packs.append(
                    {
                        "pack": 1,
                        "seat": 3,
                        "kind": "pung",
                        "codes": ["W8", "W8", "W8"],
                        "ids": [10, 20, 30],
                        "first_frame": 5,
                        "frame": 6,
                        "ms": 1200.0,
                        "disputed": False,
                    }
                )
                items.extend(
                    {
                        "id": i,
                        "code": "W8",
                        "zone": "meld",
                        "seat": 3,
                        "ms": 1200.0,
                        "frame": 6,
                        "pack": 1,
                    }
                    for i in (10, 20, 30)
                )
                updates.append(
                    {
                        "pack": 1,
                        "seat": 3,
                        "kind": "pack_confirmed",
                        "codes": ["W8", "W8", "W8"],
                        "ids": [10, 20, 30],
                        "first_frame": 5,
                        "frame": 6,
                        "ms": 1200.0,
                        "previous": [],
                    }
                )
            elif f == 7:
                packs.append(
                    {
                        "pack": 1,
                        "seat": 3,
                        "kind": "pung",
                        "codes": ["W8", "W8", "W8"],
                        "ids": [10, 20, 30],
                        "first_frame": 5,
                        "frame": 7,
                        "ms": 1400.0,
                        "disputed": False,
                    }
                )
                items.extend(
                    {
                        "id": i,
                        "code": "W8",
                        "zone": "meld",
                        "seat": 3,
                        "ms": 1400.0,
                        "frame": 7,
                        "pack": 1,
                    }
                    for i in (10, 20, 30)
                )
            elif f == 8:
                # Native upgrades native pack=1 to kong!
                packs.append(
                    {
                        "pack": 1,
                        "seat": 3,
                        "kind": "kong",
                        "codes": ["W8", "W8", "W8", "W8"],
                        "ids": [10, 20, 30, 40],
                        "first_frame": 5,
                        "frame": 8,
                        "ms": 1600.0,
                        "disputed": False,
                    }
                )
                items.extend(
                    {
                        "id": i,
                        "code": "W8",
                        "zone": "meld",
                        "seat": 3,
                        "ms": 1600.0,
                        "frame": 8,
                        "pack": 1,
                    }
                    for i in (10, 20, 30, 40)
                )
                updates.append(
                    {
                        "pack": 1,
                        "seat": 3,
                        "kind": "pack_upgraded",
                        "codes": ["W8", "W8", "W8", "W8"],
                        "ids": [10, 20, 30, 40],
                        "first_frame": 5,
                        "frame": 8,
                        "ms": 1600.0,
                        "previous": ["W8", "W8", "W8"],
                    }
                )
            rows.append(
                make_row(f, f * 200, tiles, packs=packs, items=items, updates=updates)
            )

        outs = self._run_stream(rows)
        ev = pack_events(outs)
        self.assertEqual(
            len(ev),
            2,
            f"Expected [early pack_confirmed, remapped pack_upgraded], got {ev}",
        )
        self.assertEqual(ev[0][0], 4)
        self.assertEqual(ev[0][1]["kind"], "pack_confirmed")
        canonical_pack = ev[0][1]["pack"]
        # Frame 5: ungrouped W8 (id=99) suppressed so total W8 count stays 3 (not 4!)
        w8_f5 = [it for it in outs[5]["memory"]["items"] if it["code"] == "W8"]
        self.assertEqual(len(w8_f5), 3)
        # Frame 6: native late pack_confirmed was suppressed, canonical pack retained once
        self.assertEqual(len(outs[6]["memory"]["packs"]), 1)
        self.assertEqual(outs[6]["memory"]["packs"][0]["pack"], canonical_pack)
        # Frame 8: native pack_upgraded remapped to canonical_pack!
        self.assertEqual(ev[1][0], 8)
        self.assertEqual(ev[1][1]["kind"], "pack_upgraded")
        self.assertEqual(ev[1][1]["pack"], canonical_pack)
        self.assertEqual(outs[8]["memory"]["packs"][0]["pack"], canonical_pack)
        self.assertEqual(outs[8]["memory"]["packs"][0]["kind"], "kong")

    def test_positive_single_frame_complete_triple_with_prior_reads(self):
        """Like 3020534: each tile read clearly in earlier frames, then all 3 aligned in 1 single frame."""
        rows = []
        for f in range(6):
            anchors, a_items = make_anchors()
            tiles = list(anchors)
            if f in (0, 1):
                tiles.append(make_tile(302, "meld", 3, "B7", 242.0, 150.0))
            if f in (2, 3):
                tiles.append(make_tile(279, "meld", 3, "B9", 220.0, 150.0))
                tiles.append(make_tile(301, "meld", 3, "B8", 264.0, 150.0))
            if f == 4:
                # Single frame with all 3 aligned and clear!
                tiles.append(make_tile(279, "meld", 3, "B9", 220.0, 150.0))
                tiles.append(make_tile(302, "meld", 3, "B7", 242.0, 150.0))
                tiles.append(make_tile(301, "meld", 3, "B8", 264.0, 150.0))
            rows.append(make_row(f, f * 200, tiles, items=a_items))

        # Three adjacent ranks can also be two edges of separate sets.
        # Without the observed transfer nothing is eligible for promotion.
        self.assertEqual(pack_events(self._run_stream(rows)), [])
        rows[2]["memory"]["updates"].append(
            dict(
                kind="river_to_meld",
                id=301,
                code="B8",
                source=2,
                seat=3,
                frame=2,
                ms=400,
            )
        )
        outs = self._run_stream(rows)
        ev = pack_events(outs)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0][0], 4)
        self.assertEqual(ev[0][1]["codes"], ["B7", "B8", "B9"])

    def test_negative_over_limit_four_copies_blocks_confirmation(self):
        """If 2 copies of W8 already exist in river/hand, adding a 3-tile W8 pung must be blocked."""
        rows = []
        for f in range(6):
            anchors, a_items = make_anchors()
            extra_items = [
                {
                    "id": 901,
                    "code": "W8",
                    "zone": "river",
                    "seat": 2,
                    "ms": 0.0,
                    "frame": 0,
                },
                {
                    "id": 902,
                    "code": "W8",
                    "zone": "hand",
                    "seat": 0,
                    "ms": 0.0,
                    "frame": 0,
                },
            ]
            tiles = list(anchors) + [
                make_tile(10, "meld", 3, "W8", 220.0, 150.0),
                make_tile(11, "meld", 3, "W8", 242.0, 150.0),
                make_tile(12, "meld", 3, "W8", 264.0, 150.0),
            ]
            rows.append(make_row(f, f * 200, tiles, items=a_items + extra_items))
        outs = self._run_stream(rows)
        self.assertEqual(pack_events(outs), [])
        self.assertTrue(
            any(
                r["kind"] == "blocked_conflict"
                for out in outs
                for r in out["meldReview"]
            )
        )

    def test_negative_faraway_third_tile_and_seat0_and_symmetry(self):
        """Faraway 3rd tile rejected; seat 0 never auto-promoted; opponent seats 1/2/3 symmetric."""
        # 1. Faraway 3rd tile
        rows = []
        for f in range(5):
            anchors, a_items = make_anchors()
            tiles = list(anchors) + [
                make_tile(10, "meld", 1, "B6", 600.0, 290.0),
                make_tile(11, "meld", 1, "B6", 622.0, 290.0),
                make_tile(12, "meld", 1, "B6", 780.0, 380.0, w=32.0, h=42.0),
            ]
            rows.append(make_row(f, f * 200, tiles, items=a_items))
        self.assertEqual(pack_events(self._run_stream(rows)), [])

        # 2. Seat 0 ignored (opponent-only promotion)
        rows0 = []
        for f in range(5):
            anchors, a_items = make_anchors()
            tiles = list(anchors) + [
                make_tile(10, "meld", 0, "W3", 220.0, 440.0),
                make_tile(11, "meld", 0, "W3", 242.0, 440.0),
                make_tile(12, "meld", 0, "W3", 264.0, 440.0),
            ]
            rows0.append(make_row(f, f * 200, tiles, items=a_items))
        self.assertEqual(pack_events(self._run_stream(rows0)), [])

        # 3. Symmetry across seats 1, 2, 3
        confirm_frames = []
        for seat in (1, 2, 3):
            srows = []
            for f in range(6):
                anchors, a_items = make_anchors()
                tiles = list(anchors)
                if f in (1, 2):
                    tiles.append(make_tile(10, "meld", seat, "T5", 220.0, 150.0))
                    tiles.append(make_tile(20, "meld", seat, "T5", 242.0, 150.0))
                elif f in (3, 4):
                    tiles.append(make_tile(20, "meld", seat, "T5", 242.0, 150.0))
                    tiles.append(make_tile(30, "meld", seat, "T5", 264.0, 150.0))
                srows.append(make_row(f, f * 200, tiles, items=a_items))
            ev = pack_events(self._run_stream(srows))
            self.assertEqual(len(ev), 1)
            confirm_frames.append(ev[0][0])
        self.assertEqual(
            len(set(confirm_frames)),
            1,
            f"Asymmetric confirmation frames: {confirm_frames}",
        )

    def test_negative_revealed_opponent_hand_ignored(self):
        rows = []
        for f in range(5):
            anchors, a_items = make_anchors()
            revealed = [
                make_tile(50 + i, "hand", 2, f"B{i + 1}", 300.0 + 25.0 * i, 100.0)
                for i in range(4)
            ]
            meld = [
                make_tile(10, "meld", 2, "W5", 220.0, 150.0),
                make_tile(11, "meld", 2, "W5", 242.0, 150.0),
                make_tile(12, "meld", 2, "W5", 264.0, 150.0),
            ]
            rows.append(make_row(f, f * 200, anchors + revealed + meld, items=a_items))
        self.assertEqual(pack_events(self._run_stream(rows)), [])


class TestMeldOverlay(unittest.TestCase):
    def test_chow_requires_its_own_pickup_on_the_same_row(self):
        engine = MeldEvidence()
        faces = {13: "B3", 14: "B4", 15: "B5"}

        def ok():
            return engine._chow_pickup(3, 15, faces, [])

        self.assertFalse(ok())
        valid = dict(frame=9, id=14, code="B4", source=2)
        for fault in [dict(frame=16), dict(code="B5"), dict(source=0), dict(id=22)]:
            engine.source_calls[3] = [valid | fault]
            self.assertFalse(ok())
        engine.source_calls[3] = [valid, valid.copy()]
        self.assertFalse(ok())
        engine.source_calls[3] = [valid]
        self.assertFalse(engine._chow_pickup(3, 15, faces, [{"ids": [11, 12, 13]}]))
        self.assertTrue(ok())

    def test_independent_fourth_and_cross_seat_id_are_preserved(self):
        from meld_evidence import _SyntheticPack

        engine = MeldEvidence()

        def item(tid, seat=3, code="T3"):
            return dict(id=tid, code=code, zone="meld", seat=seat, frame=3, ms=600)

        pack = _SyntheticPack(
            1001,
            3,
            ("T3",) * 3,
            "pung",
            [item(i) | {"pack": 1001} for i in (1, 2, 3)],
            {1, 2, 3, 81},
            1,
            3,
            600,
        )
        engine.synthetic_packs[1001] = pack
        items = [item(13), item(1), item(2), item(3), item(81, 2, "B4")]
        row = make_row(4, 800, [], items=items)
        memory = engine._project_memory(row, set(), [], [], is_duplicate=False)
        self.assertEqual({x["id"] for x in memory["items"]}, {1, 2, 3, 13, 81})
        # A reused ID alone cannot eliminate a different face on another seat.
        row = make_row(5, 1000, [], items=[item(1, 2, "W7")])
        memory = engine._project_memory(row, set(), [], [], is_duplicate=False)
        self.assertEqual(len(memory["items"]), 4)
        self.assertEqual(memory["items"][0]["code"], "W7")
        self.assertEqual(
            set(memory["packs"][0]["ids"]),
            {x["id"] for x in memory["items"] if x.get("pack") == 1001},
        )

    def test_matching_ids_do_not_erase_conflicting_native_faces(self):
        from meld_evidence import _SyntheticPack

        engine = MeldEvidence()
        engine.synthetic_packs[1001] = _SyntheticPack(
            1001, 3, ("T3",) * 3, "pung", [], {1, 2, 3}, 1, 3, 600
        )
        raw = {
            "pack": 1,
            "seat": 3,
            "codes": ["T5"] * 3,
            "ids": [1, 2, 3],
            "kind": "pung",
        }
        row = make_row(4, 800, [], packs=[raw])
        suppressed, _ = engine._sync_native_packs(row, False, None)
        self.assertFalse(suppressed)


class TestMeldEvidenceDevCases(unittest.TestCase):
    def _run_dev_game(self, name):
        archive = ROOT / "brain/evidence/vision-joint/blind-games.json.gz"
        if not archive.is_file():
            self.skipTest("需要已开分的录像归档")
        with gzip.open(archive) as f:
            (clip,) = [g["clip"] for g in json.load(f) if str(g["seed"]) == name]
        path = ROOT / "build/v184/new/sealed" / clip / "v19.tracks.gz"
        if not path.is_file():
            self.skipTest("需要本机的 V19 封存观测")
        eng = MeldEvidence()
        outs = []
        with gzip.open(path, "rt") as f:
            for line in f:
                raw = json.loads(line)
                snap = copy.deepcopy(raw)
                out = eng.step(raw)
                assert_row_invariants(self, snap, raw, out)
                outs.append(out)
        return outs

    def test_dev_3080700_and_3020534_improvements_and_dedup(self):
        # 3080700: seat 3 W8 W8 W8 confirmed by report time, not necessarily before the decision cutoff (308).
        outs = self._run_dev_game("3080700")
        s3_events = [
            (f, u)
            for f, u in pack_events(outs)
            if u["seat"] == 3 and u["codes"] == ["W8", "W8", "W8"]
        ]
        self.assertEqual(
            len(s3_events), 1, f"Expected single deduplicated W8 event, got {s3_events}"
        )
        self.assertLess(s3_events[0][0], 315)
        # Confirmed pack remains present at f=315 and f=354 and f=395.
        for idx in (315, 354, 395):
            s3_packs = [p for p in outs[idx]["memory"]["packs"] if p["seat"] == 3]
            self.assertEqual(len(s3_packs), 1)
            self.assertEqual(s3_packs[0]["codes"], ["W8", "W8", "W8"])

        # 3020534: seat 3 B7 B8 B9 confirmed at/before f=283 and deduped at f=289.
        outs2 = self._run_dev_game("3020534")
        s3_ev2 = [
            (f, u)
            for f, u in pack_events(outs2)
            if u["seat"] == 3 and u["codes"] == ["B7", "B8", "B9"]
        ]
        self.assertEqual(
            len(s3_ev2), 1, f"Expected single deduplicated B7/B8/B9 event, got {s3_ev2}"
        )
        self.assertLessEqual(s3_ev2[0][0], 283)

    def test_dev_unconfirmed_disputed_cases_stay_in_review(self):
        # 3030432 & 3042015: middle tile lacks valid corroboration -> must NOT fabricate pack_confirmed.
        for name in ("3030432", "3042015"):
            outs = self._run_dev_game(name)
            s3_conf = [
                (f, u)
                for f, u in pack_events(outs)
                if u["seat"] == 3 and u["kind"] == "pack_confirmed"
            ]
            self.assertEqual(
                s3_conf, [], f"{name} should not fabricate seat 3 pack: {s3_conf}"
            )
            self.assertTrue(
                any(r["seat"] == 3 for out in outs for r in out["meldReview"]),
                f"{name} should emit seat 3 meldReview evidence",
            )


if __name__ == "__main__":
    unittest.main()

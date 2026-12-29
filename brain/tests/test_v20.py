"""Comprehensive unittest suite for brain/vision/tiles/v20.py."""

from __future__ import annotations

import copy
import gzip
import json
import math
import sys
import tempfile
import time
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Ensure direct `import v20` works via brain/vision/tiles on sys.path
_THIS_FILE = Path(__file__).resolve()
_CANDIDATE_DIRS = [
    _THIS_FILE.parents[1] / "vision" / "tiles",
    Path.cwd() / "brain" / "vision" / "tiles",
    _THIS_FILE.parent,
]
for _d in _CANDIDATE_DIRS:
    if (_d / "v20.py").is_file():
        _d_str = str(_d)
        if _d_str not in sys.path:
            sys.path.insert(0, _d_str)
        break

import v20
from v20 import MAX_COPIES_PER_CODE, V20, VALID_CODES, smooth


def _make_quad(
    cx: float, cy: float, w: float = 25.0, h: float = 22.0
) -> list[list[float]]:
    hw, hh = 0.5 * w, 0.5 * h
    return [
        [cx - hw, cy - hh],
        [cx + hw, cy - hh],
        [cx + hw, cy + hh],
        [cx - hw, cy + hh],
    ]


def _apply_h_pts(
    H: Sequence[Sequence[float]], pts: Sequence[Sequence[float]]
) -> list[list[float]]:
    out: list[list[float]] = []
    for x, y in pts:
        w = H[2][0] * x + H[2][1] * y + H[2][2]
        u = (H[0][0] * x + H[0][1] * y + H[0][2]) / w
        v = (H[1][0] * x + H[1][1] * y + H[1][2]) / w
        out.append([u, v])
    return out


def _make_tile(
    tid: int | None,
    code: str | None,
    cx: float,
    cy: float,
    *,
    zone: str = "river",
    seat: int | None = 1,
    confidence: float | None = 0.98,
    score: float | None = 0.94,
    zone_score: float | None = 0.99,
    seat_score: float | None = 0.97,
    surface: str = "face",
    border: bool = False,
    state: str = "clear",
    inferred_link: bool = False,
    status: str = "matched",
    quad: list[list[float]] | None = None,
    w: float = 25.0,
    h: float = 22.0,
) -> dict[str, Any]:
    return {
        "quad": quad if quad is not None else _make_quad(cx, cy, w=w, h=h),
        "score": score,
        "surface": surface,
        "border": border,
        "state": state,
        "code": code,
        "confidence": confidence,
        "zone": zone,
        "seat": seat,
        "zone_score": zone_score,
        "seat_score": seat_score,
        "id": tid,
        "inferred_link": inferred_link,
        "seen": 5,
        "status": status,
    }


def _make_row(
    frame: int,
    t_ms: float,
    tiles: list[dict[str, Any]],
    *,
    segment: Any = 1,
    reset: bool = False,
    duplicate: bool = False,
    size: list[int] | None = None,
    memory_items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "frame": frame,
        "t_ms": t_ms,
        "size": [1024, 576] if size is None else size,
        "segment": segment,
        "reset": reset,
        "tiles": tiles,
        "groups": [],
        "changes": [],
        "memory": {
            "items": [] if memory_items is None else memory_items,
            "updates": [],
            "packs": [],
        },
    }
    if duplicate:
        row["duplicate"] = True
    return row


def _anchor_tiles_4(
    H_table_to_img: list[list[float]] | None = None,
    id_offset: int = 0,
) -> list[dict[str, Any]]:
    specs = [
        (101 + id_offset, "W1", 200.0, 110.0, 1),
        (102 + id_offset, "B2", 480.0, 115.0, 1),
        (103 + id_offset, "T3", 210.0, 310.0, 2),
        (104 + id_offset, "W4", 495.0, 305.0, 3),
    ]
    out: list[dict[str, Any]] = []
    for tid, code, x, y, seat in specs:
        q = _make_quad(x, y)
        if H_table_to_img is not None:
            q = _apply_h_pts(H_table_to_img, q)
        out.append(_make_tile(tid, code, x, y, zone="river", seat=seat, quad=q))
    return out


class TestV20(unittest.TestCase):
    def test_interface_schema_and_json_serializable(self) -> None:
        engine = V20()
        row = _make_row(
            155,
            31000.0,
            [_make_tile(235, "W2", 228.0, 99.0, zone="river", seat=1)],
            memory_items=[
                {
                    "id": 235,
                    "code": "W2",
                    "zone": "river",
                    "seat": 1,
                    "ms": 31000.0,
                    "frame": 155,
                }
            ],
        )
        snap = engine.step(row)
        for key in (
            "frame",
            "t_ms",
            "segment",
            "items",
            "ambiguous",
            "hypotheses",
            "plane",
        ):
            self.assertIn(key, snap)
        self.assertEqual(snap["frame"], 155)
        self.assertEqual(snap["t_ms"], 31000.0)
        self.assertEqual(snap["segment"], 1)
        self.assertFalse(snap["offline"])
        self.assertEqual(len(snap["items"]), 1)
        item = snap["items"][0]
        for k in ("id", "zone", "seat", "code", "frame", "ms"):
            self.assertIn(k, item)
        self.assertEqual(
            (item["id"], item["code"], item["zone"], item["seat"]),
            (235, "W2", "river", 1),
        )
        self.assertLessEqual(len(snap["hypotheses"]), 8)
        self.assertAlmostEqual(
            sum(h["probability"] for h in snap["hypotheses"]), 1.0, places=4
        )
        # Strictly JSON-serializable
        encoded = json.dumps(snap)
        self.assertIsInstance(encoded, str)

    def test_input_not_mutated_and_causal_history_independent(self) -> None:
        engine = V20()
        rows = [
            _make_row(10, 1000.0, _anchor_tiles_4()),
            _make_row(
                11,
                1200.0,
                _anchor_tiles_4() + [_make_tile(200, "B7", 340.0, 200.0, seat=2)],
            ),
            _make_row(
                12,
                1400.0,
                _anchor_tiles_4()
                + [_make_tile(200, "B8", 340.0, 200.0, seat=2, confidence=0.72)],
            ),
            _make_row(13, 1600.0, [], reset=True),
        ]
        saved_snaps: list[dict[str, Any]] = []
        frozen_copies: list[dict[str, Any]] = []

        for r in rows:
            before_row = copy.deepcopy(r)
            snap = engine.step(r)
            self.assertEqual(r, before_row, "step() must never mutate input row")
            saved_snaps.append(snap)
            frozen_copies.append(copy.deepcopy(snap))

        for orig, frozen in zip(saved_snaps, frozen_copies):
            self.assertEqual(
                orig,
                frozen,
                "earlier causal snapshots must never be retroactively mutated",
            )

    def test_future_suffix_replacement_does_not_change_prefix(self) -> None:
        prefix = [
            _make_row(
                50,
                5000.0,
                _anchor_tiles_4()
                + [_make_tile(300, None, 350.0, 210.0, seat=2, confidence=None)],
            ),
            _make_row(
                51,
                5200.0,
                _anchor_tiles_4()
                + [
                    _make_tile(
                        300, "T5", 350.0, 210.0, seat=2, confidence=0.45, state="blur"
                    )
                ],
            ),
            _make_row(52, 5400.0, _anchor_tiles_4()),  # tile 300 occluded
        ]
        suffix_a = [
            _make_row(
                53,
                5600.0,
                _anchor_tiles_4()
                + [_make_tile(999, "T5", 350.0, 210.0, seat=2, confidence=0.99)],
            ),
            _make_row(
                54,
                5800.0,
                _anchor_tiles_4()
                + [_make_tile(999, "T5", 350.0, 210.0, seat=2, confidence=0.99)],
            ),
        ]
        suffix_b = [
            _make_row(
                53,
                5600.0,
                _anchor_tiles_4()
                + [_make_tile(888, "W9", 350.0, 210.0, seat=2, confidence=0.99)],
            ),
            _make_row(54, 5800.0, [], segment=2, reset=True),
        ]

        eng_a = V20()
        out_a = [eng_a.step(r) for r in prefix + suffix_a]

        eng_b = V20()
        out_b = [eng_b.step(r) for r in prefix + suffix_b]

        self.assertEqual(
            out_a[:3],
            out_b[:3],
            "Replacing future suffix must not alter causal prefix snapshots",
        )

    def test_planar_homography_outlier_rejection_and_non_planar_exclusion(self) -> None:
        engine = V20()
        # 6 well-spread river/meld anchors on reference frame
        base_specs = [
            (1, "W1", 180.0, 100.0, "river", 1),
            (2, "B2", 520.0, 105.0, "river", 1),
            (3, "T3", 190.0, 320.0, "river", 2),
            (4, "W4", 530.0, 310.0, "meld", 3),
            (5, "B5", 350.0, 160.0, "river", 0),
            (6, "T6", 360.0, 280.0, "meld", 2),
            (7, "W7", 260.0, 210.0, "river", 1),
            (8, "B8", 450.0, 220.0, "river", 3),
        ]
        f0_tiles = [
            _make_tile(tid, c, x, y, zone=z, seat=s)
            for tid, c, x, y, z, s in base_specs
        ]
        s0 = engine.step(_make_row(1, 100.0, f0_tiles))
        self.assertTrue(s0["plane"]["valid"])
        self.assertEqual(s0["plane"]["status"], "initialized")

        # True projective homography (rotation + scale + perspective tilt + translation)
        theta = math.radians(11.0)
        sc = 0.94
        H_t2i = [
            [sc * math.cos(theta), -sc * math.sin(theta), 62.0],
            [sc * math.sin(theta), sc * math.cos(theta), -28.0],
            [0.00018, -0.00012, 1.0],
        ]
        f1_tiles: list[dict[str, Any]] = []
        for idx, (tid, c, x, y, z, s) in enumerate(base_specs):
            q = _apply_h_pts(H_t2i, _make_quad(x, y))
            if idx in (6, 7):
                # Corrupt 2 river tiles into gross 140px spatial outliers!
                q = [[px + 135.0, py - 85.0] for px, py in q]
            f1_tiles.append(_make_tile(tid, c, x, y, zone=z, seat=s, quad=q))

        # Add upright standing hand tiles, moving tiles, and wall tiles with wild motion
        for k in range(6):
            f1_tiles.append(
                _make_tile(
                    500 + k, f"W{k + 1}", 150.0 + k * 55.0, 500.0, zone="hand", seat=0
                )
            )
        for k in range(4):
            f1_tiles.append(
                _make_tile(
                    600 + k, f"B{k + 1}", 700.0 + k * 30.0, 400.0, zone="moving", seat=1
                )
            )
        for k in range(5):
            f1_tiles.append(
                _make_tile(
                    700 + k, None, 120.0 + k * 30.0, 60.0, zone="wall", seat=None
                )
            )

        s1 = engine.step(_make_row(2, 300.0, f1_tiles))
        plane = s1["plane"]
        self.assertTrue(plane["valid"])
        self.assertEqual(plane["model"], "homography")
        self.assertEqual(plane["inlier_count"], 6)
        self.assertGreaterEqual(plane["outlier_count"], 2)
        self.assertEqual(plane["rejected_non_planar"], 15)
        self.assertLess(plane["reprojection_error"], 2.0)

        # Ensure none of the non-planar tiles leaked into plane inliers
        inlier_ids = {rec["obs_id"] for rec in plane["inliers"]}
        self.assertTrue(inlier_ids.issubset({1, 2, 3, 4, 5, 6}))

    def test_planar_degeneracy_collinear_and_sparse_fallback(self) -> None:
        # 1) Strictly collinear 4 river tiles -> must fall back to similarity (NOT homography!)
        eng1 = V20()
        row_pts = [
            (1, "W1", 200.0, 150.0),
            (2, "W2", 260.0, 150.0),
            (3, "W3", 320.0, 150.0),
            (4, "W4", 380.0, 150.0),
        ]
        eng1.step(
            _make_row(
                1, 100.0, [_make_tile(i, c, x, y, seat=1) for i, c, x, y in row_pts]
            )
        )

        ang = math.radians(8.0)
        H_sim = [
            [math.cos(ang), -math.sin(ang), 30.0],
            [math.sin(ang), math.cos(ang), 15.0],
            [0.0, 0.0, 1.0],
        ]
        f2_tiles = [
            _make_tile(i, c, x, y, seat=1, quad=_apply_h_pts(H_sim, _make_quad(x, y)))
            for i, c, x, y in row_pts
        ]
        s2 = eng1.step(_make_row(2, 300.0, f2_tiles))
        self.assertTrue(s2["plane"]["valid"])
        self.assertEqual(s2["plane"]["model"], "similarity")
        self.assertEqual(s2["plane"]["fallback_reason"], "collinear_anchors")
        self.assertLess(s2["plane"]["reprojection_error"], 1.0)

        # 2) 3 collinear + 1 off-line (projectively degenerate for homography!) -> must NOT use homography
        eng2 = V20()
        deg_pts = [
            (1, "W1", 200.0, 150.0),
            (2, "W2", 270.0, 150.0),
            (3, "W3", 340.0, 150.0),
            (4, "W4", 270.0, 260.0),
        ]
        eng2.step(
            _make_row(
                1, 100.0, [_make_tile(i, c, x, y, seat=1) for i, c, x, y in deg_pts]
            )
        )
        f2_deg = [
            _make_tile(i, c, x, y, seat=1, quad=_apply_h_pts(H_sim, _make_quad(x, y)))
            for i, c, x, y in deg_pts
        ]
        s2_deg = eng2.step(_make_row(2, 300.0, f2_deg))
        self.assertTrue(s2_deg["plane"]["valid"])
        self.assertIn(s2_deg["plane"]["model"], ("affine", "similarity"))
        self.assertNotEqual(s2_deg["plane"]["model"], "homography")

        # 3) Single planar tile -> translation fallback; 0 planar tiles -> lost
        eng3 = V20()
        eng3.step(_make_row(1, 100.0, [_make_tile(10, "B3", 250.0, 200.0, seat=2)]))
        s_tr = eng3.step(
            _make_row(2, 300.0, [_make_tile(10, "B3", 268.0, 212.0, seat=2)])
        )
        self.assertTrue(s_tr["plane"]["valid"])
        self.assertEqual(s_tr["plane"]["model"], "translation")
        self.assertEqual(s_tr["plane"]["fallback_reason"], "single_anchor")

        s_lost = eng3.step(
            _make_row(
                3, 500.0, [_make_tile(90, "W1", 300.0, 500.0, zone="hand", seat=0)]
            )
        )
        self.assertFalse(s_lost["plane"]["valid"])
        self.assertEqual(s_lost["plane"]["status"], "lost")

    def test_same_spot_reentry_id_switch_and_temp_unread(self) -> None:
        engine = V20()
        target_xy = (340.0, 210.0)
        # Frame 1: 4 anchors + target W2 (id=10)
        s1 = engine.step(
            _make_row(
                1, 100.0, _anchor_tiles_4() + [_make_tile(10, "W2", *target_xy, seat=1)]
            )
        )
        w2_items = [it for it in s1["items"] if it["code"] == "W2"]
        self.assertEqual(len(w2_items), 1)
        orig_eid = w2_items[0]["entity_id"]

        # Frame 2-3: target occluded behind hand
        engine.step(_make_row(2, 300.0, _anchor_tiles_4()))
        s3 = engine.step(_make_row(3, 500.0, _anchor_tiles_4()))
        w2_occ = [it for it in s3["items"] if it["code"] == "W2"]
        self.assertEqual(len(w2_occ), 1)
        self.assertTrue(w2_occ[0]["occluded"])

        # Frame 4: camera pans/rotates slightly AND target reappears at same table spot
        # with BRAND NEW id=99 and code=None (temporarily unread!)
        ang = math.radians(6.0)
        H_shift = [
            [math.cos(ang), -math.sin(ang), 45.0],
            [math.sin(ang), math.cos(ang), -18.0],
            [0.0, 0.0, 1.0],
        ]
        q_target = _apply_h_pts(H_shift, _make_quad(*target_xy))
        s4 = engine.step(
            _make_row(
                4,
                700.0,
                _anchor_tiles_4(H_table_to_img=H_shift)
                + [
                    _make_tile(
                        99, None, *target_xy, seat=1, confidence=None, quad=q_target
                    )
                ],
            )
        )
        w2_re = [it for it in s4["items"] if it["code"] == "W2"]
        self.assertEqual(
            len(w2_re), 1, "Same-spot re-entry must not create duplicate entity"
        )
        self.assertEqual(w2_re[0]["entity_id"], orig_eid)
        self.assertEqual(w2_re[0]["id"], 99)
        self.assertFalse(w2_re[0]["occluded"])
        self.assertGreaterEqual(w2_re[0]["id_switches"], 1)

    def test_distinct_same_code_tiles_not_merged(self) -> None:
        engine = V20()
        # Frame 1: 4 anchors + first W2 at (300, 210) + two W2s in self hand
        tiles_f1 = _anchor_tiles_4() + [
            _make_tile(201, "W2", 300.0, 210.0, zone="river", seat=1),
            _make_tile(301, "W2", 260.0, 500.0, zone="hand", seat=0),
            _make_tile(302, "W2", 300.0, 500.0, zone="hand", seat=0),
        ]
        s1 = engine.step(_make_row(1, 100.0, tiles_f1))
        hand_w2 = [
            it for it in s1["items"] if it["code"] == "W2" and it["zone"] == "hand"
        ]
        self.assertEqual(len(hand_w2), 2, "Two W2s in self hand must stay distinct")

        # Frame 2: First river W2 at (300, 210) is occluded while a SECOND river W2
        # is placed in the adjacent slot (332, 210) (~1.35 tile widths away!)
        tiles_f2 = _anchor_tiles_4() + [
            _make_tile(202, "W2", 332.0, 210.0, zone="river", seat=1),
            _make_tile(301, "W2", 260.0, 500.0, zone="hand", seat=0),
            _make_tile(302, "W2", 300.0, 500.0, zone="hand", seat=0),
        ]
        s2 = engine.step(_make_row(2, 300.0, tiles_f2))
        river_w2 = [
            it for it in s2["items"] if it["code"] == "W2" and it["zone"] == "river"
        ]
        self.assertEqual(
            len(river_w2),
            2,
            "Distinct adjacent same-code river tiles must NOT be merged",
        )
        all_w2 = [it for it in s2["items"] if it["code"] == "W2"]
        self.assertEqual(len(all_w2), 4)

    def test_id_jump_conflict_preserves_original_entity(self) -> None:
        engine = V20()
        # Frame 1: W2 (id=10) at (280, 200)
        engine.step(
            _make_row(
                1,
                100.0,
                _anchor_tiles_4() + [_make_tile(10, "W2", 280.0, 200.0, seat=1)],
            )
        )
        # Frame 2: W2 is occluded, tracker mistakenly reassigns id=10 to B7 at (400, 210)!
        s2 = engine.step(
            _make_row(
                2,
                300.0,
                _anchor_tiles_4() + [_make_tile(10, "B7", 400.0, 210.0, seat=1)],
            )
        )
        codes = {it["code"] for it in s2["items"]}
        self.assertIn("W2", codes, "Original W2 entity must survive tracker ID jump")
        self.assertIn("B7", codes, "New B7 tile must be tracked separately")
        amb_types = {a["type"] for a in s2["ambiguous"]}
        self.assertIn("id_jump_conflict", amb_types)

    def test_sudden_head_turn_relocalization_with_all_new_ids(self) -> None:
        engine = V20()
        base = _anchor_tiles_4() + [_make_tile(105, "B9", 345.0, 215.0, seat=0)]
        engine.step(_make_row(1, 100.0, base))
        engine.step(_make_row(2, 300.0, base))

        # Sudden head turn away: 0 planar tiles, only self hand visible
        s3 = engine.step(
            _make_row(
                3, 900.0, [_make_tile(401, "T1", 300.0, 500.0, zone="hand", seat=0)]
            )
        )
        self.assertFalse(s3["plane"]["valid"])
        self.assertEqual(len([it for it in s3["items"] if it["zone"] == "river"]), 5)

        # Head turns back with 14-degree roll + shift + tilt, AND ALL IDs changed (501..505) + new T8!
        theta = math.radians(14.0)
        H_turn = [
            [0.95 * math.cos(theta), -0.95 * math.sin(theta), 88.0],
            [0.95 * math.sin(theta), 0.95 * math.cos(theta), -32.0],
            [0.00014, -0.00010, 1.0],
        ]
        f4_tiles = _anchor_tiles_4(H_table_to_img=H_turn, id_offset=400)
        f4_tiles.append(
            _make_tile(
                505,
                "B9",
                345.0,
                215.0,
                seat=0,
                quad=_apply_h_pts(H_turn, _make_quad(345.0, 215.0)),
            )
        )
        f4_tiles.append(
            _make_tile(
                506,
                "T8",
                390.0,
                215.0,
                seat=0,
                quad=_apply_h_pts(H_turn, _make_quad(390.0, 215.0)),
            )
        )
        s4 = engine.step(_make_row(4, 1800.0, f4_tiles))
        self.assertTrue(s4["plane"]["valid"])
        self.assertTrue(s4["plane"]["relocalized"])
        self.assertEqual(s4["plane"]["model"], "homography")
        self.assertLess(s4["plane"]["reprojection_error"], 2.0)

        river_items = [it for it in s4["items"] if it["zone"] == "river"]
        self.assertEqual(
            len(river_items),
            6,
            "5 relocalized tiles + 1 new tile = 6 (zero duplicates)",
        )
        self.assertEqual(
            {it["code"] for it in river_items}, {"W1", "B2", "T3", "W4", "B9", "T8"}
        )

    def test_safety_negative_cases(self) -> None:
        engine = V20()
        # Unknown codes, other seats' hands, wall/moving/unknown, face-down dark tile,
        # 5 distinct W2s (> max 4), and null optional fields!
        tiles = [
            # Valid 4 W2s + 1 bogus 5th W2 at 5 distinct spots
            _make_tile(1, "W2", 180.0, 120.0, zone="river", seat=0),
            _make_tile(2, "W2", 250.0, 120.0, zone="river", seat=1),
            _make_tile(3, "W2", 320.0, 120.0, zone="meld", seat=2),
            _make_tile(4, "W2", 390.0, 120.0, zone="river", seat=3),
            _make_tile(5, "W2", 460.0, 120.0, zone="river", seat=1, confidence=0.95),
            # Forbidden: other seats' hand tiles (even with 0.99 confidence!)
            _make_tile(10, "B1", 100.0, 50.0, zone="hand", seat=1, confidence=0.99),
            _make_tile(11, "B2", 140.0, 50.0, zone="hand", seat=2, confidence=0.99),
            _make_tile(12, "B3", 180.0, 50.0, zone="hand", seat=3, confidence=0.99),
            _make_tile(13, "B4", 220.0, 50.0, zone="hand", seat=None, confidence=0.99),
            # Forbidden: non-target zones
            _make_tile(20, "T1", 550.0, 100.0, zone="wall", seat=1, confidence=0.99),
            _make_tile(21, "T2", 600.0, 100.0, zone="moving", seat=0, confidence=0.99),
            _make_tile(22, "T3", 650.0, 100.0, zone="unknown", seat=0, confidence=0.99),
            # Forbidden: dark / face-down tile with leaked code
            _make_tile(
                30,
                "T5",
                300.0,
                260.0,
                zone="meld",
                seat=2,
                surface="back",
                confidence=0.99,
            ),
            # Forbidden: invalid/unknown code names
            _make_tile(40, "Z1", 200.0, 260.0, zone="river", seat=1),
            _make_tile(41, "RED", 240.0, 260.0, zone="river", seat=1),
            _make_tile(42, "W0", 280.0, 260.0, zone="river", seat=1),
            _make_tile(43, "W10", 320.0, 260.0, zone="river", seat=1),
            # Malformed / None fields
            {
                "id": 50,
                "code": None,
                "zone": "river",
                "seat": 0,
                "quad": None,
                "score": None,
                "confidence": None,
                "zone_score": None,
                "seat_score": None,
                "border": None,
                "state": None,
            },
        ]
        snap = engine.step(_make_row(1, 100.0, tiles))
        items = snap["items"]

        # Every emitted item must obey all safety invariants
        w2_count = 0
        for it in items:
            self.assertIn(it["code"], VALID_CODES)
            self.assertIn(it["zone"], ("hand", "river", "meld"))
            if it["zone"] == "hand":
                self.assertEqual(it["seat"], 0)
            self.assertNotIn(
                it["code"], ("B1", "B2", "B3", "B4", "T1", "T2", "T3", "T5")
            )
            if it["code"] == "W2":
                w2_count += 1
        self.assertLessEqual(
            w2_count, MAX_COPIES_PER_CODE, "Never emit more than 4 copies of any tile"
        )
        self.assertEqual(w2_count, 4)

        amb_types = {a["type"] for a in snap["ambiguous"]}
        self.assertIn("max_code_count_conflict", amb_types)
        self.assertIn("invalid_code_ignored", amb_types)

    def test_stale_memory_items_and_duplicate_frames_not_multiplied(self) -> None:
        # Part A: Stale memory.items must NEVER be multiplied as new evidence
        engine = V20()
        weak_tile = _make_tile(
            77, "W6", 300.0, 200.0, seat=1, confidence=0.45, state="blur", border=True
        )
        stale_mem = [
            {
                "id": 77,
                "code": "W6",
                "zone": "river",
                "seat": 1,
                "ms": 100.0,
                "frame": 1,
            }
        ]
        s1 = engine.step(_make_row(1, 100.0, [weak_tile], memory_items=stale_mem))
        self.assertEqual(
            s1["items"],
            [],
            "Single weak blurry border read must not commit prematurely",
        )

        for f in range(2, 12):
            sf = engine.step(
                _make_row(f, 100.0 + f * 200.0, [], memory_items=stale_mem)
            )
            self.assertEqual(
                sf["items"],
                [],
                "Repeated stale memory.items must never inflate evidence",
            )

        # Part B: Duplicate frames must not amplify evidence or mutate input/history
        engine2 = V20()
        r1 = _make_row(1, 100.0, [weak_tile])
        s_first = engine2.step(r1)
        self.assertEqual(s_first["items"], [])
        first_copy = copy.deepcopy(s_first)

        for k in range(8):
            r_dup = _make_row(1, 100.0, [weak_tile], duplicate=True)
            r_dup_before = copy.deepcopy(r_dup)
            s_dup = engine2.step(r_dup)
            self.assertEqual(r_dup, r_dup_before)
            self.assertTrue(s_dup["duplicate"])
            self.assertEqual(
                s_dup["items"], [], "Duplicate frames must not multiply evidence"
            )
        self.assertEqual(s_first, first_copy)

    def test_ambiguous_multi_candidate_not_forced_as_reliable(self) -> None:
        engine = V20()
        # Frame 1: tile id=50 reads W2 (0.72)
        s1 = engine.step(
            _make_row(
                1,
                100.0,
                _anchor_tiles_4()
                + [_make_tile(50, "W2", 340.0, 210.0, seat=2, confidence=0.72)],
            )
        )
        self.assertTrue(any(it["code"] == "W2" for it in s1["items"]))

        # Frame 2: same static tile reads W3 (0.72) -> exact Bayesian conflict!
        s2 = engine.step(
            _make_row(
                2,
                300.0,
                _anchor_tiles_4()
                + [_make_tile(50, "W3", 340.0, 210.0, seat=2, confidence=0.72)],
            )
        )
        # Must NOT pretend either W2 or W3 is a reliable decision on this contested tile
        contested_codes = [it["code"] for it in s2["items"] if it["id"] == 50]
        self.assertEqual(
            contested_codes,
            [],
            "Split multi-candidate conflict must not be forced into reliable items",
        )
        # Both competing hypotheses must exist in the ranked beam
        self.assertGreaterEqual(len(s2["hypotheses"]), 2)
        hyp_codes_for_50 = set()
        for h in s2["hypotheses"][:2]:
            for it in h["items"]:
                if it["id"] == 50:
                    hyp_codes_for_50.add(it["code"])
        self.assertEqual(hyp_codes_for_50, {"W2", "W3"})
        self.assertTrue(any(a["type"] == "code_conflict" for a in s2["ambiguous"]))

        # Frame 3: clear confirmation of W3 (0.98) resolves cleanly!
        s3 = engine.step(
            _make_row(
                3,
                500.0,
                _anchor_tiles_4()
                + [_make_tile(50, "W3", 340.0, 210.0, seat=2, confidence=0.98)],
            )
        )
        resolved = [it for it in s3["items"] if it["id"] == 50]
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0]["code"], "W3")

    def test_irregular_timestamps_segment_and_reset(self) -> None:
        engine = V20()
        # Same timestamp (dt=0), then huge irregular jump (dt=25000ms)
        engine.step(_make_row(10, 5000.0, _anchor_tiles_4(), segment=1))
        s2 = engine.step(_make_row(11, 5000.0, _anchor_tiles_4(), segment=1))
        self.assertEqual(s2["dt_ms"], 0.0)
        s3 = engine.step(_make_row(25, 30000.0, _anchor_tiles_4(), segment=1))
        self.assertEqual(s3["dt_ms"], 25000.0)
        self.assertEqual(len(s3["items"]), 4)

        # Segment change must reset state cleanly (no leakage of segment 1 tiles)
        s4 = engine.step(
            _make_row(
                26, 30200.0, [_make_tile(900, "B9", 250.0, 150.0, seat=0)], segment=2
            )
        )
        self.assertTrue(s4["reset"])
        self.assertEqual([it["code"] for it in s4["items"]], ["B9"])

        # Explicit reset must clear previous tiles
        s5 = engine.step(
            _make_row(
                27,
                30400.0,
                [_make_tile(901, "T7", 250.0, 150.0, seat=3)],
                segment=2,
                reset=True,
            )
        )
        self.assertTrue(s5["reset"])
        self.assertEqual([it["code"] for it in s5["items"]], ["T7"])

    def test_offline_smooth_extra_discoveries_and_no_future_leak(self) -> None:
        # Discovery 1: Unread tile on frames 1..3 resolved by frame 4..5;
        # AND brand-new tile first appearing on frame 4 must NOT leak backward to frames 1..3!
        engine = V20()
        rows = [
            _make_row(
                1,
                100.0,
                _anchor_tiles_4()
                + [_make_tile(200, None, 350.0, 200.0, seat=2, confidence=None)],
            ),
            _make_row(
                2,
                300.0,
                _anchor_tiles_4()
                + [_make_tile(200, None, 350.0, 200.0, seat=2, confidence=None)],
            ),
            _make_row(
                3, 500.0, _anchor_tiles_4()
            ),  # tile 200 occluded while still unread
            _make_row(
                4,
                700.0,
                _anchor_tiles_4()
                + [
                    _make_tile(
                        299, "T9", 350.0, 200.0, seat=2, confidence=0.98
                    ),  # re-entry with ID switch + clear read!
                    _make_tile(
                        305, "B8", 410.0, 200.0, seat=2, confidence=0.98
                    ),  # brand new tile only appearing at frame 4
                ],
            ),
            _make_row(
                5,
                900.0,
                _anchor_tiles_4()
                + [
                    _make_tile(299, "T9", 350.0, 200.0, seat=2, confidence=0.99),
                    _make_tile(305, "B8", 410.0, 200.0, seat=2, confidence=0.99),
                ],
            ),
        ]
        causal = [engine.step(r) for r in rows]
        causal_frozen = copy.deepcopy(causal)

        # Verify causal prefix has neither T9 nor B8 on frames 1..3
        for idx in (0, 1, 2):
            codes = {it["code"] for it in causal[idx]["items"]}
            self.assertNotIn("T9", codes)
            self.assertNotIn("B8", codes)
            self.assertFalse(causal[idx]["offline"])

        smoothed = smooth(causal)
        # Equal length, causal untouched, offline=True on every snapshot
        self.assertEqual(len(smoothed), len(causal))
        self.assertEqual(
            causal, causal_frozen, "smooth() must never modify causal snapshots"
        )
        self.assertTrue(all(s["offline"] is True for s in smoothed))

        # Offline smoothing MUST discover T9 on frames 1..3 with explicit posterior evidence
        for idx in (0, 1, 2):
            codes = {it["code"] for it in smoothed[idx]["items"]}
            self.assertIn(
                "T9",
                codes,
                f"Offline smooth should resolve initially unread T9 at frame {idx + 1}",
            )
            self.assertNotIn(
                "B8",
                codes,
                "Tile that did not exist until frame 4 must NOT leak backward to frames 1..3",
            )
            self.assertTrue(smoothed[idx]["offline_changed"])
            t9_item = next(it for it in smoothed[idx]["items"] if it["code"] == "T9")
            self.assertTrue(t9_item["offline_inferred"])
            self.assertIn("posterior_evidence", t9_item)
            self.assertTrue(
                any(
                    f > smoothed[idx]["frame"]
                    for f in t9_item["posterior_evidence"]["supporting_frames"]
                )
            )

        # Discovery 2: Ambiguous reentry_vs_new under lost plane resolved by later simultaneous sighting!
        eng2 = V20()
        rows2 = [
            _make_row(1, 100.0, [_make_tile(10, "W2", 200.0, 150.0, seat=1)]),
            _make_row(2, 300.0, []),  # blackout / head turn away
            # Frame 3: single W2 with brand-new id=99 -> ID-less 1-tile cannot verify plane -> ambiguous reentry_vs_new!
            _make_row(3, 500.0, [_make_tile(99, "W2", 380.0, 160.0, seat=1)]),
            # Frame 4: camera reveals BOTH W2s simultaneously + other anchors!
            _make_row(
                4,
                700.0,
                [
                    _make_tile(10, "W2", 200.0, 150.0, seat=1),
                    _make_tile(99, "W2", 380.0, 160.0, seat=1),
                    _make_tile(11, "B3", 210.0, 300.0, seat=2),
                    _make_tile(12, "T4", 460.0, 300.0, seat=3),
                    _make_tile(13, "W5", 460.0, 140.0, seat=0),
                ],
            ),
        ]
        causal2 = [eng2.step(r) for r in rows2]
        causal2_frozen = copy.deepcopy(causal2)
        # Causal frame 3 must preserve ambiguity and NOT jump to 2 W2s without evidence
        self.assertEqual(
            len([it for it in causal2[2]["items"] if it["code"] == "W2"]), 1
        )
        self.assertTrue(
            any(a["type"] == "reentry_vs_new" for a in causal2[2]["ambiguous"])
        )
        # Causal frame 4 sees both simultaneously -> 2 W2s!
        self.assertEqual(
            len([it for it in causal2[3]["items"] if it["code"] == "W2"]), 2
        )

        smoothed2 = smooth(causal2)
        self.assertEqual(causal2, causal2_frozen)
        # Offline smoothed frame 3 resolves via frame 4's lineage victory to 2 W2s!
        self.assertEqual(
            len([it for it in smoothed2[2]["items"] if it["code"] == "W2"]), 2
        )
        self.assertTrue(smoothed2[2]["offline_changed"])
        self.assertTrue(len(smoothed2[2]["posterior_evidence"]) >= 1)

    def test_cli_jsonl_and_gzip_and_explicit_offline(self) -> None:
        rows = [
            _make_row(
                1,
                100.0,
                _anchor_tiles_4()
                + [_make_tile(50, None, 340.0, 210.0, seat=2, confidence=None)],
            ),
            _make_row(
                2,
                300.0,
                _anchor_tiles_4()
                + [_make_tile(50, "T7", 340.0, 210.0, seat=2, confidence=0.98)],
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            p_jsonl = tmp / "obs.jsonl"
            p_gz = tmp / "obs.jsonl.gz"
            out_causal = tmp / "causal.json"
            out_offline = tmp / "offline.json"
            out_gz = tmp / "gz_causal.json"

            text = "\n".join(json.dumps(r) for r in rows) + "\n"
            p_jsonl.write_text(text, encoding="utf-8")
            with gzip.open(p_gz, "wt", encoding="utf-8") as gz:
                gz.write(text)

            self.assertEqual(v20.main([str(p_jsonl), "-o", str(out_causal)]), 0)
            self.assertEqual(
                v20.main([str(p_jsonl), "--offline", "-o", str(out_offline)]), 0
            )
            self.assertEqual(v20.main([str(p_gz), "-o", str(out_gz)]), 0)

            res_c = json.loads(out_causal.read_text(encoding="utf-8"))
            res_o = json.loads(out_offline.read_text(encoding="utf-8"))
            res_gz = json.loads(out_gz.read_text(encoding="utf-8"))

            self.assertFalse(res_c["offline"])
            self.assertEqual(res_c["mode"], "causal")
            self.assertTrue(res_o["offline"])
            self.assertEqual(res_o["mode"], "offline")
            self.assertEqual(
                res_c, res_gz, ".jsonl.gz input must match .jsonl output exactly"
            )

            # Frame 1 causal has no T7; frame 1 offline resolves T7!
            self.assertNotIn(
                "T7", {it["code"] for it in res_c["snapshots"][0]["items"]}
            )
            self.assertIn("T7", {it["code"] for it in res_o["snapshots"][0]["items"]})

    def test_performance_45_tiles_per_frame_and_beam_bound(self) -> None:
        engine = V20()
        all_codes = list(VALID_CODES)
        t0 = time.perf_counter()
        snapshots: list[dict[str, Any]] = []

        for f in range(60):
            tiles: list[dict[str, Any]] = []
            # 12 river/meld tiles with slight camera drift and occasional occlusion / ID switch
            dx = 2.0 * math.sin(f * 0.15)
            dy = 1.5 * math.cos(f * 0.12)
            for i in range(12):
                if f % 10 == 5 and i in (2, 7):
                    continue  # transient occlusion
                tid = 100 + i + (1000 if (f >= 25 and i == 2) else 0)
                code = None if (f % 7 == 0 and i == 4) else all_codes[i]
                x = 180.0 + (i % 4) * 90.0 + dx
                y = 110.0 + (i // 4) * 85.0 + dy
                tiles.append(
                    _make_tile(
                        tid, code, x, y, zone="river" if i < 9 else "meld", seat=i % 4
                    )
                )

            # 13 self hand tiles
            for i in range(13):
                tiles.append(
                    _make_tile(
                        200 + i,
                        all_codes[12 + i],
                        140.0 + i * 52.0,
                        505.0,
                        zone="hand",
                        seat=0,
                    )
                )

            # 15 other-seat hands & wall tiles + 5 moving/unknown (total = 45 tiles/frame)
            for i in range(10):
                tiles.append(
                    _make_tile(
                        300 + i,
                        all_codes[i],
                        100.0 + i * 35.0,
                        45.0,
                        zone="hand",
                        seat=1 + (i % 3),
                    )
                )
            for i in range(5):
                tiles.append(
                    _make_tile(
                        400 + i, None, 650.0 + i * 30.0, 90.0, zone="wall", seat=None
                    )
                )
            for i in range(5):
                tiles.append(
                    _make_tile(
                        500 + i, None, 720.0 + i * 28.0, 350.0, zone="moving", seat=None
                    )
                )

            snap = engine.step(_make_row(f + 1, (f + 1) * 200.0, tiles))
            self.assertLessEqual(len(snap["hypotheses"]), 8)
            # Verify max-4 invariant on every frame
            counts: dict[str, int] = {}
            for it in snap["items"]:
                counts[it["code"]] = counts.get(it["code"], 0) + 1
                self.assertLessEqual(counts[it["code"]], MAX_COPIES_PER_CODE)
            snapshots.append(snap)

        smoothed = smooth(snapshots)
        elapsed = time.perf_counter() - t0
        self.assertEqual(len(smoothed), 60)
        self.assertLess(
            elapsed,
            5.0,
            f"60 frames x 45 tiles + offline smooth took too long: {elapsed:.2f}s",
        )


if __name__ == "__main__":
    unittest.main()

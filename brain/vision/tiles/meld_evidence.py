"""Causal cross-frame spatial meld evidence for exposed opponent sets.

Confirms three physically distinct flat meld positions across frames even when
tracker IDs churn, drop, or repeat. Never fabricates a missing face from meld
rules, never mutates the input row, never modifies hand or river items, and
keeps unresolved or disputed observations in ``row["meldReview"]``.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from itertools import combinations
import math
from statistics import median
from typing import Any

import numpy as np
from melds import public_face
from packs import alignment, pattern
from v20 import _TablePlaneRegisterer

VALID_CODES = frozenset(f"{s}{n}" for s in "WBT" for n in "123456789")
OPPONENT_SEATS = (1, 2, 3)

MAX_STEP_GAP_MS = 700.0
READ_WINDOW_MS = 10000.0
PAIR_WINDOW_MS = 8500.0
TRIPLE_WINDOW_MS = 8500.0
FRESH_READ_MS = 8500.0
SOURCE_WINDOW_MS = 15000.0
REVIEW_WINDOW_MS = 4000.0
MIN_CORROB_SPAN_MS = 90.0

SYNTHETIC_PACK_BASE = 1000
SYNTHETIC_ID_BASE = 6000000000


def _quad_valid(quad: Any) -> tuple[np.ndarray, np.ndarray, float] | None:
    if not isinstance(quad, (list, tuple)) or len(quad) != 4:
        return None
    pts = []
    for pt in quad:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        x, y = pt[0], pt[1]
        if not (
            isinstance(x, (int, float))
            and not isinstance(x, bool)
            and math.isfinite(float(x))
            and isinstance(y, (int, float))
            and not isinstance(y, bool)
            and math.isfinite(float(y))
        ):
            return None
        pts.append((float(x), float(y)))
    arr = np.asarray(pts, dtype=np.float64)
    # Shoelace area
    x0, y0 = arr[:, 0], arr[:, 1]
    area = 0.5 * abs(float(np.dot(x0, np.roll(y0, -1)) - np.dot(y0, np.roll(x0, -1))))
    if area < 36.0:
        return None
    # Convexity check
    signs = []
    for i in range(4):
        v1 = arr[(i + 1) % 4] - arr[i]
        v2 = arr[(i + 2) % 4] - arr[(i + 1) % 4]
        if float(np.hypot(v1[0], v1[1])) < 1.5:
            return None
        cross = float(v1[0] * v2[1] - v1[1] * v2[0])
        if abs(cross) > 1e-6:
            signs.append(1 if cross > 0.0 else -1)
    if len(signs) != 4 or not (all(s > 0 for s in signs) or all(s < 0 for s in signs)):
        return None
    return arr, arr.mean(axis=0), area


def _project_quad_area(quad_arr: np.ndarray, img2tab) -> float | None:
    pts = []
    for x, y in quad_arr:
        p = img2tab(float(x), float(y))
        if p is None:
            return None
        pts.append(p)
    area2 = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        area2 += x1 * y2 - x2 * y1
    area = 0.5 * abs(area2)
    return area if math.isfinite(area) and area > 1e-3 else None


def _tile_edge_vectors(quad_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e0 = (quad_arr[1] + quad_arr[2] - quad_arr[0] - quad_arr[3]) * 0.5
    e1 = (quad_arr[2] + quad_arr[3] - quad_arr[1] - quad_arr[0]) * 0.5
    return e0, e1


def _adjacent_pair_image(
    q1: np.ndarray, c1: np.ndarray, a1: float, q2: np.ndarray, c2: np.ndarray, a2: float
) -> bool:
    if min(a1, a2) <= 0.0 or max(a1, a2) / min(a1, a2) > 2.2:
        return False
    delta = c2 - c1
    d = float(np.hypot(delta[0], delta[1]))
    if d < 2.0:
        return False
    direction = delta / d
    widths = []
    for q in (q1, q2):
        e0, e1 = _tile_edge_vectors(q)
        s0, s1 = float(np.hypot(e0[0], e0[1])), float(np.hypot(e1[0], e1[1]))
        if min(s0, s1) < 1.0:
            return False
        sim0 = abs(float(np.dot(e0, direction))) / s0
        sim1 = abs(float(np.dot(e1, direction))) / s1
        if max(sim0, sim1) < 0.72:
            return False
        widths.append(s0 if sim0 >= sim1 else s1)
    pitch = 0.5 * (widths[0] + widths[1])
    return 0.55 * pitch <= d <= 1.65 * pitch


def _order_three_points(
    pts: list[tuple[float, float]],
) -> tuple[list[int], float, float] | None:
    """Order 3 points along their principal line; return (indices, pitch, max_cross_ratio)."""
    pairs = [(0, 1), (0, 2), (1, 2)]
    i, j = max(pairs, key=lambda p: math.dist(pts[p[0]], pts[p[1]]))
    k = 3 - i - j
    pi, pj, pk = pts[i], pts[j], pts[k]
    dx, dy = pj[0] - pi[0], pj[1] - pi[1]
    total = math.hypot(dx, dy)
    if total < 2.0:
        return None
    ux, uy = dx / total, dy / total
    vx, vy = pk[0] - pi[0], pk[1] - pi[1]
    along = vx * ux + vy * uy
    cross = abs(vx * uy - vy * ux)
    d1 = math.dist(pi, pk)
    d2 = math.dist(pk, pj)
    if min(d1, d2) < 1.0:
        return None
    pitch = 0.5 * (d1 + d2)
    if not (0.25 * total <= along <= 0.75 * total):
        return None
    if not (0.55 <= d1 / d2 <= 1.82):
        return None
    cross_ratio = cross / pitch
    if cross_ratio > 0.35:
        return None
    # Deterministic endpoint ordering so forward/reversed matches are canonical.
    order = [i, k, j] if pi <= pj else [j, k, i]
    return order, pitch, cross_ratio


def _valid_opponent_face(t: dict[str, Any]) -> bool:
    seat = t.get("seat")
    return (
        isinstance(seat, int)
        and not isinstance(seat, bool)
        and seat in OPPONENT_SEATS
        and isinstance(t.get("id"), int)
        and not isinstance(t.get("id"), bool)
        and public_face(t)
    )


def _qualifying_read(t: dict[str, Any], *, allow_relaxed_zone: bool = False) -> bool:
    code = t.get("code")
    if not isinstance(code, str) or code not in VALID_CODES:
        return False
    if t.get("inferred_link") or t.get("seat_pending") or t.get("old_id") is not None:
        return False
    seat_score = t.get("seat_score") or 0.0
    zone_score = t.get("zone_score") or 0.0
    conf = t.get("confidence") or 0.0
    if seat_score < 0.85:
        return False
    if allow_relaxed_zone:
        if (
            zone_score < 0.55
            or t.get("state") != "clear"
            or conf < 0.95
            or seat_score < 0.95
        ):
            return False
        return True
    if zone_score < 0.70:
        return False
    state = t.get("state")
    if state in ("clear", "small"):
        return conf >= 0.82
    if t.get("distant_read") or t.get("multi_frame"):
        return conf >= 0.80
    return False


def _line_of_four_same_code(tiles: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    by_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tiles:
        code = t.get("code")
        if code in VALID_CODES and _qualifying_read(t):
            by_code[code].append(t)
    for code, seq in by_code.items():
        if len(seq) < 4:
            continue
        for four in combinations(seq, 4):
            if alignment(four) is not None:
                return list(four)
    return None


@dataclass
class _ReadRecord:
    frame: int
    ms: float
    tid: int
    code: str
    xy: tuple[float, float]
    table_area: float | None
    state: str
    conf: float
    is_distant: bool
    zone_score: float
    exact_triple: bool = False


@dataclass
class _PairRecord:
    frame: int
    ms: float
    ids: tuple[int, int]
    codes: tuple[str, str]
    xys: tuple[tuple[float, float], tuple[float, float]]
    pitch: float


@dataclass
class _TripleGeometry:
    seat: int
    slots: list[tuple[float, float]]
    pitch: float
    first_frame: int
    last_frame: int
    last_ms: float
    proof_mode: str
    slot_samples: list[deque] = field(
        default_factory=lambda: [deque(maxlen=15) for _ in range(3)]
    )
    area_samples: deque = field(default_factory=lambda: deque(maxlen=30))
    aligned_frames: set[int] = field(default_factory=set)
    aligned_reads: dict[int, list[_ReadRecord]] = field(
        default_factory=lambda: {0: [], 1: [], 2: []}
    )
    pair_ids_seen: set[int] = field(default_factory=set)

    def median_table_area(self) -> float | None:
        return median(self.area_samples) if self.area_samples else None

    def update_aligned(
        self,
        frame: int,
        ms: float,
        ordered_pts: list[tuple[float, float]],
        pitch: float,
        areas: list[float | None],
    ) -> None:
        # Match forward vs reversed order against existing slot centers.
        fwd = sum(math.dist(self.slots[i], ordered_pts[i]) for i in range(3))
        rev = sum(math.dist(self.slots[i], ordered_pts[2 - i]) for i in range(3))
        pts = ordered_pts if fwd <= rev else list(reversed(ordered_pts))
        for i in range(3):
            self.slot_samples[i].append(pts[i])
            xs = [p[0] for p in self.slot_samples[i]]
            ys = [p[1] for p in self.slot_samples[i]]
            self.slots[i] = (median(xs), median(ys))
        d01 = math.dist(self.slots[0], self.slots[1])
        d12 = math.dist(self.slots[1], self.slots[2])
        self.pitch = 0.5 * (d01 + d12)
        for a in areas:
            if a is not None:
                self.area_samples.append(a)
        self.last_frame = frame
        self.last_ms = ms
        self.aligned_frames.add(frame)
        self.proof_mode = "aligned_triple"


@dataclass
class _SyntheticPack:
    number: int
    seat: int
    codes: tuple[str, ...]
    kind: str
    witnesses: list[dict[str, Any]]
    observed_ids: set[int]
    first_frame: int
    frame: int
    ms: float
    slots: list[tuple[float, float]] = field(default_factory=list)
    pitch: float = 0.0
    native_pack: int | None = None

    def dump_pack(self) -> dict[str, Any]:
        return {
            "pack": self.number,
            "seat": self.seat,
            "kind": self.kind,
            "codes": list(self.codes),
            "ids": [w["id"] for w in self.witnesses],
            "first_frame": self.first_frame,
            "frame": self.frame,
            "ms": self.ms,
            "disputed": False,
        }

    def dump_items(self) -> list[dict[str, Any]]:
        return [dict(w) for w in self.witnesses]


class MeldEvidence:
    """Causal cross-frame spatial meld verifier and pack overlay."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.last: tuple[Any, float, int] | None = None
        self.registerer = _TablePlaneRegisterer()
        self.plane_ref: int | None = None
        self.pack_serial: int = 0
        self.id_serial: int = 0
        self.synthetic_packs: dict[int, _SyntheticPack] = {}
        self.native_alias: dict[int, int] = {}
        self.confirmed_slots: dict[
            tuple[int, int], tuple[list[tuple[float, float]], float]
        ] = {}
        self.point_reads: dict[int, deque[_ReadRecord]] = {
            s: deque(maxlen=300) for s in OPPONENT_SEATS
        }
        self.id_reads: dict[
            int, dict[int, list[tuple[int, float, str, str, float, float]]]
        ] = {s: defaultdict(list) for s in OPPONENT_SEATS}
        self.pairs: dict[int, deque[_PairRecord]] = {
            s: deque(maxlen=160) for s in OPPONENT_SEATS
        }
        self.triples: dict[int, list[_TripleGeometry]] = {s: [] for s in OPPONENT_SEATS}
        self.source_calls: dict[int, list[dict[str, Any]]] = {
            s: [] for s in OPPONENT_SEATS
        }
        self.two_tile_history: dict[int, deque[dict[str, Any]]] = {
            s: deque(maxlen=40) for s in OPPONENT_SEATS
        }
        self.last_reviews: list[dict[str, Any]] = []

    def _clear_plane_coords(self) -> None:
        self.confirmed_slots.clear()
        for s in OPPONENT_SEATS:
            self.point_reads[s].clear()
            self.pairs[s].clear()
            self.triples[s].clear()
            for sc in self.source_calls[s]:
                sc["xy"] = None
        for sp in self.synthetic_packs.values():
            sp.slots = []
            sp.pitch = 0.0

    def _canonical_pack_id(self, native_pack: int | None) -> int | None:
        if native_pack is None:
            return None
        return self.native_alias.get(native_pack, native_pack)

    def _sync_native_packs(
        self,
        row: dict[str, Any],
        plane_trusted: bool,
        img2tab,
    ) -> tuple[set[int], list[dict[str, Any]]]:
        """Bind late native packs to our synthetic packs and record confirmed footprints."""
        mem = row["memory"]
        native_packs = mem.get("packs", [])
        suppressed_native_confirms: set[int] = set()
        converted_upgrades: list[dict[str, Any]] = []

        tiles_by_id = {
            t["id"]: t
            for t in row.get("tiles", [])
            if isinstance(t.get("id"), int) and _valid_opponent_face(t)
        }

        for npk in native_packs:
            nnum = npk["pack"]
            seat = npk["seat"]
            if seat not in OPPONENT_SEATS:
                continue
            ncodes = tuple(sorted(npk["codes"]))
            nids = set(npk.get("ids", []))

            if nnum in self.native_alias:
                sp = self.synthetic_packs[self.native_alias[nnum]]
                sp.observed_ids.update(nids)
                continue

            # Try binding this unaliased native pack to an unabsorbed synthetic pack.
            best_sp = None
            for sp in self.synthetic_packs.values():
                if sp.seat != seat or sp.native_pack is not None:
                    continue
                same_codes = ncodes == sp.codes
                kong_upgrade = len(ncodes) == 4 and ncodes[:3] == sp.codes
                if not (same_codes or kong_upgrade):
                    continue
                # A second chow with the same ranks is possible.
                if sp.kind == "chow" and len(nids & sp.observed_ids) < 2:
                    continue
                best_sp = sp
                break

            if best_sp is not None:
                best_sp.native_pack = nnum
                best_sp.observed_ids.update(nids)
                self.native_alias[nnum] = best_sp.number
                suppressed_native_confirms.add(nnum)
                if len(ncodes) == 4 and ncodes[:3] == best_sp.codes:
                    converted_upgrades.append(
                        {
                            "pack": best_sp.number,
                            "seat": seat,
                            "kind": "pack_upgraded",
                            "codes": list(ncodes),
                            "ids": list(npk["ids"]),
                            "first_frame": npk.get("first_frame", row["frame"]),
                            "frame": row["frame"],
                            "ms": row["t_ms"],
                            "previous": list(best_sp.codes),
                        }
                    )

        # Record table-plane positions of all confirmed packs currently visible.
        if plane_trusted:
            for npk in native_packs:
                seat = npk["seat"]
                if seat not in OPPONENT_SEATS:
                    continue
                cpack = self._canonical_pack_id(npk["pack"])
                pts = []
                for i in npk.get("ids", []):
                    t = tiles_by_id.get(i)
                    if t is None:
                        continue
                    qv = _quad_valid(t.get("quad"))
                    if qv is None:
                        continue
                    p = img2tab(float(qv[1][0]), float(qv[1][1]))
                    if p is not None:
                        pts.append(p)
                if len(pts) >= 2:
                    dists = [
                        math.dist(a, b)
                        for a, b in combinations(pts, 2)
                        if math.dist(a, b) > 1.0
                    ]
                    if dists:
                        pitch = min(dists)
                        self.confirmed_slots[seat, cpack] = (pts, pitch)
                        if cpack in self.synthetic_packs:
                            self.synthetic_packs[cpack].slots = pts
                            self.synthetic_packs[cpack].pitch = pitch

            for sp in self.synthetic_packs.values():
                if sp.slots and sp.pitch > 0.0:
                    self.confirmed_slots.setdefault(
                        (sp.seat, sp.number), (sp.slots, sp.pitch)
                    )

        return suppressed_native_confirms, converted_upgrades

    def _effective_packs(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        """Current confirmed packs (native remapped + unabsorbed synthetic)."""
        packs = []
        seen_canonical = set()
        for npk in row["memory"].get("packs", []):
            cp = dict(npk)
            cp["codes"] = list(npk["codes"])
            cp["ids"] = list(npk["ids"])
            cnum = self._canonical_pack_id(npk["pack"])
            cp["pack"] = cnum
            packs.append(cp)
            seen_canonical.add(cnum)
        for sp in self.synthetic_packs.values():
            if sp.number not in seen_canonical:
                packs.append(sp.dump_pack())
        return packs

    def _tile_belongs_to_confirmed_pack(
        self,
        seat: int,
        tid: int,
        txy: tuple[float, float] | None,
        packs: list[dict[str, Any]],
    ) -> bool:
        for p in packs:
            if p["seat"] != seat:
                continue
            if tid in p["ids"]:
                return True
            sp = self.synthetic_packs.get(p["pack"])
            if sp is not None and tid in sp.observed_ids:
                # Only treat observed_id as occupied if we either lack plane coords
                # or the tile lies near the pack's recorded footprint.
                if txy is None or not sp.slots or sp.pitch <= 0.0:
                    return True
                if min(math.dist(txy, sxy) for sxy in sp.slots) <= 0.60 * sp.pitch:
                    return True
            slot_info = self.confirmed_slots.get((seat, p["pack"]))
            if txy is not None and slot_info is not None:
                pts, pitch = slot_info
                if (
                    pitch > 0.0
                    and min(math.dist(txy, sxy) for sxy in pts) <= 0.55 * pitch
                ):
                    return True
        return False

    def _prune_windows(self, now: float) -> None:
        for s in OPPONENT_SEATS:
            while (
                self.point_reads[s] and now - self.point_reads[s][0].ms > READ_WINDOW_MS
            ):
                self.point_reads[s].popleft()
            while self.pairs[s] and now - self.pairs[s][0].ms > PAIR_WINDOW_MS:
                self.pairs[s].popleft()
            while (
                self.two_tile_history[s]
                and now - self.two_tile_history[s][0]["ms"] > REVIEW_WINDOW_MS
            ):
                self.two_tile_history[s].popleft()
            self.triples[s] = [
                g for g in self.triples[s] if now - g.last_ms <= TRIPLE_WINDOW_MS
            ]
            self.source_calls[s] = [
                sc for sc in self.source_calls[s] if now - sc["ms"] <= SOURCE_WINDOW_MS
            ]
            stale_ids = []
            for tid, seq in self.id_reads[s].items():
                kept = [r for r in seq if now - r[1] <= READ_WINDOW_MS]
                if kept:
                    self.id_reads[s][tid] = kept
                else:
                    stale_ids.append(tid)
            for tid in stale_ids:
                del self.id_reads[s][tid]

    def _record_sources(
        self, row: dict[str, Any], plane_trusted: bool, img2tab
    ) -> None:
        now = float(row["t_ms"])
        frame = int(row["frame"])
        tiles_by_id = {
            t["id"]: t for t in row.get("tiles", []) if isinstance(t.get("id"), int)
        }
        for u in row["memory"].get("updates", []):
            kind = u.get("kind")
            if kind == "river_to_meld" and u.get("seat") in OPPONENT_SEATS:
                code = u.get("code")
                tid = u.get("id")
                if code in VALID_CODES and isinstance(tid, int):
                    xy = None
                    if plane_trusted and tid in tiles_by_id:
                        qv = _quad_valid(tiles_by_id[tid].get("quad"))
                        if qv is not None:
                            xy = img2tab(float(qv[1][0]), float(qv[1][1]))
                    self.source_calls[u["seat"]].append(
                        {
                            "frame": frame,
                            "ms": now,
                            "code": code,
                            "id": tid,
                            "xy": xy,
                            "source": u.get("source"),
                        }
                    )
            elif kind == "source_vacated" and u.get("seat") in OPPONENT_SEATS:
                removed = u.get("removed") or {}
                code = removed.get("code")
                if code in VALID_CODES:
                    self.source_calls[u["seat"]].append(
                        {
                            "frame": frame,
                            "ms": now,
                            "code": code,
                            "id": None,
                            "xy": None,
                        }
                    )
        # Update coordinates of any recorded river_to_meld ID if seen on trusted plane.
        if plane_trusted:
            for s in OPPONENT_SEATS:
                for sc in self.source_calls[s]:
                    if sc["xy"] is None and sc["id"] in tiles_by_id:
                        t = tiles_by_id[sc["id"]]
                        if t.get("seat") == s and t.get("zone") == "meld":
                            qv = _quad_valid(t.get("quad"))
                            if qv is not None:
                                sc["xy"] = img2tab(float(qv[1][0]), float(qv[1][1]))

    def _find_or_create_triple(
        self,
        seat: int,
        ordered_pts: list[tuple[float, float]],
        pitch: float,
        frame: int,
        ms: float,
        areas: list[float | None],
        proof_mode: str,
    ) -> _TripleGeometry:
        for g in self.triples[seat]:
            fwd = max(math.dist(g.slots[i], ordered_pts[i]) for i in range(3))
            rev = max(math.dist(g.slots[i], ordered_pts[2 - i]) for i in range(3))
            if min(fwd, rev) <= 0.48 * max(g.pitch, pitch):
                if proof_mode == "aligned_triple":
                    g.update_aligned(frame, ms, ordered_pts, pitch, areas)
                else:
                    g.last_frame = frame
                    g.last_ms = ms
                return g
        g = _TripleGeometry(
            seat=seat,
            slots=list(ordered_pts),
            pitch=pitch,
            first_frame=frame,
            last_frame=frame,
            last_ms=ms,
            proof_mode=proof_mode,
        )
        for i in range(3):
            g.slot_samples[i].append(ordered_pts[i])
        for a in areas:
            if a is not None:
                g.area_samples.append(a)
        if proof_mode == "aligned_triple":
            g.aligned_frames.add(frame)
        self.triples[seat].append(g)
        return g

    def _detect_split_pairs(
        self, seat: int, frame: int, now: float, packs: list[dict[str, Any]]
    ) -> None:
        """Promote two opposite-side co-visible adjacent pairs sharing a pivot into a 3-slot triple."""
        plist = list(self.pairs[seat])
        if len(plist) < 4:
            return
        # Build directed edges (pivot_xy -> neighbor_xy) for every pair observation.
        # Group observations into stable pair clusters by endpoints in table coords.
        clusters: list[dict[str, Any]] = []
        for rec in plist:
            p0, p1 = rec.xys
            a, b = (p0, p1) if p0 <= p1 else (p1, p0)
            matched = None
            for cl in clusters:
                d_tol = 0.28 * max(cl["pitch"], rec.pitch)
                if math.dist(cl["a"], a) <= d_tol and math.dist(cl["b"], b) <= d_tol:
                    matched = cl
                    break
            if matched is None:
                clusters.append(
                    {
                        "a": a,
                        "b": b,
                        "a_pts": [a],
                        "b_pts": [b],
                        "pitch": rec.pitch,
                        "frames": {rec.frame: rec.ms},
                        "first_frame": rec.frame,
                        "last_frame": rec.frame,
                        "last_ms": rec.ms,
                    }
                )
            else:
                matched["a_pts"].append(a)
                matched["b_pts"].append(b)
                matched["a"] = (
                    median(p[0] for p in matched["a_pts"]),
                    median(p[1] for p in matched["a_pts"]),
                )
                matched["b"] = (
                    median(p[0] for p in matched["b_pts"]),
                    median(p[1] for p in matched["b_pts"]),
                )
                matched["pitch"] = math.dist(matched["a"], matched["b"])
                matched["frames"][rec.frame] = rec.ms
                matched["first_frame"] = min(matched["first_frame"], rec.frame)
                matched["last_frame"] = max(matched["last_frame"], rec.frame)
                matched["last_ms"] = max(matched["last_ms"], rec.ms)

        # Keep only multi-frame corroborated pairs (>=2 distinct frames, >=90ms span).
        stable = [
            cl
            for cl in clusters
            if len(cl["frames"]) >= 2
            and max(cl["frames"].values()) - min(cl["frames"].values())
            >= MIN_CORROB_SPAN_MS
        ]
        if len(stable) < 2:
            return

        for c1, c2 in combinations(stable, 2):
            if max(c1["last_frame"], c2["last_frame"]) != frame:
                continue
            d1, d2 = c1["pitch"], c2["pitch"]
            if min(d1, d2) < 1.0 or not (0.62 <= d1 / d2 <= 1.60):
                continue
            piv_tol = 0.28 * min(d1, d2)
            # Check all 4 possible shared-pivot endpoint pairings.
            for p1_piv, p1_tip in ((c1["a"], c1["b"]), (c1["b"], c1["a"])):
                for p2_piv, p2_tip in ((c2["a"], c2["b"]), (c2["b"], c2["a"])):
                    if math.dist(p1_piv, p2_piv) > piv_tol:
                        continue
                    v1 = (p1_tip[0] - p1_piv[0], p1_tip[1] - p1_piv[1])
                    v2 = (p2_tip[0] - p2_piv[0], p2_tip[1] - p2_piv[1])
                    n1, n2 = math.hypot(*v1), math.hypot(*v2)
                    if n1 < 1.0 or n2 < 1.0:
                        continue
                    cos_ang = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
                    if cos_ang >= -0.88:
                        continue
                    mid = (0.5 * (p1_piv[0] + p2_piv[0]), 0.5 * (p1_piv[1] + p2_piv[1]))
                    if math.dist(p1_tip, p2_tip) < 1.55 * min(d1, d2):
                        continue
                    # Ensure none of the 3 slots overlaps a confirmed pack.
                    pts = (
                        [p1_tip, mid, p2_tip]
                        if p1_tip <= p2_tip
                        else [p2_tip, mid, p1_tip]
                    )
                    if any(
                        self._tile_belongs_to_confirmed_pack(seat, -999999, p, packs)
                        for p in pts
                    ):
                        continue
                    pitch = 0.5 * (
                        math.dist(pts[0], pts[1]) + math.dist(pts[1], pts[2])
                    )
                    g = self._find_or_create_triple(
                        seat, pts, pitch, frame, now, [], "split_pairs"
                    )
                    g.first_frame = min(
                        g.first_frame, c1["first_frame"], c2["first_frame"]
                    )

    def _assign_slot_reads(
        self, g: _TripleGeometry, now: float
    ) -> dict[int, dict[str, list[_ReadRecord]]]:
        """Collect unambiguous 1-to-1 per-frame reads for each of the 3 slots of ``g``."""
        per_slot: dict[int, dict[int, _ReadRecord]] = {0: {}, 1: {}, 2: {}}
        med_area = g.median_table_area()

        # First, include exact 3-tile aligned frame reads directly matched to (0, 1, 2).
        for slot_idx in (0, 1, 2):
            for rec in g.aligned_reads[slot_idx]:
                if now - rec.ms <= READ_WINDOW_MS:
                    prev = per_slot[slot_idx].get(rec.frame)
                    if prev is None or rec.conf > prev.conf:
                        per_slot[slot_idx][rec.frame] = rec

        # Next, assign historical single/pair reads on the trusted plane 1-to-1 per frame.
        by_frame: dict[int, list[_ReadRecord]] = defaultdict(list)
        for rec in self.point_reads[g.seat]:
            if now - rec.ms > READ_WINDOW_MS:
                continue
            if rec.frame in g.aligned_frames:
                continue
            if med_area is not None and rec.table_area is not None:
                if rec.table_area > 1.75 * med_area:
                    continue
            by_frame[rec.frame].append(rec)

        max_dist = 0.32 * g.pitch
        for f, recs in by_frame.items():
            candidates = []
            for r_idx, rec in enumerate(recs):
                dists = sorted((math.dist(rec.xy, g.slots[k]), k) for k in (0, 1, 2))
                d_best, k_best = dists[0]
                d_second = dists[1][0]
                if d_best <= max_dist and d_best <= 0.55 * d_second:
                    candidates.append((d_best, r_idx, k_best, rec))
            candidates.sort(key=lambda x: x[0])
            used_r: set[int] = set()
            used_k: set[int] = set()
            for _, r_idx, k_best, rec in candidates:
                if r_idx in used_r or k_best in used_k:
                    continue
                used_r.add(r_idx)
                used_k.add(k_best)
                prev = per_slot[k_best].get(f)
                if prev is None or rec.conf > prev.conf:
                    per_slot[k_best][f] = rec

        out: dict[int, dict[str, list[_ReadRecord]]] = {
            0: defaultdict(list),
            1: defaultdict(list),
            2: defaultdict(list),
        }
        for k in (0, 1, 2):
            for rec in sorted(per_slot[k].values(), key=lambda r: r.frame):
                out[k][rec.code].append(rec)
        return out

    def _slot_has_source_call(
        self, g: _TripleGeometry, slot_idx: int, code: str
    ) -> int | None:
        """Return river_to_meld tile id if that source call landed at ``slot_idx``."""
        for sc in self.source_calls[g.seat]:
            if sc["code"] != code or sc["id"] is None:
                continue
            if (
                sc["xy"] is not None
                and math.dist(sc["xy"], g.slots[slot_idx]) <= 0.42 * g.pitch
            ):
                return sc["id"]
        return None

    def _select_witnesses(
        self,
        seat: int,
        codes_by_slot: tuple[str, str, str],
        reads_by_slot: tuple[list[_ReadRecord], list[_ReadRecord], list[_ReadRecord]],
        preferred_ids: tuple[int | None, int | None, int | None],
        forbidden_ids: set[int],
        pack_num: int,
    ) -> tuple[list[dict[str, Any]], set[int]]:
        """Pick 3 distinct non-colliding witness entries with authentic frame/ms timestamps."""
        observed_all: set[int] = set()
        slot_options: list[list[tuple[int, _ReadRecord]]] = []
        for k in (0, 1, 2):
            latest_by_id: dict[int, _ReadRecord] = {}
            for rec in reads_by_slot[k]:
                observed_all.add(rec.tid)
                prev = latest_by_id.get(rec.tid)
                if prev is None or rec.frame >= prev.frame:
                    latest_by_id[rec.tid] = rec
            pref = preferred_ids[k]
            # Sort candidate IDs: preferred source ID first, then non-forbidden, then latest frame.
            ordered = sorted(
                latest_by_id.items(),
                key=lambda kv: (
                    kv[0] != pref,
                    kv[0] in forbidden_ids,
                    -kv[1].frame,
                    -kv[1].conf,
                ),
            )
            slot_options.append(ordered[:6])

        # Try exact bipartite matching of 3 distinct non-forbidden observed IDs.
        best_match: list[tuple[int, _ReadRecord]] | None = None
        for o0 in slot_options[0]:
            if o0[0] in forbidden_ids:
                continue
            for o1 in slot_options[1]:
                if o1[0] in forbidden_ids or o1[0] == o0[0]:
                    continue
                for o2 in slot_options[2]:
                    if o2[0] in forbidden_ids or o2[0] in (o0[0], o1[0]):
                        continue
                    best_match = [o0, o1, o2]
                    break
                if best_match is not None:
                    break
            if best_match is not None:
                break

        chosen: list[tuple[int, _ReadRecord]] = []
        if best_match is not None:
            chosen = best_match
        else:
            # 3 independent spatial slots had repeated/colliding tracker IDs (e.g., only 2 IDs).
            # Reuse non-colliding observed IDs where possible and synthesize a unique ID for the rest,
            # always keeping the real observed frame and ms of that spatial slot.
            used: set[int] = set(forbidden_ids)
            for k in (0, 1, 2):
                picked = None
                for tid, rec in slot_options[k]:
                    if tid not in used:
                        picked = (tid, rec)
                        used.add(tid)
                        break
                if picked is None:
                    latest_rec = reads_by_slot[k][-1]
                    while True:
                        self.id_serial += 1
                        synth_id = SYNTHETIC_ID_BASE + self.id_serial
                        if synth_id not in used:
                            break
                    used.add(synth_id)
                    picked = (synth_id, latest_rec)
                chosen.append(picked)

        witnesses = []
        for k, (wid, rec) in enumerate(chosen):
            witnesses.append(
                {
                    "id": wid,
                    "code": codes_by_slot[k],
                    "zone": "meld",
                    "seat": seat,
                    "ms": rec.ms,
                    "frame": rec.frame,
                    "pack": pack_num,
                }
            )
        witnesses.sort(key=lambda w: (w["code"], w["id"]))
        return witnesses, observed_all

    def _direct_chow(self, seat, frame, codes, reads, packs):
        """Consecutive ranks alone can straddle two melds. Require one
        simultaneous, directly visible row including the tracked pickup."""
        live = [r for rs in reads for r in rs if r.frame == frame]
        if (
            len(live) != 3
            or len({r.tid for r in live}) != 3
            or tuple(r.code for r in live) != codes
            or any(
                not r.exact_triple
                or r.state != "clear"
                or r.conf < 0.95
                or r.zone_score < 0.85
                for r in live
            )
        ):
            return False
        return self._chow_pickup(seat, frame, {r.tid: r.code for r in live}, packs)

    def _chow_pickup(self, seat, frame, faces, packs):
        ids = set(faces)
        if len(ids) != 3 or any(ids.intersection(p["ids"]) for p in packs):
            return False
        sources = [
            s for s in self.source_calls[seat] if s["id"] in ids and s["frame"] < frame
        ]
        if len(sources) != 1 or sources[0].get("source") != (seat - 1) % 4:
            return False
        sc = sources[0]
        return faces[sc["id"]] == sc["code"]

    def _evaluate_triple(
        self,
        g: _TripleGeometry,
        row: dict[str, Any],
        packs: list[dict[str, Any]],
        current_items: list[dict[str, Any]],
        fourth_codes: set[str],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Evaluate a 3-slot geometry. Returns (confirmed_spec_or_None, review_or_None)."""
        now = float(row["t_ms"])
        frame = int(row["frame"])
        seat = g.seat

        slot_reads = self._assign_slot_reads(g, now)
        # Check whether at least one slot (or the aligned triple itself) got fresh input on this frame.
        touched_now = (g.last_frame == frame) or any(
            rec.frame == frame
            for k in (0, 1, 2)
            for recs in slot_reads[k].values()
            for rec in recs
        )

        # Adjacent ranks can straddle an existing chow and a new row.
        # Multi-frame completion is restricted to pungs.
        valid_candidates = []
        for c0, r0 in slot_reads[0].items():
            for c1, r1 in slot_reads[1].items():
                for c2, r2 in slot_reads[2].items():
                    kind = pattern((c0, c1, c2))
                    if kind == "chow":
                        if not self._direct_chow(
                            seat, frame, (c0, c1, c2), (r0, r1, r2), packs
                        ):
                            continue
                    elif kind != "pung" or c0 in fourth_codes:
                        continue
                    # Per-slot corroboration: >=2 distinct frames spanning >=90ms, weight >=1.65, fresh.
                    ok = True
                    clear_or_small_slots = 0
                    clear_slots = 0
                    total_score = 0.0
                    pref_ids = []
                    for k, ck, rk in ((0, c0, r0), (1, c1, r1), (2, c2, r2)):
                        if (
                            len(rk) < 2
                            or rk[-1].ms - rk[0].ms < MIN_CORROB_SPAN_MS
                            or now - rk[-1].ms > FRESH_READ_MS
                        ):
                            ok = False
                            break
                        w_ck = sum(min(1.0, r.conf) for r in rk)
                        if w_ck < 1.65:
                            ok = False
                            break
                        src_id = self._slot_has_source_call(g, k, ck)
                        pref_ids.append(src_id)
                        score_ck = w_ck + (1.0 if src_id is not None else 0.0)
                        ck_exact = sum(1 for r in rk if r.exact_triple)
                        # Symmetric contrary-read window: every contrary read since
                        # min(rk[0].ms, now - FRESH_READ_MS) is checked equally.
                        sym_start = min(rk[0].ms, now - FRESH_READ_MS)
                        for other_c, other_r in slot_reads[k].items():
                            if other_c == ck:
                                continue
                            rec_other = [r for r in other_r if r.ms >= sym_start]
                            if not rec_other:
                                continue
                            other_w = sum(min(1.0, r.conf) for r in rec_other)
                            other_clear = sum(
                                1 for r in rec_other if r.state == "clear"
                            )
                            other_exact_clear = sum(
                                1
                                for r in rec_other
                                if r.exact_triple and r.state == "clear"
                            )
                            if other_clear >= 2 and (
                                other_w > 1.20 * score_ck or w_ck < 0.85 * other_w
                            ):
                                ok = False
                                break
                            if len(rec_other) >= 3 and other_w > 1.50 * score_ck:
                                ok = False
                                break
                            if (
                                other_exact_clear >= 1
                                and ck_exact == 0
                                and other_w >= 0.50 * w_ck
                            ):
                                ok = False
                                break
                        if not ok:
                            break
                        if any(
                            r.state in ("clear", "small") and r.conf >= 0.88 for r in rk
                        ):
                            clear_or_small_slots += 1
                        if any(r.state == "clear" and r.conf >= 0.90 for r in rk):
                            clear_slots += 1
                        total_score += score_ck
                    if not ok or clear_or_small_slots < 2 or clear_slots < 1:
                        continue
                    valid_candidates.append(
                        (total_score, kind, (c0, c1, c2), (r0, r1, r2), tuple(pref_ids))
                    )

        # Build slot diagnostic summaries for review if not confirmed.
        def make_review(kind: str, reason: str) -> dict[str, Any]:
            slot_summaries = []
            best_codes = []
            for k in (0, 1, 2):
                by_c = {c: len(rs) for c, rs in sorted(slot_reads[k].items())}
                top_c = (
                    max(
                        slot_reads[k].items(),
                        key=lambda kv: (len(kv[1]), sum(r.conf for r in kv[1])),
                    )[0]
                    if slot_reads[k]
                    else None
                )
                best_codes.append(top_c)
                frames = sorted({r.frame for rs in slot_reads[k].values() for r in rs})[
                    -6:
                ]
                ids = sorted({r.tid for rs in slot_reads[k].values() for r in rs})[:6]
                slot_summaries.append(
                    {
                        "position": [round(g.slots[k][0], 2), round(g.slots[k][1], 2)],
                        "code": top_c,
                        "reads": by_c,
                        "frames": frames,
                        "ids": ids,
                    }
                )
            return {
                "kind": kind,
                "seat": seat,
                "codes": best_codes,
                "frame": frame,
                "ms": now,
                "first_frame": g.first_frame,
                "proof_mode": g.proof_mode,
                "reason": reason,
                "slots": slot_summaries,
            }

        if not valid_candidates:
            if now - g.last_ms <= REVIEW_WINDOW_MS:
                # Distinguish face dispute vs unread 3rd slot.
                has_dispute = False
                for k in (0, 1, 2):
                    if not slot_reads[k]:
                        continue
                    for other_c, rs in slot_reads[k].items():
                        if sum(1 for r in rs if r.state == "clear") >= 2:
                            other_slots_codes = [
                                max(slot_reads[j].items(), key=lambda kv: len(kv[1]))[0]
                                for j in (0, 1, 2)
                                if j != k and slot_reads[j]
                            ]
                            if (
                                len(other_slots_codes) == 2
                                and other_slots_codes[0] == other_slots_codes[1]
                                and other_c != other_slots_codes[0]
                            ):
                                has_dispute = True
                if has_dispute:
                    return None, make_review("face_dispute", "slot_face_dispute")
                read_slot_count = sum(1 for k in (0, 1, 2) if slot_reads[k])
                if read_slot_count >= 2:
                    return None, make_review("incomplete_meld", "unread_third_slot")
            return None, None

        # Reject if two different valid patterns both qualify (genuine ambiguity).
        distinct_patterns = {tuple(sorted(c[2])) for c in valid_candidates}
        if len(distinct_patterns) > 1:
            return None, make_review("face_dispute", "ambiguous_meld_pattern")

        if not touched_now:
            return None, None

        _, kind, codes_by_slot, reads_by_slot, pref_ids = max(
            valid_candidates, key=lambda x: x[0]
        )
        sorted_codes = tuple(sorted(codes_by_slot))

        # Exclusivity checks: max 4 packs per seat, no duplicate pung of same code.
        seat_packs = [p for p in packs if p["seat"] == seat]
        if len(seat_packs) >= 4:
            return None, make_review("blocked_conflict", "seat_pack_limit")
        if kind == "pung" and any(
            tuple(p["codes"][:3]) == sorted_codes for p in seat_packs
        ):
            return None, make_review("blocked_conflict", "duplicate_pung")

        # 4-tile conservation check against hand, river, and other packs (never touch hand/river!).
        code_set = set(sorted_codes)
        kept_items = [
            it
            for it in current_items
            if not (
                it["zone"] == "meld"
                and it["seat"] == seat
                and it.get("pack") is None
                and it["code"] in code_set
            )
        ]
        counts = Counter(it["code"] for it in kept_items)
        for c in sorted_codes:
            counts[c] += 1
        if any(counts[c] > 4 for c in code_set):
            return None, make_review("blocked_conflict", "tile_over_limit")

        # Allocate canonical pack number and distinct non-colliding witness IDs.
        self.pack_serial += 1
        pack_num = SYNTHETIC_PACK_BASE + self.pack_serial
        forbidden_ids = {it["id"] for it in kept_items}
        witnesses, observed_ids = self._select_witnesses(
            seat, codes_by_slot, reads_by_slot, pref_ids, forbidden_ids, pack_num
        )
        if kind == "chow" and any(w["frame"] != frame for w in witnesses):
            return None, make_review("blocked_conflict", "unresolved_pickup")
        first_frame = min(
            g.first_frame,
            *(r.frame for rs in reads_by_slot for r in rs),
        )
        sp = _SyntheticPack(
            number=pack_num,
            seat=seat,
            codes=sorted_codes,
            kind=kind,
            witnesses=witnesses,
            observed_ids=observed_ids | {w["id"] for w in witnesses},
            first_frame=first_frame,
            frame=frame,
            ms=now,
            slots=list(g.slots),
            pitch=g.pitch,
        )
        return {"pack": sp}, None

    def _try_direct_aligned_fallback(
        self,
        seat: int,
        seq: list[dict[str, Any]],
        row: dict[str, Any],
        packs: list[dict[str, Any]],
        current_items: list[dict[str, Any]],
        fourth_codes: set[str],
    ) -> _SyntheticPack | None:
        """When plane registration is unavailable, allow a simultaneous clear aligned triple
        whose 3 distinct track IDs each already have corroborated prior reads."""
        now = float(row["t_ms"])
        frame = int(row["frame"])
        if len(seq) != 3 or len({t["id"] for t in seq}) != 3:
            return None
        max_z = max((t.get("zone_score") or 0.0) for t in seq)
        relaxed = max_z >= 0.85 and all(
            _qualifying_read(t, allow_relaxed_zone=True) for t in seq
        )
        if not relaxed and not all(
            _qualifying_read(t) and t.get("state") == "clear" for t in seq
        ):
            return None
        codes = tuple(sorted(t["code"] for t in seq))
        kind = pattern(codes)
        if kind == "chow":
            if any(
                t["state"] != "clear"
                or t["confidence"] < 0.95
                or t["zone_score"] < 0.85
                for t in seq
            ):
                return None
            if not self._chow_pickup(
                seat, frame, {t["id"]: t["code"] for t in seq}, packs
            ):
                return None
        elif kind != "pung" or codes[0] in fourth_codes:
            return None
        # Each of the 3 IDs must have >=2 frames spanning >=90ms for this exact code.
        first_frame = frame
        for t in seq:
            hist = [
                r for r in self.id_reads[seat].get(t["id"], []) if r[2] == t["code"]
            ]
            if len(hist) < 2 or hist[-1][1] - hist[0][1] < MIN_CORROB_SPAN_MS:
                return None
            # Reject if that ID had contrary clear reads.
            contrary = [
                r
                for r in self.id_reads[seat].get(t["id"], [])
                if r[2] != t["code"] and r[3] == "clear"
            ]
            if len(contrary) >= 2:
                return None
            first_frame = min(first_frame, hist[0][0])

        seat_packs = [p for p in packs if p["seat"] == seat]
        if len(seat_packs) >= 4:
            return None
        if kind == "pung" and any(tuple(p["codes"][:3]) == codes for p in seat_packs):
            return None

        code_set = set(codes)
        kept_items = [
            it
            for it in current_items
            if not (
                it["zone"] == "meld"
                and it["seat"] == seat
                and it.get("pack") is None
                and it["code"] in code_set
            )
        ]
        counts = Counter(it["code"] for it in kept_items)
        for c in codes:
            counts[c] += 1
        if any(counts[c] > 4 for c in code_set):
            return None
        forbidden_ids = {it["id"] for it in kept_items}
        if any(t["id"] in forbidden_ids for t in seq):
            return None

        self.pack_serial += 1
        pack_num = SYNTHETIC_PACK_BASE + self.pack_serial
        witnesses = sorted(
            [
                {
                    "id": t["id"],
                    "code": t["code"],
                    "zone": "meld",
                    "seat": seat,
                    "ms": now,
                    "frame": frame,
                    "pack": pack_num,
                }
                for t in seq
            ],
            key=lambda w: (w["code"], w["id"]),
        )
        return _SyntheticPack(
            number=pack_num,
            seat=seat,
            codes=codes,
            kind=kind,
            witnesses=witnesses,
            observed_ids={w["id"] for w in witnesses},
            first_frame=first_frame,
            frame=frame,
            ms=now,
        )

    def _project_memory(
        self,
        row: dict[str, Any],
        suppressed_native_confirms: set[int],
        converted_upgrades: list[dict[str, Any]],
        new_packs: list[_SyntheticPack],
        *,
        is_duplicate: bool = False,
    ) -> dict[str, Any]:
        """Return a fresh memory dict preserving hand/river untouched and adding canonical packs."""
        mem = row["memory"]
        now = float(row["t_ms"])

        # 1. Packs: remap aliased native packs, append unabsorbed synthetic packs.
        out_packs = []
        present_pack_nums = set()
        for npk in mem.get("packs", []):
            cp = dict(npk)
            cp["codes"] = list(npk["codes"])
            cp["ids"] = list(npk["ids"])
            cnum = self._canonical_pack_id(npk["pack"])
            cp["pack"] = cnum
            out_packs.append(cp)
            present_pack_nums.add(cnum)

        unabsorbed_synthetic: list[_SyntheticPack] = []
        for sp in self.synthetic_packs.values():
            if sp.number not in present_pack_nums:
                out_packs.append(sp.dump_pack())
                present_pack_nums.add(sp.number)
                unabsorbed_synthetic.append(sp)

        # 2. Items: NEVER modify hand or river. Remap native packed items, suppress
        # ungrouped meld duplicates of unabsorbed synthetic packs, append synthetic pack items.
        # A three-tile group may replace at most its own multiplicity of
        # loose readings. Match known tracks first, never by ID across seats.
        budget = Counter((sp.seat, c) for sp in unabsorbed_synthetic for c in sp.codes)
        observed = {
            (sp.seat, i) for sp in unabsorbed_synthetic for i in sp.observed_ids
        }
        loose = [
            it
            for it in mem.get("items", [])
            if it.get("zone") == "meld" and it.get("pack") is None
        ]
        superseded = set()
        for it in sorted(loose, key=lambda it: (it["seat"], it["id"]) not in observed):
            key = (it["seat"], it["code"])
            if budget[key] > 0:
                budget[key] -= 1
                superseded.add((it["seat"], it["id"], it["code"]))
        out_items = []
        used_ids: set[int] = set()
        for it in mem.get("items", []):
            zone = it.get("zone")
            if zone in ("hand", "river"):
                cp = dict(it)
                out_items.append(cp)
                used_ids.add(cp["id"])
                continue
            pnum = it.get("pack")
            if pnum is not None:
                cp = dict(it)
                cp["pack"] = self._canonical_pack_id(pnum)
                out_items.append(cp)
                used_ids.add(cp["id"])
                continue
            # Ungrouped meld item: suppress if it duplicates an unabsorbed synthetic pack.
            if (it.get("seat"), it.get("id"), it.get("code")) in superseded:
                continue
            cp = dict(it)
            out_items.append(cp)
            used_ids.add(cp["id"])

        for sp in unabsorbed_synthetic:
            for w in sp.witnesses:
                wid = w["id"]
                if wid in used_ids:
                    while True:
                        self.id_serial += 1
                        wid = SYNTHETIC_ID_BASE + self.id_serial
                        if wid not in used_ids:
                            break
                    w["id"] = wid
                used_ids.add(wid)
                out_items.append(dict(w))
            # Keep pack and item identifiers consistent on a tracker collision.
            for group in out_packs:
                if group["pack"] == sp.number:
                    group["ids"] = [t["id"] for t in sp.witnesses]
                    break

        # 3. Updates: suppress deduplicated late native pack_confirmed, remap aliased pack refs,
        # append newly confirmed synthetic pack_confirmed events (never on duplicate frames).
        out_updates = []
        if not is_duplicate:
            for u in mem.get("updates", []):
                kind = u.get("kind")
                upack = u.get("pack")
                if kind == "pack_confirmed" and upack in suppressed_native_confirms:
                    continue
                cu = dict(u)
                if "codes" in u and isinstance(u["codes"], list):
                    cu["codes"] = list(u["codes"])
                if "ids" in u and isinstance(u["ids"], list):
                    cu["ids"] = list(u["ids"])
                if "previous" in u and isinstance(u["previous"], list):
                    cu["previous"] = list(u["previous"])
                if upack is not None and upack in self.native_alias:
                    cu["pack"] = self.native_alias[upack]
                out_updates.append(cu)

            out_updates.extend(converted_upgrades)
            for sp in new_packs:
                out_updates.append(
                    {
                        "pack": sp.number,
                        "seat": sp.seat,
                        "kind": "pack_confirmed",
                        "codes": list(sp.codes),
                        "ids": [w["id"] for w in sp.witnesses],
                        "first_frame": sp.first_frame,
                        "frame": int(row["frame"]),
                        "ms": now,
                        "previous": [],
                        "basis": "meld_evidence",
                    }
                )

        counts = Counter(it["code"] for it in out_items)
        new_mem = dict(mem)
        new_mem["packs"] = out_packs
        new_mem["items"] = out_items
        new_mem["updates"] = out_updates
        new_mem["stale"] = sum(it["ms"] < now for it in out_items)
        new_mem["conflict"] = bool(mem.get("conflict")) or any(
            v > 4 for v in counts.values()
        )
        return new_mem

    def step(self, row: dict[str, Any]) -> dict[str, Any]:
        """Process one causal observation frame without mutating ``row``."""
        now = float(row["t_ms"])
        frame = int(row["frame"])
        segment = row.get("segment")

        # Duplicate frames carry forward persisted packs without advancing evidence.
        if (
            row.get("duplicate")
            and self.last is not None
            and not row.get("reset")
            and segment == self.last[0]
            and 0 <= now - self.last[1] <= MAX_STEP_GAP_MS
            and frame >= self.last[2]
        ):
            new_mem = self._project_memory(row, set(), [], [], is_duplicate=True)
            out = dict(row)
            out["memory"] = new_mem
            out["meldReview"] = [dict(r) for r in self.last_reviews]
            return out

        interrupted = bool(row.get("reset")) or (
            self.last is not None
            and (
                segment != self.last[0]
                or not (0.0 < now - self.last[1] <= MAX_STEP_GAP_MS)
            )
        )
        if interrupted:
            self.reset()
        self.last = (segment, now, frame)

        plane, img2tab, _ = self.registerer.register(
            frame, row.get("tiles", ()), row.get("size")
        )
        ref_frame = plane.get("reference_frame")
        if plane.get("reanchored") or (
            self.plane_ref is not None
            and ref_frame is not None
            and ref_frame != self.plane_ref
        ):
            self._clear_plane_coords()
        if ref_frame is not None:
            self.plane_ref = ref_frame

        plane_trusted = (
            bool(plane.get("valid"))
            and img2tab is not None
            and (
                (
                    plane.get("model") == "homography"
                    and plane.get("inlier_count", 0) >= 4
                )
                or (
                    plane.get("model") == "identity"
                    and plane.get("inlier_count", 0) >= 4
                    and (plane.get("condition_ratio") or 0.0) >= 0.16
                )
            )
            and (plane.get("normalized_error") or 0.0) <= 0.30
        )

        self._prune_windows(now)
        suppressed_native, converted_upgrades = self._sync_native_packs(
            row, plane_trusted, img2tab
        )
        self._record_sources(row, plane_trusted, img2tab)

        packs = self._effective_packs(row)
        # Revealed opponent hands must never be treated as exposed melds.
        exposed_hand = Counter(
            t["seat"]
            for t in row.get("tiles", ())
            if t.get("zone") == "hand"
            and t.get("surface") == "face"
            and t.get("seat") in OPPONENT_SEATS
        )

        # Clear id_reads on tracker relink (old_id).
        for t in row.get("tiles", ()):
            seat = t.get("seat")
            if seat in OPPONENT_SEATS and t.get("old_id") is not None:
                self.id_reads[seat].pop(t["old_id"], None)
                if isinstance(t.get("id"), int):
                    self.id_reads[seat].pop(t["id"], None)

        by_seat_all: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for t in row.get("tiles", ()):
            if _valid_opponent_face(t) and exposed_hand[t["seat"]] < 3:
                if _quad_valid(t.get("quad")) is not None:
                    by_seat_all[t["seat"]].append(t)

        new_packs: list[_SyntheticPack] = []
        reviews: list[dict[str, Any]] = []
        # Maintain running effective items for strict 4-copy checks if multiple seats confirm.
        working_items = self._project_memory(
            row, suppressed_native, converted_upgrades, [], is_duplicate=False
        )["items"]

        for seat in OPPONENT_SEATS:
            if exposed_hand[seat] >= 3:
                continue
            all_tiles = by_seat_all.get(seat, [])

            # 1. Detect 4-tile aligned same-code line (adjacent 4th tile / post-meld kong).
            fourth_codes: set[str] = set()
            four_line = _line_of_four_same_code(all_tiles)
            if four_line is not None:
                fcode = four_line[0]["code"]
                has_kong = any(
                    p["seat"] == seat
                    and len(p["codes"]) == 4
                    and p["codes"][0] == fcode
                    for p in packs
                )
                if not has_kong:
                    fourth_codes.add(fcode)
                    reviews.append(
                        {
                            "kind": "fourth_tile",
                            "seat": seat,
                            "codes": [fcode] * 4,
                            "frame": frame,
                            "ms": now,
                            "first_frame": frame,
                            "ids": sorted(t["id"] for t in four_line),
                            "reason": "fourth_tile_present",
                        }
                    )

            # 2. Separate detections belonging to already-confirmed packs from free detections.
            free_entries: list[
                tuple[
                    dict[str, Any],
                    np.ndarray,
                    np.ndarray,
                    float,
                    tuple[float, float] | None,
                    float | None,
                ]
            ] = []
            for t in all_tiles:
                qv = _quad_valid(t["quad"])
                if qv is None:
                    continue
                q_arr, center_xy, img_area = qv
                txy = (
                    img2tab(float(center_xy[0]), float(center_xy[1]))
                    if plane_trusted
                    else None
                )
                tarea = _project_quad_area(q_arr, img2tab) if plane_trusted else None
                if self._tile_belongs_to_confirmed_pack(seat, t["id"], txy, packs):
                    continue
                free_entries.append((t, q_arr, center_xy, img_area, txy, tarea))

            # Update per-ID read history on free tiles (never on old_id/inferred_link).
            for t, _, _, _, _, _ in free_entries:
                if _qualifying_read(t) or _qualifying_read(t, allow_relaxed_zone=True):
                    self.id_reads[seat][t["id"]].append(
                        (
                            frame,
                            now,
                            t["code"],
                            t.get("state") or "",
                            float(t.get("confidence") or 0.0),
                            float(t.get("zone_score") or 0.0),
                        )
                    )

            # 3. Record trusted-plane single-tile reads for spatial aggregation.
            if plane_trusted:
                for t, _, _, _, txy, tarea in free_entries:
                    if txy is None:
                        continue
                    if _qualifying_read(t):
                        self.point_reads[seat].append(
                            _ReadRecord(
                                frame=frame,
                                ms=now,
                                tid=t["id"],
                                code=t["code"],
                                xy=txy,
                                table_area=tarea,
                                state=t.get("state") or "",
                                conf=float(t.get("confidence") or 0.0),
                                is_distant=bool(t.get("distant_read")),
                                zone_score=float(t.get("zone_score") or 0.0),
                            )
                        )

            # 4. Way A: Simultaneous aligned 3-tile observations on free tiles.
            aligned_triples_this_frame: list[
                list[
                    tuple[
                        dict[str, Any],
                        np.ndarray,
                        np.ndarray,
                        float,
                        tuple[float, float] | None,
                        float | None,
                    ]
                ]
            ] = []
            if 3 <= len(free_entries) <= 12:
                scored_triples = []
                for combo in combinations(free_entries, 3):
                    seq = [c[0] for c in combo]
                    if any((t.get("seat_score") or 0.0) < 0.85 for t in seq):
                        continue
                    if any((t.get("zone_score") or 0.0) < 0.55 for t in seq):
                        continue
                    if max((t.get("zone_score") or 0.0) for t in seq) < 0.80:
                        continue
                    err = alignment(seq)
                    if err is None:
                        continue
                    # Do not split a 4-tile aligned same-code line into a 3-tile triple.
                    seq_ids = {t["id"] for t in seq}
                    seq_codes = {t["code"] for t in seq if t.get("code") in VALID_CODES}
                    if len(seq_codes) == 1:
                        only_code = next(iter(seq_codes))
                        if any(
                            extra["id"] not in seq_ids
                            and extra.get("code") == only_code
                            and alignment(seq + [extra]) is not None
                            for extra in all_tiles
                        ):
                            continue
                    scored_triples.append((err, combo))
                used_tids: set[int] = set()
                for _, combo in sorted(scored_triples, key=lambda x: x[0]):
                    cids = {c[0]["id"] for c in combo}
                    if cids & used_tids:
                        continue
                    used_tids.update(cids)
                    aligned_triples_this_frame.append(list(combo))

            for combo in aligned_triples_this_frame:
                seq = [c[0] for c in combo]
                max_z = max((t.get("zone_score") or 0.0) for t in seq)
                allow_relaxed = max_z >= 0.85 and all(
                    _qualifying_read(t, allow_relaxed_zone=True) for t in seq
                )
                if plane_trusted and all(c[4] is not None for c in combo):
                    pts = [c[4] for c in combo]
                    ordered = _order_three_points(pts)
                    if ordered is not None:
                        order, pitch, _ = ordered
                        ord_pts = [pts[i] for i in order]
                        ord_areas = [combo[i][5] for i in order]
                        g = self._find_or_create_triple(
                            seat,
                            ord_pts,
                            pitch,
                            frame,
                            now,
                            ord_areas,
                            "aligned_triple",
                        )
                        # Match slot orientation against g.slots to attach exact-frame reads.
                        fwd = sum(math.dist(g.slots[i], ord_pts[i]) for i in range(3))
                        rev = sum(
                            math.dist(g.slots[i], ord_pts[2 - i]) for i in range(3)
                        )
                        slot_map = order if fwd <= rev else list(reversed(order))
                        for slot_idx, c_idx in enumerate(slot_map):
                            t, _, _, _, txy, tarea = combo[c_idx]
                            if _qualifying_read(t) or (
                                allow_relaxed
                                and _qualifying_read(t, allow_relaxed_zone=True)
                            ):
                                g.aligned_reads[slot_idx].append(
                                    _ReadRecord(
                                        frame=frame,
                                        ms=now,
                                        tid=t["id"],
                                        code=t["code"],
                                        xy=txy,
                                        table_area=tarea,
                                        state=t.get("state") or "",
                                        conf=float(t.get("confidence") or 0.0),
                                        is_distant=bool(t.get("distant_read")),
                                        zone_score=float(t.get("zone_score") or 0.0),
                                        exact_triple=True,
                                    )
                                )
                        continue
                # Non-plane fallback ONLY for simultaneous clear aligned triples with prior ID corroboration.
                sp = self._try_direct_aligned_fallback(
                    seat, seq, row, packs, working_items, fourth_codes
                )
                if sp is not None:
                    self.synthetic_packs[sp.number] = sp
                    new_packs.append(sp)
                    packs.append(sp.dump_pack())
                    working_items = self._project_memory(
                        row,
                        suppressed_native,
                        converted_upgrades,
                        new_packs,
                        is_duplicate=False,
                    )["items"]

            # 5. Way B: Co-visible adjacent pairs on a trusted homography plane.
            if plane_trusted and 2 <= len(free_entries) <= 10:
                for a, b in combinations(free_entries, 2):
                    ta, qa, ca, aa, xya, _ = a
                    tb, qb, cb, ab, xyb, _ = b
                    if xya is None or xyb is None:
                        continue
                    if not (_qualifying_read(ta) and _qualifying_read(tb)):
                        continue
                    if (ta.get("zone_score") or 0.0) < 0.75 or (
                        tb.get("zone_score") or 0.0
                    ) < 0.75:
                        continue
                    if not _adjacent_pair_image(qa, ca, aa, qb, cb, ab):
                        continue
                    # Only track pairs that can belong to a valid pung or chow.
                    c1, c2 = ta["code"], tb["code"]
                    if c1[0] != c2[0] or abs(int(c1[1]) - int(c2[1])) > 2:
                        continue
                    dp = math.dist(xya, xyb)
                    if dp < 1.0:
                        continue
                    self.pairs[seat].append(
                        _PairRecord(
                            frame=frame,
                            ms=now,
                            ids=(ta["id"], tb["id"]),
                            codes=(c1, c2),
                            xys=(xya, xyb),
                            pitch=dp,
                        )
                    )
                self._detect_split_pairs(seat, frame, now, packs)

            # Track 2-tile readable sightings for incomplete_meld review diagnostics.
            readable_free = [c for c in free_entries if _qualifying_read(c[0])]
            if len(readable_free) == 2:
                ta, qa, ca, aa, _, _ = readable_free[0]
                tb, qb, cb, ab, _, _ = readable_free[1]
                c1, c2 = ta["code"], tb["code"]
                if (
                    c1[0] == c2[0]
                    and abs(int(c1[1]) - int(c2[1])) <= 2
                    and _adjacent_pair_image(qa, ca, aa, qb, cb, ab)
                ):
                    self.two_tile_history[seat].append(
                        {
                            "frame": frame,
                            "ms": now,
                            "codes": sorted([c1, c2]),
                            "ids": sorted([ta["id"], tb["id"]]),
                            "plane_trusted": plane_trusted,
                        }
                    )

            # 6. Evaluate all active 3-slot geometries for this seat.
            remaining_triples: list[_TripleGeometry] = []
            seat_has_review = False
            for g in self.triples[seat]:
                # Skip if this triple now overlaps a newly or natively confirmed pack.
                if any(
                    self._tile_belongs_to_confirmed_pack(seat, -999999, p, packs)
                    for p in g.slots
                ):
                    continue
                confirmed, rev = self._evaluate_triple(
                    g, row, packs, working_items, fourth_codes
                )
                if confirmed is not None:
                    sp = confirmed["pack"]
                    self.synthetic_packs[sp.number] = sp
                    self.confirmed_slots[seat, sp.number] = (list(sp.slots), sp.pitch)
                    new_packs.append(sp)
                    packs.append(sp.dump_pack())
                    working_items = self._project_memory(
                        row,
                        suppressed_native,
                        converted_upgrades,
                        new_packs,
                        is_duplicate=False,
                    )["items"]
                else:
                    remaining_triples.append(g)
                    if rev is not None:
                        reviews.append(rev)
                        seat_has_review = True
            self.triples[seat] = remaining_triples

            # If no 3-slot triple/review was emitted for this seat, report persistent 2-tile evidence.
            if not seat_has_review and not any(sp.seat == seat for sp in new_packs):
                recent_pairs = [
                    h
                    for h in self.two_tile_history[seat]
                    if now - h["ms"] <= REVIEW_WINDOW_MS
                ]
                if (
                    len(recent_pairs) >= 2
                    and recent_pairs[-1]["ms"] - recent_pairs[0]["ms"]
                    >= MIN_CORROB_SPAN_MS
                ):
                    top_codes = Counter(
                        tuple(h["codes"]) for h in recent_pairs
                    ).most_common(1)[0][0]
                    has_same_pung = top_codes[0] == top_codes[1] and any(
                        p["seat"] == seat
                        and p["codes"][0] == top_codes[0]
                        and len(set(p["codes"])) == 1
                        for p in packs
                    )
                    if not has_same_pung:
                        reason = (
                            "missing_third_position"
                            if any(h["plane_trusted"] for h in recent_pairs)
                            else "unstable_plane_anchors"
                        )
                        reviews.append(
                            {
                                "kind": "incomplete_meld",
                                "seat": seat,
                                "codes": list(top_codes),
                                "frame": frame,
                                "ms": now,
                                "first_frame": recent_pairs[0]["frame"],
                                "reason": reason,
                                "frames": [h["frame"] for h in recent_pairs[-6:]],
                            }
                        )

        new_memory = self._project_memory(
            row, suppressed_native, converted_upgrades, new_packs, is_duplicate=False
        )
        self.last_reviews = reviews
        out = dict(row)
        out["memory"] = new_memory
        out["meldReview"] = [dict(r) for r in reviews]
        return out

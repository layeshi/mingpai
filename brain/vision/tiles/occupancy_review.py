"""Causal post-observer occupancy review for hand, river, and meld conflicts.

Operates strictly on the current frame and causal prefix within a continuous
observation segment. Never mutates input rows, never uses future frames, never
invents tile faces, and never deletes records solely from the four-copy cap.
"""

from collections import Counter, defaultdict
import math

VALID_SUITS = ("W", "B", "T")
VALID_RANKS = tuple(str(r) for r in range(1, 10))
VALID_CODES = frozenset(s + r for s in VALID_SUITS for r in VALID_RANKS)

PUBLIC_WINDOW_MS = 30000.0
TRANSFER_WINDOW_MS = 15000.0
CALL_WINDOW_MS = 9500.0
DISCARD_SOURCE_WINDOW_MS = 12000.0
STEP_GAP_LIMIT_MS = 700.0

CALL_UPDATE_KINDS = frozenset(
    (
        "river_to_meld",
        "river_taken",
        "relinked_set",
        "chow_taken",
        "group_arrival",
        "brief_arrival",
    )
)


def _is_valid_code(code):
    return isinstance(code, str) and code in VALID_CODES


def _pattern(codes):
    if len(codes) == 4 and len(set(codes)) == 1 and _is_valid_code(codes[0]):
        return "kong"
    if len(codes) != 3 or not all(_is_valid_code(c) for c in codes):
        return None
    if len(set(codes)) == 1:
        return "pung"
    a, b, c = sorted(codes)
    if a[0] == b[0] == c[0] and int(a[1]) + 1 == int(b[1]) == int(c[1]) - 1:
        return "chow"
    return None


def _fits(code, called):
    return (
        _is_valid_code(code)
        and _is_valid_code(called)
        and code[0] == called[0]
        and abs(int(code[1]) - int(called[1])) <= 2
    )


def _can_form_valid_meld_with(code, counts):
    if not _is_valid_code(code):
        return False
    if counts.get(code, 0) >= 3:
        return True
    suit = code[0]
    rank = int(code[1])
    for start in range(max(1, rank - 2), min(7, rank) + 1):
        if all(counts.get(f"{suit}{r}", 0) >= 1 for r in (start, start + 1, start + 2)):
            return True
    return False


def _item_fingerprint(item):
    return (
        item.get("zone"),
        item.get("seat"),
        item.get("id"),
        item.get("code"),
        item.get("ms"),
        item.get("frame"),
    )


def _clear_hand_face(tile):
    return (
        tile.get("zone") == "hand"
        and tile.get("seat") == 0
        and tile.get("surface") == "face"
        and _is_valid_code(tile.get("code"))
        and tile.get("state") == "clear"
        and not tile.get("border")
        and not tile.get("event_uncertain")
        and not tile.get("region_conflict")
        and (tile.get("confidence") or 0.0) >= 0.95
        and (tile.get("seat_score") or 0.0) >= 0.90
        and (tile.get("zone_score") or 0.0) >= 0.85
    )


def _readable_opponent_meld(tile):
    return (
        tile.get("zone") == "meld"
        and tile.get("seat") in (1, 2, 3)
        and tile.get("surface") == "face"
        and _is_valid_code(tile.get("code"))
        and not tile.get("border")
        and not tile.get("event_uncertain")
        and not tile.get("region_conflict")
        and tile.get("state") not in ("truncated", "carried", "private")
    )


def _valid_quad(quad):
    if not isinstance(quad, (list, tuple)) or len(quad) != 4:
        return None
    pts = []
    for p in quad:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        x, y = float(p[0]), float(p[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        pts.append((x, y))
    return pts


def _signed_area(pts):
    if len(pts) < 3:
        return 0.0
    total = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def _clip_polygon(subject, clip):
    if _signed_area(clip) < 0.0:
        clip = list(reversed(clip))
    if _signed_area(subject) < 0.0:
        subject = list(reversed(subject))

    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9

    def intersect(p1, p2, a, b):
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = a
        x4, y4 = b
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-12:
            return p1
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    output = list(subject)
    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        inp = output
        output = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    return output


def _quad_overlap(q1, q2):
    p1 = _valid_quad(q1)
    p2 = _valid_quad(q2)
    if p1 is None or p2 is None:
        return 0.0, 0.0
    a1 = abs(_signed_area(p1))
    a2 = abs(_signed_area(p2))
    if a1 < 1.0 or a2 < 1.0:
        return 0.0, 0.0
    inter_pts = _clip_polygon(p1, p2)
    inter = abs(_signed_area(inter_pts))
    if inter <= 0.0:
        return 0.0, 0.0
    union = a1 + a2 - inter
    iou = inter / union if union > 0.0 else 0.0
    min_cov = inter / min(a1, a2)
    return iou, min_cov


def _copy_memory_shallow(memory):
    out = dict(memory)
    out["items"] = [dict(t) for t in memory.get("items", ())]
    out["updates"] = [dict(u) for u in memory.get("updates", ())]
    out["packs"] = [dict(p) for p in memory.get("packs", ())]
    if "turn" in memory and isinstance(memory["turn"], dict):
        out["turn"] = dict(memory["turn"])
    return out


class OccupancyReview:
    """Causal post-observer occupancy reviewer for hand, river, and meld counts."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.last_memory = None
        self.last_review = None

        self.discards = {}
        self.river_transfers = {}
        self.hand_transfers = {}
        self.hand_seen_tracks = {}
        self.last_own_discard_ms = -1e12

        self.seat_calls = defaultdict(list)
        self.active_own_call = None
        self.pack_sources = {}
        self.fourth_checked = {}

        self.meld_track_codes = defaultdict(Counter)
        self.meld_track_mem_codes = defaultdict(set)
        self.meld_track_overlaps = defaultdict(lambda: defaultdict(list))

        self.pack_suppressions = {}
        self.call_suppressions = {}
        self.meld_suppressions = {}
        self.handled_packs = set()

        self.prev_own = []
        self.prev_own_meld = Counter()

    def _prune(self, now):
        self.discards = {
            i: d for i, d in self.discards.items() if now - d["ms"] <= PUBLIC_WINDOW_MS
        }
        self.river_transfers = {
            i: tr
            for i, tr in self.river_transfers.items()
            if now - tr["ms"] <= TRANSFER_WINDOW_MS
        }
        self.hand_transfers = {
            i: tr
            for i, tr in self.hand_transfers.items()
            if now - tr["ms"] <= TRANSFER_WINDOW_MS
        }
        self.hand_seen_tracks = {
            i: h
            for i, h in self.hand_seen_tracks.items()
            if now - h["last_ms"] <= PUBLIC_WINDOW_MS
        }
        for seat in list(self.seat_calls):
            kept = [
                c for c in self.seat_calls[seat] if now - c["ms"] <= PUBLIC_WINDOW_MS
            ]
            if kept:
                self.seat_calls[seat] = kept
            else:
                del self.seat_calls[seat]
        self.fourth_checked = {
            k: v
            for k, v in self.fourth_checked.items()
            if now - v["ms"] <= TRANSFER_WINDOW_MS
        }

    def _ingest_evidence(self, row, memory):
        now = row["t_ms"]
        frame = row["frame"]
        self._prune(now)

        # 1. Changes (discards & physical zone transfers)
        for e in row.get("changes", ()):
            kind = e.get("kind")
            if kind == "discard":
                seat = e.get("seat")
                code = e.get("code")
                tid = e.get("id")
                if seat == 0:
                    self.last_own_discard_ms = now
                    self.active_own_call = None
                elif seat in (1, 2, 3) and tid is not None and _is_valid_code(code):
                    self.discards[tid] = {
                        "id": tid,
                        "seat": seat,
                        "code": code,
                        "frame": frame,
                        "ms": now,
                    }
            elif kind == "transfer":
                tid = e.get("id")
                prev = e.get("previous")
                zone = e.get("zone")
                seat = e.get("seat")
                code = e.get("code")
                if tid is None:
                    continue
                if prev == "river" and zone == "meld" and seat in (0, 1, 2, 3):
                    self.river_transfers[tid] = {
                        "id": tid,
                        "seat": seat,
                        "code": code if _is_valid_code(code) else None,
                        "frame": frame,
                        "ms": now,
                    }
                elif prev == "hand" and zone == "meld" and seat == 0:
                    self.hand_transfers[tid] = {
                        "id": tid,
                        "code": code if _is_valid_code(code) else None,
                        "frame": frame,
                        "ms": now,
                    }

        # 2. Native observer updates
        for u in memory.get("updates", ()):
            ukind = u.get("kind")
            if ukind in CALL_UPDATE_KINDS:
                seat = u.get("seat")
                removed = u.get("removed") or {}
                origin = u.get("origin") or {}
                code = u.get("code") or removed.get("code") or origin.get("code")
                src_id = u.get("id")
                if src_id is None:
                    src_id = removed.get("id")
                source_seat = u.get("source")
                if source_seat is None:
                    source_seat = removed.get("seat")
                if source_seat is None:
                    source_seat = origin.get("seat")
                if seat in (0, 1, 2, 3) and _is_valid_code(code):
                    rec = {
                        "kind": ukind,
                        "seat": seat,
                        "code": code,
                        "id": src_id,
                        "source": source_seat,
                        "pack": u.get("pack"),
                        "frame": frame,
                        "ms": now,
                    }
                    self.seat_calls[seat].append(rec)
                    if seat == 0 and ukind == "river_to_meld" and src_id is not None:
                        baseline_meld = Counter(self.prev_own_meld)
                        baseline_meld[code] += 1
                        self.active_own_call = {
                            "kind": ukind,
                            "id": src_id,
                            "code": code,
                            "source": source_seat,
                            "frame": frame,
                            "ms": now,
                            "baseline_meld": baseline_meld,
                            "pre_call_own_codes": Counter(
                                t["code"] for t in self.prev_own
                            ),
                        }
            elif ukind == "fourth_checked" and u.get("pack") is not None:
                obs = u.get("observation") or {}
                self.fourth_checked[u["pack"]] = {
                    "frame": frame,
                    "ms": now,
                    "obs_id": obs.get("id"),
                }

        # 3. Raw visual tiles: seat-0 hand sightings and opponent meld reads & overlaps
        opp_meld_tiles = defaultdict(list)
        for t in row.get("tiles", ()):
            tid = t.get("id")
            if tid is None:
                continue
            if _clear_hand_face(t):
                code = t["code"]
                rec = self.hand_seen_tracks.get(tid)
                if rec is None:
                    self.hand_seen_tracks[tid] = {
                        "id": tid,
                        "codes": {code},
                        "last_code": code,
                        "first_frame": frame,
                        "first_ms": now,
                        "last_frame": frame,
                        "last_ms": now,
                    }
                else:
                    rec["codes"].add(code)
                    rec["last_code"] = code
                    rec["last_frame"] = frame
                    rec["last_ms"] = now
            elif _readable_opponent_meld(t):
                seat = t["seat"]
                code = t["code"]
                self.meld_track_codes[(seat, tid)][code] += 1
                opp_meld_tiles[seat].append(t)

        # Also record native memory opponent meld codes (tracks that were already committed)
        for it in memory.get("items", ()):
            if (
                it.get("zone") == "meld"
                and it.get("seat") in (1, 2, 3)
                and _is_valid_code(it.get("code"))
                and it.get("id") is not None
            ):
                key = (it["seat"], it["id"])
                self.meld_track_mem_codes[key].add(it["code"])
                self.meld_track_codes[key][it["code"]] += 0  # ensure key exists

        # 2D quad overlap between differently-named opponent meld tiles on the same seat
        for seat, tiles in opp_meld_tiles.items():
            n = len(tiles)
            if n < 2:
                continue
            for i in range(n):
                a = tiles[i]
                for j in range(i + 1, n):
                    b = tiles[j]
                    if a["id"] == b["id"] or a["code"] == b["code"]:
                        continue
                    iou, min_cov = _quad_overlap(a.get("quad"), b.get("quad"))
                    if (min_cov >= 0.15 and iou >= 0.06) or min_cov >= 0.22:
                        self.meld_track_overlaps[(seat, a["id"])][a["code"]].append(
                            {
                                "frame": frame,
                                "other_id": b["id"],
                                "other_code": b["code"],
                                "iou": round(iou, 3),
                                "min_cov": round(min_cov, 3),
                            }
                        )
                        self.meld_track_overlaps[(seat, b["id"])][b["code"]].append(
                            {
                                "frame": frame,
                                "other_id": a["id"],
                                "other_code": a["code"],
                                "iou": round(iou, 3),
                                "min_cov": round(min_cov, 3),
                            }
                        )

        # Resolve external sources for newly confirmed seat-0 packs before retiring active call
        for u in memory.get("updates", ()):
            if u.get("kind") == "pack_confirmed" and u.get("seat") == 0:
                src = self._resolve_own_pack_source(row, u, memory)
                if src is not None:
                    self.pack_sources[u["pack"]] = src
                if self.active_own_call is not None:
                    c = self.active_own_call
                    if c["id"] in set(u.get("ids", ())) or c["code"] in u.get(
                        "codes", ()
                    ):
                        self.active_own_call = None

        if self.active_own_call is not None:
            if now - self.active_own_call["ms"] > CALL_WINDOW_MS or memory.get(
                "hand_pending"
            ):
                self.active_own_call = None

    def _is_still_in_river(self, tid, row, memory):
        if any(
            it.get("zone") == "river" and it.get("id") == tid
            for it in memory.get("items", ())
        ):
            return True
        if any(
            t.get("zone") == "river" and t.get("id") == tid
            for t in row.get("tiles", ())
        ):
            return True
        return False

    def _resolve_own_pack_source(self, row, pack_update, memory):
        now = row["t_ms"]
        codes = tuple(pack_update.get("codes", ()))
        ids = set(pack_update.get("ids", ()))
        kind = _pattern(codes)
        if kind not in ("pung", "chow"):
            return None

        candidates = []

        # Route 1: Explicit observer call update for seat 0
        used_source_ids = {
            src["id"]
            for pnum, src in self.pack_sources.items()
            if pnum != pack_update.get("pack")
        }
        for c in self.seat_calls.get(0, ()):
            if (
                now - c["ms"] > CALL_WINDOW_MS
                or c["code"] not in codes
                or c["id"] is None
                or c["id"] in used_source_ids
            ):
                continue
            if c["ms"] < self.last_own_discard_ms < now:
                continue
            if kind == "chow" and c["source"] != 3:
                continue
            if c["source"] not in (1, 2, 3):
                continue
            linked = (
                c.get("pack") == pack_update.get("pack")
                or c["id"] in ids
                or c["kind"] == "river_to_meld"
            )
            if not linked:
                continue
            if self._is_still_in_river(c["id"], row, memory):
                continue
            candidates.append(
                {
                    "code": c["code"],
                    "source_seat": c["source"],
                    "id": c["id"],
                    "call_ms": c["ms"],
                    "call_frame": c["frame"],
                    "basis": c["kind"],
                }
            )

        # Route 2: Direct opponent discard followed by same-ID river->meld transfer to seat 0
        for tid in sorted(ids):
            d = self.discards.get(tid)
            tr = self.river_transfers.get(tid)
            if d is None or tr is None or tid in used_source_ids:
                continue
            if (
                d["seat"] not in (1, 2, 3)
                or d["code"] not in codes
                or tr["seat"] != 0
                or tr["code"] not in (None, d["code"])
                or not (d["ms"] <= tr["ms"] <= now)
                or now - d["ms"] > DISCARD_SOURCE_WINDOW_MS
                or now - tr["ms"] > CALL_WINDOW_MS
            ):
                continue
            if tr["ms"] < self.last_own_discard_ms < now:
                continue
            if kind == "chow" and d["seat"] != 3:
                continue
            if self._is_still_in_river(tid, row, memory):
                continue
            candidates.append(
                {
                    "code": d["code"],
                    "source_seat": d["seat"],
                    "id": tid,
                    "call_ms": tr["ms"],
                    "call_frame": tr["frame"],
                    "discard_frame": d["frame"],
                    "basis": "river_transfer",
                }
            )

        if not candidates:
            return None
        # A direct transfer and a call update can describe one tile. Two
        # different owners or IDs are competing origins, even for equal faces.
        origins = {(c["code"], c["source_seat"], c["id"]) for c in candidates}
        if len(origins) != 1:
            return None
        # Prefer explicit call update over direct transfer if both exist
        candidates.sort(key=lambda c: (c["basis"] == "river_transfer", -c["call_ms"]))
        return candidates[0]

    def _has_hand_origin(self, tid, code, call_ms, meld_frame, now):
        tr = self.hand_transfers.get(tid)
        if (
            tr is not None
            and tr["code"] in (None, code)
            and tr["ms"] >= call_ms - 1000.0
            and now - tr["ms"] <= CALL_WINDOW_MS
        ):
            return True
        seen = self.hand_seen_tracks.get(tid)
        if (
            seen is not None
            and code in seen["codes"]
            and seen["first_frame"] < meld_frame
            and now - seen["last_ms"] <= CALL_WINDOW_MS
        ):
            return True
        return False

    def _select_stale_hand_candidates(
        self, own, need, max_ms, raw_hand_ids, raw_hand_codes, all_raw_ids
    ):
        chosen = []
        for code, count in sorted(need.items()):
            cur_code_items = [t for t in own if t["code"] == code]
            if len(cur_code_items) - count < raw_hand_codes.get(code, 0):
                return None
            pool = [
                t
                for t in cur_code_items
                if t["id"] not in raw_hand_ids and t["ms"] < max_ms
            ]
            if len(pool) < count:
                return None
            pool.sort(
                key=lambda t: (
                    t["id"] in all_raw_ids,
                    self.hand_seen_tracks.get(t["id"], {}).get("last_ms", -1.0),
                    t["ms"],
                    t["id"],
                )
            )
            chosen.extend(pool[:count])
        return chosen

    def _release_stale_suppressions(self, row, memory, orig_items, released):
        orig_fps = {_item_fingerprint(t) for t in orig_items}
        visible_clear_hand = {
            (t["id"], t["code"]) for t in row.get("tiles", ()) if _clear_hand_face(t)
        }
        packs_by_num = {p["pack"]: p for p in memory.get("packs", ())}
        hand_pending = bool(memory.get("hand_pending"))

        # 1. Release pack-based hand suppressions when native observer catches up
        for pnum, sup in list(self.pack_suppressions.items()):
            p = packs_by_num.get(pnum)
            still_present = sup["fingerprints"] & orig_fps
            reappeared_in_hand = any(
                (fp[2], fp[3]) in visible_clear_hand for fp in still_present
            )
            if (
                hand_pending
                or p is None
                or p.get("seat") != 0
                or tuple(p.get("codes", ())) != sup["pack_codes"]
                or not still_present
                or reappeared_in_hand
            ):
                released.append(
                    {
                        "kind": sup["kind"],
                        "pack": pnum,
                        "reason": (
                            "reappeared_in_hand"
                            if reappeared_in_hand
                            else "native_resolved"
                            if not still_present
                            else "pack_or_hand_changed"
                        ),
                        "activatedFrame": sup["activated_frame"],
                    }
                )
                del self.pack_suppressions[pnum]
            else:
                sup["fingerprints"] = still_present

        # 2. Release in-progress call suppressions when native observer catches up or pack confirms
        active_own_meld_ids = {
            t["id"]
            for t in orig_items
            if t.get("zone") == "meld" and t.get("seat") == 0
        }
        for ckey, sup in list(self.call_suppressions.items()):
            still_present = sup["fingerprints"] & orig_fps
            reappeared_in_hand = any(
                (fp[2], fp[3]) in visible_clear_hand for fp in still_present
            )
            call_gone = (
                self.active_own_call is None
                or self.active_own_call["id"] != sup["call_id"]
            )
            meld_gone = not (sup["meld_ids"] <= active_own_meld_ids)
            if (
                hand_pending
                or not still_present
                or reappeared_in_hand
                or call_gone
                or meld_gone
            ):
                released.append(
                    {
                        "kind": "in_progress_call_residue",
                        "callId": sup["call_id"],
                        "code": sup["code"],
                        "reason": (
                            "native_resolved"
                            if not still_present
                            else "call_completed"
                            if call_gone
                            else "reappeared_in_hand"
                            if reappeared_in_hand
                            else "meld_changed"
                        ),
                        "activatedFrame": sup["activated_frame"],
                    }
                )
                del self.call_suppressions[ckey]
            else:
                sup["fingerprints"] = still_present

        # 3. Release opponent overlapping meld suppressions when native flips/clears or conflict resolves
        hand_suppressed_fps = set()
        for sup in self.pack_suppressions.values():
            hand_suppressed_fps.update(sup["fingerprints"])
        for sup in self.call_suppressions.values():
            hand_suppressed_fps.update(sup["fingerprints"])
        items_after_hand = [
            t for t in orig_items if _item_fingerprint(t) not in hand_suppressed_fps
        ]
        counts_after_hand = Counter(t["code"] for t in items_after_hand)
        packs = memory.get("packs", ())
        for mkey, sup in list(self.meld_suppressions.items()):
            seat, tid, code = mkey
            still_unconf = any(
                t.get("zone") == "meld"
                and t.get("seat") == seat
                and t.get("id") == tid
                and t.get("code") == code
                and t.get("pack") is None
                for t in items_after_hand
            )
            seat_has_pack = any(
                p.get("seat") == seat and code in p.get("codes", ()) for p in packs
            )
            if not still_unconf or seat_has_pack or counts_after_hand.get(code, 0) <= 4:
                released.append(
                    {
                        "kind": "projection_overlap_meld",
                        "seat": seat,
                        "id": tid,
                        "code": code,
                        "reason": (
                            "native_resolved"
                            if not still_unconf
                            else "pack_confirmed"
                            if seat_has_pack
                            else "count_within_limit"
                        ),
                        "activatedFrame": sup["activated_frame"],
                    }
                )
                del self.meld_suppressions[mkey]

    def _apply_pack_residue(
        self,
        row,
        memory,
        working_items,
        raw_hand_ids,
        raw_hand_codes,
        all_raw_ids,
        paused,
    ):
        if memory.get("hand_pending"):
            return working_items
        now = row["t_ms"]
        frame = row["frame"]
        packs = memory.get("packs", ())
        own_packs = [p for p in packs if p.get("seat") == 0]
        if not own_packs:
            return working_items
        expected = 14 - 3 * len(own_packs)

        # Check added kong (pack_upgraded 3 -> 4) first on the upgrade frame
        for u in memory.get("updates", ()):
            if u.get("kind") != "pack_upgraded" or u.get("seat") != 0:
                continue
            pnum = u.get("pack")
            codes = tuple(u.get("codes", ()))
            prev_codes = tuple(u.get("previous", ()))
            if (
                len(codes) != 4
                or len(prev_codes) != 3
                or len(set(codes)) != 1
                or (pnum, codes) in self.handled_packs
            ):
                continue
            code = codes[0]
            counts = Counter(t["code"] for t in working_items)
            if counts.get(code, 0) <= 4:
                continue
            has_hand_evidence = pnum in self.fourth_checked or any(
                self._has_hand_origin(tid, code, now - 5000.0, frame, now)
                for tid in u.get("ids", ())
            )
            if not has_hand_evidence:
                paused.append(
                    {"code": code, "pack": pnum, "reason": "unverified_kong_source"}
                )
                continue
            own = [t for t in working_items if t.get("zone") == "hand"]
            if (
                not own
                or max(t["frame"] for t in own) >= frame
                or max(t["ms"] for t in own) >= now
            ):
                continue
            chosen = self._select_stale_hand_candidates(
                own, Counter({code: 1}), now, raw_hand_ids, raw_hand_codes, all_raw_ids
            )
            if chosen is None or len(chosen) != 1:
                paused.append(
                    {"code": code, "pack": pnum, "reason": "ambiguous_kong_hand_copy"}
                )
                continue
            fps = {_item_fingerprint(t) for t in chosen}
            self.pack_suppressions[pnum] = {
                "kind": "added_kong_hand_residue",
                "pack_codes": codes,
                "fingerprints": fps,
                "activated_frame": frame,
                "source": {"basis": "pack_upgraded", "code": code},
            }
            self.handled_packs.add((pnum, codes))
            working_items = [
                t for t in working_items if _item_fingerprint(t) not in fps
            ]

        # Check 3-tile confirmed seat-0 packs with stale pre-call hand residue
        for p in own_packs:
            pnum = p["pack"]
            codes = tuple(p.get("codes", ()))
            kind = _pattern(codes)
            if kind not in ("pung", "chow"):
                continue
            if (pnum, codes) in self.handled_packs or pnum in self.pack_suppressions:
                continue
            own = [t for t in working_items if t.get("zone") == "hand"]
            if not own or len(own) <= expected:
                continue
            if (
                max(t["frame"] for t in own) >= frame
                or max(t["ms"] for t in own) >= p["ms"]
            ):
                continue

            src = self.pack_sources.get(pnum)
            if src is None:
                paused.append(
                    {
                        "pack": pnum,
                        "codes": list(codes),
                        "reason": "unknown_pack_source",
                    }
                )
                continue
            if max(t["ms"] for t in own) > src["call_ms"]:
                continue

            contributed = Counter(codes) - Counter([src["code"]])
            excess_total = len(own) - expected
            if excess_total == 2:
                need = contributed
            elif excess_total == 1:
                p_ids = set(p.get("ids", ()))
                cur_own_ids = {t["id"] for t in own}
                already = Counter(
                    t["code"]
                    for t in self.prev_own
                    if t["id"] in p_ids and t["id"] not in cur_own_ids
                )
                need = contributed - already
                if need.total() != 1:
                    paused.append(
                        {
                            "pack": pnum,
                            "codes": list(codes),
                            "reason": "ambiguous_partial_hand_residue",
                        }
                    )
                    continue
            else:
                paused.append(
                    {
                        "pack": pnum,
                        "codes": list(codes),
                        "reason": "unexpected_hand_excess",
                    }
                )
                continue

            chosen = self._select_stale_hand_candidates(
                own, need, p["ms"], raw_hand_ids, raw_hand_codes, all_raw_ids
            )
            if chosen is None or len(chosen) != need.total():
                paused.append(
                    {
                        "pack": pnum,
                        "codes": list(codes),
                        "reason": "insufficient_stale_hand_evidence",
                    }
                )
                continue
            fps = {_item_fingerprint(t) for t in chosen}
            self.pack_suppressions[pnum] = {
                "kind": f"post_{kind}_hand_residue",
                "pack_codes": codes,
                "fingerprints": fps,
                "activated_frame": frame,
                "source": src,
            }
            self.handled_packs.add((pnum, codes))
            working_items = [
                t for t in working_items if _item_fingerprint(t) not in fps
            ]

        return working_items

    def _apply_in_progress_call_residue(
        self,
        row,
        memory,
        working_items,
        raw_hand_ids,
        raw_hand_codes,
        all_raw_ids,
        paused,
    ):
        call = self.active_own_call
        if call is None or memory.get("hand_pending"):
            return working_items
        now = row["t_ms"]
        frame = row["frame"]
        counts = Counter(t["code"] for t in working_items)
        over_codes = {c for c, n in counts.items() if n > 4}
        if not over_codes:
            return working_items
        if call["ms"] < self.last_own_discard_ms < now:
            return working_items

        own = [t for t in working_items if t.get("zone") == "hand"]
        if not own or not any(t["ms"] < call["ms"] for t in own):
            return working_items

        own_meld = [
            t
            for t in working_items
            if t.get("zone") == "meld" and t.get("seat") == 0 and t.get("pack") is None
        ]
        # Require the external called tile itself to be present in seat 0's meld
        if not any(t["id"] == call["id"] for t in own_meld):
            return working_items

        on_table_own = Counter(
            t["code"]
            for t in working_items
            if t.get("zone") == "meld" and t.get("seat") == 0
        )

        for code in sorted(over_codes):
            if not _fits(code, call["code"]):
                continue
            ckey = (call["id"], code)
            if ckey in self.call_suppressions:
                continue
            arrivals = [
                t
                for t in own_meld
                if t["code"] == code
                and t["id"] != call["id"]
                and t["ms"] >= call["ms"]
                and self._has_hand_origin(t["id"], code, call["ms"], t["frame"], now)
            ]
            increase = max(0, on_table_own[code] - call["baseline_meld"].get(code, 0))
            provable_moved = min(len(arrivals), increase)
            if provable_moved <= 0:
                paused.append(
                    {
                        "code": code,
                        "callId": call["id"],
                        "reason": "unproven_hand_origin_in_call",
                    }
                )
                continue
            cur_own_c = sum(1 for t in own if t["code"] == code)
            pre_own_c = call["pre_call_own_codes"].get(code, 0)
            excess = min(provable_moved, cur_own_c + provable_moved - pre_own_c)
            if excess <= 0:
                continue
            chosen = self._select_stale_hand_candidates(
                own,
                Counter({code: excess}),
                call["ms"],
                raw_hand_ids,
                raw_hand_codes,
                all_raw_ids,
            )
            if chosen is None or len(chosen) != excess:
                paused.append(
                    {
                        "code": code,
                        "callId": call["id"],
                        "reason": "ambiguous_in_progress_hand_copy",
                    }
                )
                continue
            fps = {_item_fingerprint(t) for t in chosen}
            self.call_suppressions[ckey] = {
                "call_id": call["id"],
                "code": code,
                "fingerprints": fps,
                "meld_ids": {t["id"] for t in arrivals},
                "activated_frame": frame,
            }
            working_items = [
                t for t in working_items if _item_fingerprint(t) not in fps
            ]
            own = [t for t in working_items if t.get("zone") == "hand"]

        return working_items

    def _apply_projection_overlap_meld(self, row, memory, working_items, paused):
        frame = row["frame"]
        counts = Counter(t["code"] for t in working_items)
        over_codes = {c for c, n in counts.items() if n > 4}
        if not over_codes:
            return working_items

        packs = memory.get("packs", ())
        unconf_by_seat = defaultdict(list)
        for it in working_items:
            if (
                it.get("zone") == "meld"
                and it.get("seat") in (1, 2, 3)
                and it.get("pack") is None
            ):
                unconf_by_seat[it["seat"]].append(it)

        to_remove = set()
        for code in sorted(over_codes):
            disputed_items = []
            for it in working_items:
                if (
                    it.get("code") != code
                    or it.get("zone") != "meld"
                    or it.get("seat") not in (1, 2, 3)
                    or it.get("pack") is not None
                ):
                    continue
                seat = it["seat"]
                tid = it["id"]
                # Protect seats with a confirmed pack or confirmed call for this code/track
                if any(
                    p.get("seat") == seat and code in p.get("codes", ()) for p in packs
                ):
                    continue
                if any(
                    c["code"] == code or c["id"] == tid
                    for c in self.seat_calls.get(seat, ())
                ):
                    continue
                seat_items = unconf_by_seat.get(seat, ())
                seat_counts = Counter(x["code"] for x in seat_items)
                if _can_form_valid_meld_with(code, seat_counts):
                    continue

                # Signal A: Track itself has conflicting code readings matching a peer on this seat
                tkey = (seat, tid)
                alt_codes = {
                    c for c in self.meld_track_codes.get(tkey, {}) if c != code
                } | {c for c in self.meld_track_mem_codes.get(tkey, set()) if c != code}
                if not alt_codes:
                    continue
                peer_codes = {
                    x["code"] for x in seat_items if x["id"] != tid and x.get("code")
                }
                seat_pack_ids = {
                    pid
                    for p in packs
                    if p.get("seat") == seat
                    for pid in p.get("ids", ())
                }
                # Include other unconfirmed tracks seen on this seat's meld
                for (s2, tid2), code_cnt in self.meld_track_codes.items():
                    if s2 == seat and tid2 != tid and tid2 not in seat_pack_ids:
                        peer_codes.update(code_cnt.keys())
                matched_alts = alt_codes & peer_codes
                if not matched_alts:
                    continue

                # Signal B: Track has observed 2D quad projection overlap with a differently-coded neighbor
                overlaps = [
                    ov
                    for ov in self.meld_track_overlaps.get(tkey, {}).get(code, ())
                    if ov["other_code"] in matched_alts
                ]
                if not overlaps:
                    continue

                disputed_items.append((it, sorted(matched_alts), overlaps))

            if not disputed_items:
                paused.append({"code": code, "reason": "unproven_over_occupancy"})
                continue

            for it, alts, overlaps in disputed_items:
                mkey = (it["seat"], it["id"], code)
                self.meld_suppressions[mkey] = {
                    "seat": it["seat"],
                    "id": it["id"],
                    "code": code,
                    "alt_codes": alts,
                    "overlap_count": len(overlaps),
                    "max_min_cov": max(ov["min_cov"] for ov in overlaps),
                    "max_iou": max(ov["iou"] for ov in overlaps),
                    "activated_frame": frame,
                }
                to_remove.add(_item_fingerprint(it))

        if to_remove:
            working_items = [
                t for t in working_items if _item_fingerprint(t) not in to_remove
            ]
        return working_items

    def _recompute_turn(self, row, memory, orig_items, working_items, conflict_after):
        orig_turn = memory.get("turn") or {"state": "observing"}
        new_turn = dict(orig_turn)
        if conflict_after:
            new_turn["state"] = "conflict"
            new_turn.pop("frame", None)
            new_turn.pop("ms", None)
            return new_turn

        orig_state = orig_turn.get("state")
        now = row["t_ms"]
        frame = row["frame"]
        orig_own = [t for t in orig_items if t.get("zone") == "hand"]
        new_own = [t for t in working_items if t.get("zone") == "hand"]
        own_modified = [t["id"] for t in new_own] != [t["id"] for t in orig_own]
        size = 14 - 3 * sum(1 for p in memory.get("packs", ()) if p.get("seat") == 0)
        plays = any(e.get("kind") == "discard" for e in row.get("changes", ()))

        if orig_state == "conflict":
            if (
                not own_modified
                and not memory.get("hand_pending")
                and not plays
                and len(new_own) == size
                and new_own
                and all(t["ms"] == now and t["frame"] == frame for t in new_own)
            ):
                new_turn["state"] = "ready"
                new_turn["frame"] = frame
                new_turn["ms"] = now
            elif len(new_own) == size:
                new_turn["state"] = "stale"
                new_turn.pop("frame", None)
                new_turn.pop("ms", None)
            else:
                new_turn["state"] = "observing"
                new_turn.pop("frame", None)
                new_turn.pop("ms", None)
        elif own_modified:
            new_turn["state"] = "stale" if len(new_own) == size else "observing"
            new_turn.pop("frame", None)
            new_turn.pop("ms", None)
        return new_turn

    def step(self, row):
        now = row["t_ms"]
        frame = row["frame"]
        segment = row.get("segment")

        # Duplicate frame handling: return cached reviewed memory without double action
        if (
            row.get("duplicate")
            and self.last is not None
            and self.last_memory is not None
            and not row.get("reset")
            and self.last[0] == segment
            and 0 <= now - self.last[1] <= STEP_GAP_LIMIT_MS
            and frame >= self.last[2]
        ):
            mem = _copy_memory_shallow(self.last_memory)
            mem["updates"] = []
            review = dict(
                self.last_review,
                frame=frame,
                ms=now,
                duplicate=True,
                released=[],
            )
            return dict(row, memory=mem, occupancyReview=review)

        # Reset on explicit reset, segment change, non-monotonic timestamp, or gap > 700ms
        if row.get("reset") or (
            self.last is not None
            and (
                self.last[0] != segment
                or not (0.0 < now - self.last[1] <= STEP_GAP_LIMIT_MS)
            )
        ):
            self.reset()

        self.last = (segment, now, frame)
        memory = row["memory"]
        orig_items = list(memory.get("items", ()))
        counts_before = Counter(t["code"] for t in orig_items)
        conflicts_before = {c: n for c, n in counts_before.items() if n > 4}

        self._ingest_evidence(row, memory)

        released = []
        paused = []
        self._release_stale_suppressions(row, memory, orig_items, released)

        # Apply currently active suppressions
        active_hand_fps = set()
        for sup in self.pack_suppressions.values():
            active_hand_fps.update(sup["fingerprints"])
        for sup in self.call_suppressions.values():
            active_hand_fps.update(sup["fingerprints"])
        active_meld_keys = set(self.meld_suppressions.keys())

        working_items = [
            t
            for t in orig_items
            if _item_fingerprint(t) not in active_hand_fps
            and not (
                t.get("zone") == "meld"
                and t.get("pack") is None
                and (t.get("seat"), t.get("id"), t.get("code")) in active_meld_keys
            )
        ]

        raw_tiles = row.get("tiles", ())
        all_raw_ids = {t.get("id") for t in raw_tiles if t.get("id") is not None}
        raw_hand_ids = {
            t.get("id")
            for t in raw_tiles
            if t.get("zone") == "hand"
            and t.get("seat") == 0
            and t.get("id") is not None
        }
        raw_hand_codes = Counter(t["code"] for t in raw_tiles if _clear_hand_face(t))

        # Evaluate new causal occupancy corrections
        working_items = self._apply_pack_residue(
            row,
            memory,
            working_items,
            raw_hand_ids,
            raw_hand_codes,
            all_raw_ids,
            paused,
        )
        working_items = self._apply_in_progress_call_residue(
            row,
            memory,
            working_items,
            raw_hand_ids,
            raw_hand_codes,
            all_raw_ids,
            paused,
        )
        working_items = self._apply_projection_overlap_meld(
            row, memory, working_items, paused
        )

        # Record removed items with exact attribution
        kept_fps = {_item_fingerprint(t) for t in working_items}
        removed = []
        for t in orig_items:
            fp = _item_fingerprint(t)
            if fp in kept_fps:
                continue
            reason = "active_suppression"
            for pnum, sup in self.pack_suppressions.items():
                if fp in sup["fingerprints"]:
                    reason = sup["kind"]
                    break
            else:
                for sup in self.call_suppressions.values():
                    if fp in sup["fingerprints"]:
                        reason = "in_progress_call_residue"
                        break
                else:
                    if (
                        t.get("seat"),
                        t.get("id"),
                        t.get("code"),
                    ) in self.meld_suppressions:
                        reason = "projection_overlap_meld"
            removed.append(
                {
                    "id": t["id"],
                    "code": t["code"],
                    "zone": t["zone"],
                    "seat": t["seat"],
                    "frame": t["frame"],
                    "ms": t["ms"],
                    "reason": reason,
                }
            )

        counts_after = Counter(t["code"] for t in working_items)
        conflicts_after = {c: n for c, n in counts_after.items() if n > 4}
        conflict_after = bool(conflicts_after)

        changed = len(working_items) != len(orig_items) or any(
            _item_fingerprint(a) != _item_fingerprint(b)
            for a, b in zip(working_items, orig_items)
        )

        if not changed:
            new_memory = _copy_memory_shallow(memory)
        else:
            new_turn = self._recompute_turn(
                row, memory, orig_items, working_items, conflict_after
            )
            new_memory = _copy_memory_shallow(memory)
            new_memory["items"] = [dict(t) for t in working_items]
            new_memory["conflict"] = conflict_after
            new_memory["stale"] = sum(t["ms"] < now for t in working_items)
            new_memory["turn"] = new_turn

        # Update previous-frame snapshots strictly from current reviewed state
        self.prev_own = [dict(t) for t in working_items if t.get("zone") == "hand"]
        self.prev_own_meld = Counter(
            t["code"]
            for t in working_items
            if t.get("zone") == "meld" and t.get("seat") == 0
        )

        review = {
            "frame": frame,
            "ms": now,
            "conflictsBefore": conflicts_before,
            "conflictsAfter": conflicts_after,
            "changed": changed,
            "removed": removed,
            "released": released,
            "pausedReasons": paused,
            "activeCount": (
                len(self.pack_suppressions)
                + len(self.call_suppressions)
                + len(self.meld_suppressions)
            ),
            "duplicate": False,
        }

        self.last_memory = new_memory
        self.last_review = review
        return dict(row, memory=new_memory, occupancyReview=review)

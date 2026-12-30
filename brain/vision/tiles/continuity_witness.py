"""V23.1. Prefix-only witnesses, independent of the downstream revision consumer.

step(row, image, ledger) takes the current detector row, BGR frame and a
snapshot of the public book at exactly that frame. Neither verifier opens
files. The last section is a separate replay and post-hoc scoring harness.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HOME = Path(__file__).resolve().parent
if __package__:
    from . import event_decode as decode
    from . import public_rules as rules
    from . import table_witness as table
else:
    import event_decode as decode
    import public_rules as rules
    import table_witness as table

PUBLIC = ("river", "meld")
TRACKER = table.TablePlaneTracker()
SLOT = table.SlotOccupancyWitness()


def boundary(last, row, book):
    f, ms, seg = row["frame"], row["t_ms"], row["segment"]
    if last and (last[0] >= f or last[1] >= ms):
        raise ValueError("out of order")
    if book.get("frame", f) != f or any(e["frame"] > f or e["ms"] > ms for e in book["actions"]):
        raise ValueError("non-current ledger")
    if any(
        row.get(k)
        for k in ("manual", "edits", "revisions", "hand_candidate", "visual_confirmation")
    ) or any(
        t.get("frame", f) > f
        or t.get("ms", ms) > ms
        or any(i > f for i in t.get("read_frames", []))
        for t in row["tiles"] + row["memory"]["items"] + row["memory"]["packs"]
    ):
        raise ValueError("future or edited input")
    return not last or row["reset"] or last[2] != seg or last[0] + 1 != f or ms - last[1] > 450


def stamp(row):
    return row["frame"], row["t_ms"], row["segment"]


def plays(book):
    return [e for e in book["actions"] if e["type"] == "play"]


def legal(e):
    return (
        e["seat"] in rules.SEATS
        and len(e["codes"]) == 1
        and e["codes"][0] in rules.FACES
        and not e.get("pending")
        and not e.get("taken")
    )


def endpoint(e):
    return {"key": e["key"], "frame": e["frame"], "seat": e["seat"], "code": e["codes"][0]}


def standing(row, seat):
    return [
        t
        for t in row["tiles"]
        if t["zone"] == "hand"
        and t["seat"] == seat
        and not t["border"]
        and t["surface"] == ("back" if seat else "face")
        and t["score"] >= 0.50
        and t["zone_score"] >= 0.65
        and not t.get("inferred_link")
        and t["state"] != "moving"
    ]


def inset(hsv):
    """Circular insert as seen on an empty table (no river anchors yet)."""
    h, w = hsv.shape[:2]
    copper = cv2.inRange(hsv, (0, 10, 10), (27, 255, 144))
    found = []
    for c in cv2.findContours(copper, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(c)
        if len(c) < 5 or not 0.003 * w * w < area < 0.016 * w * w:
            continue
        (x, y), (a, b), angle = cv2.fitEllipse(c)
        if (
            0.09 * w < b < 0.17 * w
            and 0.39 < a / b < 0.82
            and 55 < angle < 125
            and 0.69 < area / (a * b) < 0.86
            and 0.2 * w < x < 0.8 * w
            and 0.14 * h < y < 0.86 * h
        ):
            found.append((x, y, a, b, angle))
    return found[0] if len(found) == 1 else None


def center(image, patches=()):
    """Rectify the four landing sectors. Never count the metal inset as felt.

    Mask only accounted faces. Even a small connected residual can be an
    old tile on an otherwise very green table.
    """
    palette = table.felt_palette(image)
    if not palette:
        return
    hsv = cv2.cvtColor(image[::2, ::2], cv2.COLOR_BGR2HSV)
    hub = inset(hsv)
    if not hub:
        return
    x, y, a, b, angle = hub
    theta = math.radians(angle - 90)
    co, si = math.cos(theta), math.sin(theta)
    v, u = np.mgrid[-80:81, -80:81].astype(np.float32) / 32
    X = x + (b * u * co - a * v * si) / 2
    Y = y + (b * u * si + a * v * co) / 2
    radius = np.hypot(u, v)
    mask = (radius > 1.09) & (radius <= 2.45)
    if (
        X[mask].min() < 1
        or Y[mask].min() < 1
        or X[mask].max() >= hsv.shape[1] - 1
        or Y[mask].max() >= hsv.shape[0] - 1
    ):
        return
    known = np.zeros(hsv.shape[:2], np.uint8)
    for q in patches:
        p = np.asarray(q) / 2
        cv2.fillConvexPoly(known, np.rint(p).astype(np.int32), 1)
        cv2.fillConvexPoly(known, np.rint(p + (0, a * 0.28)).astype(np.int32), 1)
    if patches:
        known = cv2.dilate(known, np.ones((7, 7), np.uint8))
        mask &= cv2.remap(known, X, Y, cv2.INTER_NEAREST) == 0
    chart = cv2.remap(hsv, X, Y, cv2.INTER_NEAREST)
    hue, sat, val = palette
    cloth = (
        cv2.inRange(
            chart,
            (hue - 9, max(50, sat - 56), int(0.66 * val)),
            (hue + 9, sat + 60, int(1.32 * val)),
        )
        > 0
    )
    sectors = []
    for region in (v >= abs(u), u > abs(v), -v >= abs(u), -u > abs(v)):
        pixels = cloth[region & mask]
        if pixels.size < 900:
            return
        sectors.append(round(float(pixels.mean()), 4))
    residual = (mask & ~cloth).astype(np.uint8)
    blocks = cv2.connectedComponentsWithStats(residual)[2][1:, -1]
    return {
        "center_empty": round(float(cloth[mask].mean()), 4),
        "sectors": sectors,
        "largest_block": int(max(blocks, default=0)),
        "hub": [round(z * 2, 2) for z in (x, y, a, b)],
    }


def clean(sample):
    return (
        sample
        and sample["center_empty"] >= 0.982
        and min(sample["sectors"]) >= 0.94
        and sample["largest_block"] < 75
    )


def landing_face(t, image, check):
    q = np.float32(t["quad"])
    p = q.mean(0)
    x, y, minor, major = check["hub"]
    radius = np.linalg.norm((p - (x, y)) / (major / 2, minor / 2))
    if not 0.75 < radius < 3.0 or not cv2.isContourConvex(q):
        return False
    # Only the interior of the observed face, without the white side wall.
    uv = np.mgrid[-0.32:0.33:0.06, -0.32:0.33:0.06].reshape(2, -1).T
    samples = np.rint(p + uv @ (q[[1, 3]] - q[0])).astype(int)
    h, w = image.shape[:2]
    if samples.min() < 0 or np.any(samples >= [w, h]):
        return False
    pixels = image[samples[:, 1], samples[:, 0]]
    hsv = cv2.cvtColor(pixels[None], cv2.COLOR_BGR2HSV)[0]
    return ((hsv[:, 1] < 94) & (hsv[:, 2] > 146)).mean() > 0.45


class OpeningWitness:
    """One attempt per segment. A public observation poisons all later windows."""

    def __init__(self):
        self.last = None
        self.results = []

    def reject(self, reason):
        self.result.update(status="rejected", reason=reason)

    def step(self, row, image, book):
        f, ms, seg = stamp(row)
        if boundary(self.last, row, book):
            self.window = deque(maxlen=3)
            self.proof = self.recheck = None
            self.arrival = None
            self.last_read = None
            self.wall_points = {}
            self.result = {
                "segment": seg,
                "start": f,
                "status": "unknown",
                "reason": "no_confirmed_first_play",
            }
            self.results.append(self.result)
        self.last = stamp(row)
        if self.result["status"] != "unknown":
            return
        mem = row["memory"]
        tiles = row["tiles"]
        river = [t for t in tiles if t["zone"] == "river"]
        meld = [t for t in tiles if t["zone"] == "meld"]
        public = [t for t in mem["items"] if t["zone"] in PUBLIC]
        if (
            mem["packs"]
            or any(t["zone"] == "meld" for t in public)
            or any(u.get("zone") == "meld" or u.get("previous") in PUBLIC for u in row["changes"])
            or any(t["code"] or t["state"] == "clear" for t in meld)
            or len(meld) >= 2
            or any(e["type"] != "play" for e in book["actions"])
            or any(
                u["kind"] in ("river_to_meld", "pack_confirmed", "pack_upgraded")
                for u in mem["updates"]
            )
        ):
            return self.reject("meld_or_transfer_signal")
        if len(river) > 1 or len(public) > 1 or len(plays(book)) > 1:
            return self.reject("multiple_public_tiles")
        if self.arrival is None and (river or public or book["actions"]):
            if (
                not self.proof
                or not self.recheck
                or ms - self.proof[-1]["ms"] > 6000
                or ms - self.recheck["ms"] > 1000
                or not river
            ):
                return self.reject("no_recent_empty_table")
            self.arrival = f
        if self.arrival is None:
            walls = [
                t
                for t in tiles
                if t["zone"] == "wall"
                and t["surface"] == "back"
                and not t["border"]
                and t["score"] >= 0.6
            ]
            hands = [rack_size(row, image, i) for i in rules.SEATS]
            sample = center(image) if self.proof or len(walls) >= 20 else None
            if clean(sample) and not meld:
                self.recheck = dict(frame=f, ms=ms, **sample)
                self.wall_points = {t["id"]: np.mean(t["quad"], 0) for t in walls}
            elif self.proof:
                # A pan can clip the inset. Its disappearance with a
                # stationary wall is an occlusion, not an empty frame.
                shifts = [
                    math.dist(np.mean(t["quad"], 0), self.wall_points[t["id"]])
                    for t in walls
                    if t["id"] in self.wall_points
                ]
                if (
                    table.felt_palette(image) is None
                    or sample
                    and sample["center_empty"] < 0.80
                    or not sample
                    and len(shifts) >= 5
                    and np.median(shifts) < 0.04 * image.shape[1]
                ):
                    self.proof = None
            if meld or mem["conflict"] or len(walls) < 20 or sum(n >= 10 for n in hands) < 3:
                self.window.clear()
                return
            if not clean(sample):
                self.window.clear()
                return
            view = table.observe(row, image)
            support = 0
            if self.window:
                reg = TRACKER.register(self.window[-1][1], view, "background")
                if not reg.registration_valid:
                    self.window.clear()
                else:
                    support = reg.support
            self.window.append(
                (
                    dict(
                        frame=f,
                        ms=ms,
                        river=0,
                        meld=0,
                        wall_count=len(walls),
                        standing=hands,
                        registration_support=support,
                        **sample,
                    ),
                    view,
                )
            )
            if len(self.window) == 3 and max(x["wall_count"] for x, _ in self.window) >= 24:
                self.proof = [x for x, _ in self.window]
            return

        # In flight the track can change ID as the fingers uncover the face.
        # A second location is never folded into the first landing.
        if f - self.arrival > 8:
            return self.reject("unconfirmed_landing")
        if river:
            t = river[0]
            if self.last_read:
                old, when = self.last_read
                if t["id"] != old["id"]:
                    p, q = np.float32(t["quad"]), np.float32(old["quad"])
                    if (
                        when + 1 != f
                        or old["seat"] != t["seat"]
                        or math.dist(p.mean(0), q.mean(0)) > 0.65 * math.sqrt(cv2.contourArea(q))
                    ):
                        return self.reject("different_landing")
            self.last_read = t, f
        if not book["actions"] or not river or not public:
            return
        e = book["actions"][0]
        if (
            not legal(e)
            or e["frame"] < self.arrival
            or mem["conflict"]
            or book["pending"]
            or expected(book) != inventory(public)
        ):
            return self.reject("first_play_disputed")
        t = river[0]
        if not all(
            (z["id"], z["seat"], z["code"]) == (e["id"], e["seat"], e["codes"][0])
            for z in (t, public[0])
        ):
            return self.reject("first_play_mismatch")
        if (
            t["state"] != "clear"
            or t.get("inferred_link")
            or t.get("pending_landing")
            or t.get("event_uncertain")
            or t.get("region_conflict")
            or t.get("border")
            or (t.get("confidence") or 0) < 0.95
        ):
            return
        check = center(image, [t["quad"]])
        if not clean(check) or not landing_face(t, image, check):
            return
        rev = decode.revision(
            "opening_verified",
            e,
            row,
            {"first": endpoint(e), "segment_start": self.result["start"]},
            [],
            {
                "frames": [x["frame"] for x in self.proof],
                "empty_table": self.proof,
                "last_clean": self.recheck,
                "first_sighting": self.arrival,
                "single_landing": check,
            },
        )
        self.result.update(status="verified", reason="single_first_play", revision=rev)
        return rev


def inventory(items):
    return Counter((t["zone"], t["seat"], t["code"]) for t in items if t["zone"] in PUBLIC)


def expected(book):
    return Counter(
        (zone, seat, code)
        for zone, rows in (("river", book["rivers"]), ("meld", book["melds"]))
        for seat, cells in enumerate(rows)
        for cell in cells
        for code in ([cell] if zone == "river" else cell)
    )


def counts(book):
    return [len(z) for z in book["rivers"]]


def cross_zone(row):
    m = row["memory"]
    return (
        m["conflict"]
        or any(p.get("disputed") for p in m["packs"])
        or any(
            u["kind"] not in ("discard", "hand_confirmed", "river_seat_kept")
            for u in row["changes"] + m["updates"]
        )
    )


def rack_size(row, image, seat):
    tiles = standing(row, seat)
    if not tiles:
        return 0
    x, y = np.rint([np.mean(t["quad"], 0) for t in tiles]).astype(int).T
    if x.min() < 0 or y.min() < 0 or x.max() >= image.shape[1] or y.max() >= image.shape[0]:
        return 0
    h, s, v = cv2.cvtColor(image[y, x][None], cv2.COLOR_BGR2HSV)[0].T
    if seat:
        return int(((h > 45) & (h < 130) & (s > 150) & (v > 28) & (v < 190)).sum())
    return len(tiles) if np.median(v) > 85 and np.median(s) < 105 else 0


def empty_meld_area(row, image, seat, palette):
    """Test the table beside the rack at its local projected pitch.

    The first set lies to the player's left. Move from the standing
    backs down to the felt plane. A cropped footprint supplies no vote.
    """
    tiles = standing(row, seat)
    if len(tiles) < 12:
        return
    p = np.array([np.mean(t["quad"], 0) for t in tiles])
    p = p[p[:, seat % 2].argsort()]
    if seat in (0, 3):
        p = p[::-1]
    along = (p[-1] - p[-6]) / 5
    pitch = np.linalg.norm(along)
    if pitch < 7:
        return
    across = np.array([-along[1], along[0]])
    u, v = np.mgrid[1.05:3.2:0.1, -0.53:0.53:0.06]
    xy = p[-1] + (0, 0.75 * pitch) + u[..., None] * along + v[..., None] * across
    xy = np.rint(xy).astype(int)
    if xy.min() < 0 or np.any(xy >= image.shape[1::-1]):
        return
    hsv = cv2.cvtColor(image[xy[..., 1], xy[..., 0]], cv2.COLOR_BGR2HSV)
    hue, sat, val = palette
    felt = cv2.inRange(
        hsv, (hue - 9, max(50, sat - 55), int(0.65 * val)), (hue + 9, sat + 55, int(1.35 * val))
    )
    return round(float(felt.mean() / 255), 4)


def top_strip(image, hand, reg):
    """A low camera cut may expose just the white tops of our standing row.

    Test every projected centre AND every intervening seam. Also require
    exposed cloth in the adjacent near meld area. Never extend an old hand
    count merely because it was retained by memory.
    """
    if not reg.registration_valid or len(hand) != 13:
        return
    xy = table.project(reg.H, [np.mean(t["quad"], 0) for t in hand])
    xy = xy[xy[:, 0].argsort()]
    pitch = np.diff(xy[:, 0])
    w = float(np.median(pitch))
    if w < 12 or min(pitch) < 0.8 * w or max(pitch) > 1.2 * w:
        return
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 150), (180, 90, 245))
    h, width = white.shape
    tops = []
    for x, y in xy:
        l, r = round(x - 0.18 * w), round(x + 0.18 * w)
        u, d = round(y - 1.45 * w), min(h, round(y - 0.23 * w))
        if l < 0 or r >= width or u < 0 or d <= u:
            return
        hits = np.flatnonzero(white[u:d, l:r].mean(1) > 222)
        runs = np.flatnonzero(hits[4:] - hits[:-4] == 4)
        if not len(runs):
            return
        tops.append(int(u + hits[runs[0]]))
    line = np.polyval(np.polyfit(xy[:, 0], tops, 1), xy[:, 0])
    if np.max(np.abs(line - tops)) > 0.12 * w:
        return
    seams = []
    for i, (x, _) in enumerate((xy[1:] + xy[:-1]) / 2):
        y = round((tops[i] + tops[i + 1]) / 2)
        band = hsv[y + 2 : y + 5, round(x - 0.19 * w) : round(x + 0.19 * w), 2]
        if band.shape[0] < 3 or band.mean(0).min() > 175:
            return
        seams.append(int(band.mean(0).argmin() + round(x - 0.19 * w)))
    if min(np.diff(seams)) < 0.78 * w or max(np.diff(seams)) > 1.22 * w:
        return
    x, y = xy[0, 0], tops[0]
    left = round(x - 3.6 * w)
    if left < 0 or y < 1.3 * w:
        return
    hue, sat, val = table.felt_palette(image)
    strip = hsv[round(y - 1.3 * w) : y, left : round(x - 0.65 * w)]
    felt = cv2.inRange(
        strip, (hue - 9, max(50, sat - 55), int(0.65 * val)), (hue + 9, sat + 55, int(1.35 * val))
    )
    if felt.mean() > 235:
        return {"tops": tops, "seams": seams, "meld_felt": round(float(felt.mean() / 255), 4)}


def check_order(a, b, book):
    if rules.rotation(a["seat"], b["seat"], book["active"]).status != "pass":
        return "rotation"
    if not legal(a) or not legal(b):
        return "unconfirmed_play"
    if any(
        e["type"] != "play" and (e.get("pending") or e["frame"] >= a["frame"])
        for e in book["actions"]
    ):
        return "set_or_kong"
    if not any(
        g["start"] == a["frame"]
        and g["frame"] == b["frame"]
        and g["reason"] == "弃牌间隔较长，核对是否漏记吃碰杠"
        for g in book["gaps"]
    ):
        return "no_interval_warning"


class GapProbe:
    """Recheck a bounded prefix at B, then wait for positive post-B evidence."""

    def __init__(self, a, b, start):
        self.a, self.b = a, b
        row, image, self.book = start
        self.anchor = table.observe(row, image)
        self.start_image = image
        self.vacant = None
        self.before = expected(self.book)
        self.after = self.before + Counter({("river", b["seat"], b["codes"][0]): 1})
        self.origin = self.anchor.patches.get(a["id"])
        self.hand = standing(row, 0)
        self.history = []
        self.slots = {}
        self.blind_ms = 0
        self.last_full = row["t_ms"]
        self.known = {
            t["id"]: (t["zone"], t["seat"], t["code"])
            for t in row["memory"]["items"]
            if t["zone"] in PUBLIC
        }
        self.known[b["id"]] = ("river", b["seat"], b["codes"][0])
        self.regions = [[], []]
        self.flanks = [{}, {}]
        self.pre, self.post = [], []
        self.uncertain = Counter()
        self.strip = None

    def inspect(self, row, image, book):
        a, b, origin = self.a, self.b, self.origin
        f, ms, _ = stamp(row)
        start = f == a["frame"]
        if (
            not origin
            or not origin.grounded
            or not origin.direct
            or (origin.code, origin.seat, origin.zone) != (a["codes"][0], a["seat"], "river")
        ):
            return "origin_missing"
        if start and (
            not plays(book) or plays(book)[-1] != a or Counter(self.known.values()) != self.after
        ):
            return "incomplete_baseline"
        if (
            cross_zone(row)
            or book["active"] != self.book["active"]
            or book["pending"]
            or book["melds"] != self.book["melds"]
            or any(e["type"] != "play" and e["frame"] >= a["frame"] for e in book["actions"])
        ):
            return "action_or_transfer"
        if any(u["id"] not in (a["id"], b["id"]) for u in row["changes"] if u["kind"] == "discard"):
            return "extra_discard"
        goal = self.after if f >= b["frame"] else self.before
        if expected(book) != goal:
            return "ledger_changed"
        seen = inventory(row["memory"]["items"])
        if seen != goal and not (0 < b["frame"] - f <= 2 and seen == self.after):
            return "public_count_mismatch"
        for t in row["tiles"]:
            if t["zone"] not in PUBLIC:
                continue
            key = self.known.get(t["id"])
            if not key:
                self.uncertain[t["id"]] += 1
                if (
                    t["zone"] == "meld"
                    or t["code"]
                    or t["score"] >= 0.6
                    or t["state"] != "uncertain"
                    or self.uncertain[t["id"]] > 1
                ):
                    return "unrecorded_tile"
            elif (
                t["zone"] != key[0]
                or t["code"]
                and t["code"] != key[2]
                or t["seat"] is not None
                and t["seat"] != key[1]
                or t["id"] == b["id"]
                and b["frame"] - f > 5
            ):
                return "slot_changed"
        view = self.anchor if start else table.observe(row, image)
        if any(view.flip[s, "face"] >= 4 for s in rules.SEATS[1:]):
            return "turned_row"
        for group in table.compact_melds(view, self.history):
            if len(group["positions"]) > self.before["meld", group["seat"], group["code"]]:
                return "new_group"
        reg = TRACKER.register(self.anchor, view, exclude=(a["id"],))
        if start:
            reg = table.Registration(np.eye(3), len(view.anchors), 0, "origin")
        fixed = SLOT.check(image, origin.q, reg, view)
        answers = table.reconstruct(self.history, view, image, 12, TRACKER)
        self.history.append(view)
        if fixed["state"] == "clear_empty" or any(x["state"] == "clear_empty" for x in answers):
            return "clear_empty"
        cells = table.local_map(view, answers)
        if inventory(t for t in cells if t["seat"] is not None) - self.after:
            return "local_surplus"
        patch = view.patches.get(a["id"])
        state = fixed["state"]
        if state == "occupied" and (
            not patch or not patch.direct or math.dist(fixed["xy"], patch.p) > 0.40 * patch.width
        ):
            return "origin_displaced"
        # A short local fit is useful during a pan, but cannot close a gap.
        # Both ends must independently project the ORIGINAL quad.
        if state != "occupied" and any(
            x["state"] == "occupied" and x["ref"] == a["id"] and x["zone"] == "river"
            for x in answers
        ):
            state = "local_occupied"
        self.slots[f] = state
        row_sizes = [rack_size(row, image, s) for s in rules.SEATS]
        full = (
            inventory(cells) == goal
            and len(cells) == sum(goal.values())
            and all(len(c["ids"]) == 1 for c in cells)
            and state in ("occupied", "local_occupied")
        )
        if full:
            self.blind_ms = max(self.blind_ms, ms - self.last_full)
            self.last_full = ms
        if ms - self.last_full > 2000 or self.blind_ms > 2000:
            return "table_out_of_view"
        if not full and not start:
            return
        if not view.felt:
            return
        phase = int(f >= b["frame"])
        if f <= a["frame"] + 10 or phase:
            self.regions[phase].append((f, ms, row_sizes))
            for seat in rules.SEATS:
                if self.book["melds"][seat] or row_sizes[seat] < 12:
                    continue
                fraction = empty_meld_area(row, image, seat, view.felt)
                if fraction is not None and fraction >= 0.90:
                    self.flanks[phase][seat] = {"frame": f, "ms": ms, "felt": fraction}
        if not reg.registration_valid or state != "occupied":
            return
        for key, old in self.anchor.patches.items():
            now = view.patches.get(key)
            if (
                not now
                or now.zone != old.zone
                or now.code != old.code
                or math.dist(table.project(reg.H, [old.p])[0], now.p) > 0.45 * now.width
            ):
                return "nonstationary_layout"
        if phase and not row_sizes[0] and not self.strip:
            strip = top_strip(image, self.hand, reg)
            if strip:
                self.strip = dict(frame=f, ms=ms, **strip)
                self.flanks[phase][0] = {"frame": f, "ms": ms, "felt": strip["meld_felt"]}
        if phase and not self.vacant:
            landing = view.patches.get(b["id"])
            if landing and landing.grounded and landing.direct:
                # At t >= B, check the newly occupied slot against saved
                # pixels from A. This never updates a prior publication.
                back = table.Registration(np.linalg.inv(reg.H), reg.support, reg.error, reg.model)
                vacant = SLOT.check(self.start_image, landing.q, back, self.anchor)
                if vacant["state"] == "occupied":
                    return "landing_already_occupied"
                if vacant["state"] == "clear_empty":
                    self.vacant = dict(checked_at=f, frame=a["frame"], **vacant)
        sample = center(image, [p.q for p in view.patches.values() if p.zone == "river"])
        if not clean(sample):
            return
        check = {
            "frame": f,
            "support": reg.support,
            "fit_rms": round(float(reg.error), 4),
            "center_empty": sample["center_empty"],
            "origin_xy": fixed["xy"],
        }
        if f <= a["frame"] + 5 and full:
            self.pre.append(check)
        if phase:
            self.post.append(check)

    def proof(self, row, book):
        f = row["frame"]
        if (
            f <= self.b["frame"]
            or not self.vacant
            or len(self.pre) < 2
            or len(self.post) < 2
            or self.post[-1]["frame"] != f
            or self.slots[self.a["frame"]] != "occupied"
            or sum("occupied" in x for x in self.slots.values()) < 0.66 * len(self.slots)
        ):
            return
        # With a standing row intact, a new group (including a concealed
        # kong) cannot have removed its three/four contributors. Require
        # positive, repeated views of every rack, including the far backs.
        coverage = []
        for s in rules.SEATS:
            size = 13 - 3 * len(book["melds"][s])
            # Existing sets must be re-identified by local_map. For an
            # empty zone instead require the visible first-set footprint.
            if size == 13 and (
                any(s not in side for side in self.flanks)
                or self.flanks[1][s]["ms"] - self.flanks[0][s]["ms"] > 7000
            ):
                return
            # A single cropped outer back is allowed on entry only. Even
            # that lower bound exceeds the remainder after a new group.
            hits = [
                [
                    (i, ms)
                    for i, ms, sizes in region
                    if size - int(phase == 0 and s != 0) <= sizes[s] <= size + 1
                ]
                for phase, region in enumerate(self.regions)
            ]
            if len(hits[0]) < 2 or (len(hits[1]) < 2 and not (s == 0 and self.strip)):
                return
            if s == 0 and self.strip:
                hits[1].append((self.strip["frame"], self.strip["ms"]))
            recheck_ms = hits[1][0][1] - hits[0][-1][1]
            if recheck_ms > 7000:
                return
            coverage.append(
                {
                    "seat": s,
                    "expected": size,
                    "recheck_ms": recheck_ms,
                    "before": [i for i, _ in hits[0]],
                    "after": [i for i, _ in hits[1]],
                }
            )
        return decode.revision(
            "gap_continuity_resolved",
            self.b,
            row,
            {
                "start": self.a["frame"],
                "end": self.b["frame"],
                "play_a": endpoint(self.a),
                "play_b": endpoint(self.b),
            },
            [self.a["key"]],
            {
                "rotation": "pass",
                "active": book["active"],
                "slot": self.a["id"],
                "slot_states": self.slots,
                "clear_empty": 0,
                "longest_recheck_ms": self.blind_ms,
                "registered_before": self.pre,
                "registered_after": self.post,
                "river_before": counts(self.book),
                "river_after": counts(book),
                "meld_counts": [len(g) for g in book["melds"]],
                "standing": coverage,
                "near_strip": self.strip,
                "concurrent_actions": 0,
                "empty_meld_areas": self.flanks,
                "landing_previously_empty": self.vacant,
                "weak_singletons": sorted(self.uncertain),
            },
        )


class SlowGapWitness:
    def __init__(self):
        self.last = None
        self.results = []
        self.buffer = deque()
        self.probe = None
        self.seen = set()

    def step(self, row, image, book):
        f, ms, _ = stamp(row)
        if boundary(self.last, row, book):
            self.buffer.clear()
            self.seen.clear()
            self.probe = None
        self.last = stamp(row)
        pair = plays(book)[-2:]
        if not pair:
            return
        while self.buffer and self.buffer[0][0]["frame"] < pair[0]["frame"]:
            self.buffer.popleft()
        if self.probe:
            if pair != [self.probe.a, self.probe.b] or f - self.probe.b["frame"] > 12:
                self.probe = None
            else:
                self.buffer.append((row, image, book))
                return self.advance(row, image, book)
        if len(pair) == 2 and pair[1]["key"] not in self.seen:
            a, b = pair
            self.seen.add(b["key"])
            start = next((x for x in self.buffer if x[0]["frame"] == a["frame"]), None)
            duration = b["ms"] - a["ms"]
            if duration > 5000:
                reason = check_order(a, b, book)
                self.result = {
                    "segment": row["segment"],
                    "a": endpoint(a),
                    "b": endpoint(b),
                    "interval_ms": duration,
                    "status": "unknown",
                    "reason": "insufficient_visibility",
                    "ledger_between": [
                        e
                        for e in book["actions"] + book["exits"]
                        if a["frame"] < e["frame"] <= b["frame"] and e["key"] != b["key"]
                    ],
                    "warning": any(
                        g["start"] == a["frame"]
                        and g["frame"] == b["frame"]
                        and "间隔较长" in g["reason"]
                        for g in book["gaps"]
                    ),
                }
                self.results.append(self.result)
                if duration > 12000 or reason or not start:
                    self.result.update(status="rejected", reason=reason or "outside_window")
                else:
                    self.probe = GapProbe(a, b, start)
                    for earlier in self.buffer:
                        if earlier[0]["frame"] >= a["frame"]:
                            self.advance(*earlier)
                            if not self.probe:
                                break
        if len(pair) == 2:
            while self.buffer and self.buffer[0][0]["frame"] < pair[-1]["frame"]:
                self.buffer.popleft()
        if ms - pair[-1]["ms"] <= 12000:
            self.buffer.append((row, image, book))
        else:
            self.buffer.clear()
        if self.probe:
            return self.advance(row, image, book)

    def advance(self, row, image, book):
        reason = self.probe.inspect(row, image, book)
        if reason:
            self.result.update(status="rejected", reason=reason, rejected_at=row["frame"])
            self.probe = None
            return
        rev = self.probe.proof(row, book)
        if rev:
            self.result.update(status="verified", reason="conserved", revision=rev)
            self.probe = None
        return rev


# Read a single immutable prefix snapshot per frame. As in event_decode,
# use the exit-aware public book. Do not infer the rules from the clip.
LEDGER = r"""
const Book = require("./web/event_book.js");
const book = new Book();
require("node:readline").createInterface({input:process.stdin}).on("line", line => {
  const row = JSON.parse(line);
  book.ingest(row);
  const q = book.replay(book.current, false, "sc-v1");
  const live = q.items.filter(e => !e.ignored && !e.resolved);
  const actions = live.filter(e => ["play","set","change"].includes(e.type))
    .map(({type,key,frame,ms,id,seat,codes,pending,taken}) =>
      ({type,key,frame,ms,id,seat,codes,pending,taken}));
  const exits = book.departures(book.current,book.edits).map(({key,seat,frame,kind}) =>
    ({key,seat,frame,type:"exit",kind}));
  console.log(JSON.stringify({frame:book.current.frame, actions, exits, active:q.activeSeats,
    pending:live.some(e => e.pending && e.type !== "gap"), gaps:q.gaps,
    rivers:q.rivers, melds:q.melds.map(groups => groups.map(x=>x.codes))}));
});
"""


def snapshots(pairs):
    with subprocess.Popen(
        ["node", "-e", LEDGER], cwd=HOME, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as proc:
        for row, image in pairs:
            proc.stdin.write(decode.wire(row) + b"\n")
            proc.stdin.flush()
            book = json.loads(proc.stdout.readline())
            if book["frame"] != row["frame"]:
                raise ValueError("ledger alignment")
            yield row, image, book
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ledger failed")


def replay(pairs):
    """No filename, seed, plan or ground-truth event crosses this interface."""
    opening, gap = OpeningWitness(), SlowGapWitness()
    frames = 0
    for row, image, book in snapshots(pairs):
        frames += 1
        opening.step(row, image, book)
        gap.step(row, image, book)
    return {"frames": frames, "openings": opening.results, "gaps": gap.results}


# ------------------- Offline input verification and scoring -------------------


def truncated(pairs):
    """Start a fresh book, discarding the entire prefix and inherited memory."""
    start = None
    for row, image in pairs:
        if start is None:
            if row["frame"] <= 250:
                continue
            start = row["frame"]
        m = row["memory"]
        first = row["frame"] == start
        current = dict(
            m,
            items=[t for t in m["items"] if t["frame"] >= start and not first],
            packs=[p for p in m["packs"] if p.get("first_frame", -1) >= start and not first],
            updates=[] if first else m["updates"],
        )
        yield (
            dict(
                row,
                memory=current,
                reset=first or row["reset"],
                changes=[] if first else row["changes"],
            ),
            image,
        )


def midgame(pairs):
    control = OpeningWitness()
    frames = 0
    for row, image, book in snapshots(truncated(pairs)):
        if not frames:
            first = row["frame"]
            visible = sum(
                t["zone"] == "river"
                and t["state"] == "clear"
                and bool(t["code"])
                and not t["border"]
                for t in row["tiles"]
            )
            if not visible:
                raise ValueError("cut lacks direct river evidence")
        frames += 1
        control.step(row, image, book)
    if not frames:
        raise ValueError("empty cut")
    return {"frame": first, "frames": frames, "visible_river": visible, "openings": control.results}


def recordings():
    """A/B via sealed selections. Locate the requested historical C recording
    in the V22 manifest. Only path/receipt metadata goes to the replay worker.
    """
    inputs = []
    for cohort, root, profile in (("A", table.NEW, "candidate"), ("B", table.OLD, "v19")):
        for i, g in enumerate(decode.audit.read(root / "selection.json")):
            clip = g["clip"]
            video = root / g["group"] / clip / "video.mp4"
            tracks = root / "sealed" / clip / (profile + ".tracks.gz")
            inputs.append((cohort, (video, tracks, profile), i < 5, g["plan"]))
    manifest = decode.audit.read(table.ROOT / "build/v22/01-baseline/baseline.json")
    (historical,) = [
        g
        for g in manifest["by_wall"].values()
        if g["cohort"] == "C" and str(g["seed"]) == "1740862"
    ]
    obs = historical["observations"]
    tracks = table.ROOT / obs["path"]
    (video,) = tracks.parents[3].glob("*/" + historical["clip"] + "/video.mp4")
    inputs.append(("C", (video, tracks, obs["profile"]), False, None))
    if (
        Counter(x[0] for x in inputs) != {"A": 20, "B": 20, "C": 1}
        or len({x[1][0] for x in inputs}) != 41
    ):
        raise ValueError("incomplete or duplicate cohort")
    return inputs


def predict(job):
    cv2.setNumThreads(1)
    cohort, source, cut, _ = job
    video, tracks, profile = source
    receipt = tracks.with_name("receipt.json")
    archived = None
    if cohort == "A":
        archive = decode.audit.checked_archive(decode.audit.ARCHIVE / "holdout/predictions.json")
        (archived,) = [x for x in archive if x["clip"] == video.parent.name]
    if cohort == "B":
        archive = decode.audit.read(decode.audit.ARCHIVE.parent / "vision-joint/predictions.json")
        (archived,) = [x for x in archive["pairs"] if x["clip"] == video.parent.name]
    hashes = decode.audit.input_receipt(video, tracks, receipt, profile, archived=archived)
    if not hashes["verified"]:
        raise ValueError(hashes)
    result = replay(decode.pictures(source))
    result["cut"] = midgame(decode.pictures(source)) if cut else None
    return dict(cohort=cohort, clip=video.parent.name, inputs=hashes, **result)


def public_events(plan):
    viewer = plan["config"]["seat"]
    return [
        {
            "index": i,
            "action": e["action"],
            "end_frame": round(e["end"] * 5, 3),
            "seat": (e["seat"] - viewer) % 4,
            "code": e.get("code"),
        }
        for i, e in enumerate(plan["events"])
        if e["action"] not in ("RISE", "DEAL", "SWAP", "LACK", "SORT", "END", "BIRD")
    ]


def match(play, events):
    # A slow observer may confirm later than the physical landing. Unmatched
    # or ambiguous endpoint identities are unsafe, never counted as clean.
    return [
        i
        for i, e in enumerate(events)
        if e["action"] == "PLAY"
        and e["seat"] == play["seat"]
        and e["code"] == play["code"]
        and -2 <= play["frame"] - e["end_frame"] <= 10
    ]


def accounted(event, ledger):
    """Was this public action already settled at B? OFFER is part of UPGRADE."""
    kind = event["action"]
    for item in ledger:
        if (
            item["seat"] != event["seat"]
            or item.get("pending")
            or abs(item["frame"] - event["end_frame"]) > 10
        ):
            continue
        if kind in ("HU", "SELF"):
            if item["type"] == "exit" and item["kind"] == kind.lower():
                return True
            continue
        if kind == "PLAY" or event["code"] not in item.get("codes", []):
            continue
        if kind == "UPGRADE":
            if item["type"] == "change" and len(item["codes"]) == 4:
                return True
        elif item["type"] == "set":
            codes = item["codes"]
            if (
                (kind == "CHI" and len(set(codes)) == len(codes) == 3)
                or (kind == "PENG" and len(set(codes)) == 1 and len(codes) == 3)
                or (kind in ("OPEN", "GANG", "BU") and len(codes) == 4)
            ):
                return True
    return False


def grade(result, job):
    path = job[1][0].with_name("plan.json")
    digest = decode.audit.digest(path)
    if job[3] and digest != job[3]:
        raise ValueError(f"plan mismatch: {path}")
    plan = decode.audit.read(path)
    result.update(
        seed=plan["config"]["seed"], plan_sha256=digest, plan=str(path.relative_to(table.ROOT))
    )
    events = public_events(plan)
    first = next(i for i, e in enumerate(events) if e["action"] == "PLAY")
    result["first_play"] = events[first]
    for entry in result["openings"]:
        if "revision" in entry:
            rev = entry["revision"]
            ids = match(rev["payload"]["first"], events)
            ok = (
                ids == [first]
                and all(e["action"] == "DRAW" for e in events[:first])
                and rev["basis"]["frames"][-1] < events[first]["end_frame"]
            )
            entry["grade"] = {
                "first": events[first],
                "prior": events[:first],
                "false_positive": int(not ok),
            }
    if result["cut"]:
        cut = result["cut"]
        cut["prior_plays"] = sum(
            e["action"] == "PLAY" and e["end_frame"] < cut["frame"] for e in events
        )
        if not cut["prior_plays"]:
            raise ValueError("cut before first play")
        cut["false_positive"] = sum("revision" in x for x in cut["openings"])
    for entry in result["gaps"]:
        a, b = entry["a"], entry["b"]
        left, right = match(a, events), match(b, events)
        aligned = len(left) == len(right) == 1 and left[0] < right[0]
        if aligned:
            inside = events[left[0] + 1 : right[0]]
        else:
            # Preserve the temporal audit for misread endpoints too.
            inside = [
                e
                for e in events
                if a["frame"] < e["end_frame"] < b["frame"]
                and not (e["action"] == "PLAY" and abs(e["end_frame"] - b["frame"]) <= 5)
            ]
        actions = [e for e in inside if e["action"] != "DRAW"]
        clean_gap = aligned and not actions and len(inside) == 1 and inside[0]["seat"] == b["seat"]
        unresolved = [
            e["index"]
            for e in actions
            if e["action"] != "OFFER" and not accounted(e, entry["ledger_between"])
        ]
        entry["grade"] = {
            "aligned": aligned,
            "left": [events[i] for i in left],
            "right": [events[i] for i in right],
            "intervening": actions,
            "unresolved_at_b": unresolved if aligned else None,
            "draws": [(e["index"], e["seat"]) for e in inside if e["action"] == "DRAW"],
            "clean": clean_gap,
            "false_positive": int("revision" in entry and not clean_gap),
        }
    # Independent enumeration also covers physical intervals without two
    # matching observed endpoints. They never count as successful rechecks.
    indices = [i for i, e in enumerate(events) if e["action"] == "PLAY"]
    physical = []
    for i, j in itertools.pairwise(indices):
        if events[j]["end_frame"] - events[i]["end_frame"] <= 25:
            continue
        between = [e for e in events[i + 1 : j] if e["action"] != "DRAW"]
        if not between:
            continue
        paired = [
            x
            for x in result["gaps"]
            if x["grade"]["aligned"]
            and x["grade"]["left"][0] == events[i]
            and x["grade"]["right"][0] == events[j]
        ]
        physical.append(
            {
                "left": events[i],
                "right": events[j],
                "intervening": between,
                "observed": bool(paired),
                "released": any("revision" in x for x in paired),
            }
        )
    result["physical_action_intervals"] = physical
    return result


def totals(games):
    openings = [x for g in games for x in g["openings"] if "revision" in x]
    cuts = [g["cut"] for g in games if g["cut"]]
    gaps = [x for g in games for x in g["gaps"]]
    events = [x for x in gaps if x["grade"]["intervening"]]
    unresolved = [x for x in events if x["grade"]["unresolved_at_b"]]
    physical = [x for g in games for x in g["physical_action_intervals"]]
    return {
        "games": len(games),
        "frames": sum(g["frames"] for g in games),
        "opening_verified": len(openings),
        "cuts": len(cuts),
        "cut_false_positive": sum(c["false_positive"] for c in cuts),
        "long_intervals": len(gaps),
        "warnings": sum(x["warning"] for x in gaps),
        "gap_continuity_resolved": sum("revision" in x for x in gaps),
        "with_actions": len(events),
        "with_actions_warned": sum(x["warning"] for x in events),
        "actions_false_positive": sum("revision" in x for x in events),
        "unresolved_at_b": len(unresolved),
        "unresolved_false_positive": sum("revision" in x for x in unresolved),
        "plan_intervals_with_actions": len(physical),
        "plan_intervals_paired": sum(x["observed"] for x in physical),
        "plan_false_positive": sum(x["released"] for x in physical),
        "unaligned": sum(not x["grade"]["aligned"] for x in gaps),
        "false_positive": sum(x["grade"]["false_positive"] for x in openings + gaps)
        + sum(c["false_positive"] for c in cuts),
    }


def report(audit):
    out = [
        "# V23.1 空桌开局与长间隔守恒审计",
        "",
        (
            "按原片逐帧输入封存观测和 V22 公开账本。所有片段完成预测后才读取 plan.json。"
            "本轮只生成声明，未改写牌谱。"
        ),
        "",
        "|组别|盘|帧|开局命中|截段误放/截段|相邻弃牌超 5 秒|有长间隔警告|证清|有其他动作误放/总数|端点未对齐|总误放|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in audit["summary"].items():
        out.append(
            f"|{k}|{s['games']}|{s['frames']}|{s['opening_verified']}|"
            f"{s['cut_false_positive']}/{s['cuts']}|{s['long_intervals']}|{s['warnings']}|"
            f"{s['gap_continuity_resolved']}|{s['actions_false_positive']}/{s['with_actions']}|"
            f"{s['unaligned']}|{s['false_positive']}|"
        )
    out.extend(
        [
            "",
            "## 漏动作复核",
            "",
            (
                "按终点弃牌确认时的账本核对。端点均对齐时，逐一检查中间公开事件的座位、类型、"
                "牌面和时间。缺项与仍待核对的记录均计入未证实，补杠提议与补杠合并。"
                "端点不符的单列，不能算作证清。"
            ),
            "",
            "|组别|含其他动作且有警告|未证实动作误放/段数|原片有动作的长间隔|两端均匹配观测长间隔|原片误放|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, s in audit["summary"].items():
        out.append(
            f"|{k}|{s['with_actions_warned']}|{s['unresolved_false_positive']}/{s['unresolved_at_b']}|"
            f"{s['plan_intervals_with_actions']}|{s['plan_intervals_paired']}|{s['plan_false_positive']}|"
        )
    out.extend(
        [
            "",
            (
                "原片另按相邻 PLAY 结束时间相差超过 5 秒且中间有其他公开动作枚举。"
                "确认延迟、漏读和误读会使这组区间与账本区间不同，两组不相加。"
                "没有配对的原片区间没有对应声明，不能算作成功核验。"
            ),
            "",
            "## 开局与中途开录",
            "",
            (
                "A、B 各按片单取前五盘，从第 251 帧重建独立账本，首帧清掉继承的记忆。"
                "表中帧号从零开始。空桌证明要求连续三帧，逐帧四区台呢总占比至少 98.2%，"
                "每区至少 94%，还要排除成块残留。开局前的疑似副露和跨区信号也会触发拒识。"
                "拒识原因描述的是观测，不能据此断言原片开局已有副露。"
            ),
            "",
            "|组|盘|原片首弃结束帧|空桌窗口 → 首弃确认 → 出证，或拒识原因|截段起点及结果|",
            "|---|---|---:|---|---|",
        ]
    )
    for g in audit["games"]:
        notes = []
        for o in g["openings"]:
            rev = o.get("revision")
            msg = (
                f"{rev['basis']['frames']} → {rev['occurred_frame']} → {rev['evidence_frame']}"
                if rev
                else o["reason"]
            )
            notes.append(f"段首 {o['start']} {msg}")
        c = g["cut"]
        tail = f"{c['frame']} {c['openings'][0]['status']}" if c else "—"
        out.append(
            f"|{g['cohort']}|{g['seed']}|{g['first_play']['end_frame']}|{' / '.join(notes)}|{tail}|"
        )
    out.extend(
        [
            "",
            "## 长间隔证据",
            "",
            (
                "仅核验超过 5 秒且不超过 12 秒的警告。局部全桌重建复查间隔最多 2 秒，"
                "各家站牌及副露区前后复查间隔最多 7 秒。短暂出画按未知保留。"
                "证据帧前不发布修订。"
            ),
            "",
        ]
    )
    for g in audit["games"]:
        for x in g["gaps"]:
            if "revision" not in x:
                continue
            rev = x["revision"]
            basis = rev["basis"]
            states = Counter(basis["slot_states"].values())
            out.append(
                f"- {g['seed']} 第 {x['a']['frame']}–{x['b']['frame']} 帧，"
                f"第 {rev['evidence_frame']} 帧证清。起点原槽投影占用 {states['occupied']} 帧，"
                f"局部复核占用 {states['local_occupied']} 帧，"
                f"未知或遮挡 {states['unknown'] + states['occluded']} 帧，露空 0 帧。"
                f"四家河牌数 {basis['river_before']} → {basis['river_after']}，"
                "终点槽回投起点为空台呢，逐帧状态、配准和副露区采样见 JSON。"
            )
    out.extend(
        [
            "",
            "## 长间隔逐段核对",
            "",
            (
                "统计所有相邻已确认弃牌，含账本已记副露的间隔。开分以同座同牌、"
                "确认相对落地 −2 至 +10 帧内唯一匹配为准。两端之间只允许下一座一次摸牌。"
                "未对齐时列出按时间检出的动作。星号表示终点时未证实。"
            ),
            "",
            "|组|盘|起止帧|警告|对齐|其他动作|结果或拒识原因|",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for g in audit["games"]:
        for x in g["gaps"]:
            s = x["grade"]
            acts = (
                "、".join(
                    f"{e['action']} {e['code'] or ''} @{e['end_frame']}"
                    + ("＊" if e["index"] in (s["unresolved_at_b"] or []) else "")
                    for e in s["intervening"]
                )
                or "—"
            )
            status = f"证清 @{x['revision']['evidence_frame']}" if "revision" in x else x["reason"]
            if "rejected_at" in x:
                status += f" @{x['rejected_at']}"
            out.append(
                f"|{g['cohort']}|{g['seed']}|{x['a']['frame']}–{x['b']['frame']}|"
                f"{'是' if x['warning'] else '否'}|{'是' if s['aligned'] else '否'}|{acts}|{status}|"
            )
    out.extend(["", "预测摘要（开分前） `" + audit["prediction_sha256"] + "`", ""])
    return "\n".join(out)


def run(out):
    jobs = recordings()
    with ProcessPoolExecutor(max_workers=4) as pool:
        predictions = list(pool.map(predict, jobs))
    seal = hashlib.sha256(decode.wire(predictions)).hexdigest()
    games = [grade(g, job) for g, job in zip(predictions, jobs)]
    summary = {
        k: totals([g for g in games if g["cohort"] in k]) for k in ("A", "B", "AB", "C", "ABC")
    }
    audit = {"prediction_sha256": seal, "summary": summary, "games": games}
    out.mkdir(exist_ok=True, parents=True)
    (out / "continuity_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    (out / "report.md").write_text(report(audit))
    print(json.dumps(summary, indent=2))
    if summary["ABC"]["false_positive"]:
        raise SystemExit("unsafe revision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)

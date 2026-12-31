"""Causal Changsha companion, sampled at 5 Hz.

step() takes one anonymous observation. No game clock, decision schedule or
annotations are inputs. A saved trace contains values, never mutable views of
the live board. The retrospective decoder at the end only reads that trace.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from brain.vision.tiles import lesson, public_rules, soft_faces
from brain.vision.tiles import v23_perception as vision

from .metrics import _legacy_hu, legal_calls

CODES = soft_faces.CODES
WINDOW = 10
STRONG = 0.95
SEATS = range(4)


def _cards(counts):
    return sorted(counts.elements())


def _legal(group):
    return public_rules.meld("cs-v1", 0, group).status == "pass"


def _takes(code, seat, owner):
    """Enumerate groups and the contribution from the receiver."""
    if seat == owner or not code:
        return
    for n in (3, 4):
        yield (code,) * n, Counter({code: n - 1})
    if (seat - owner) % 4 == 1:
        r = int(code[1])
        for start in range(max(1, r - 2), min(r, 7) + 1):
            g = tuple(code[0] + str(i) for i in range(start, start + 3))
            yield g, Counter(g) - Counter([code])


class FacePosterior:
    """Bounded log likelihoods, including a 28th reject hypothesis.

    Repeated pixels count once. Cap the effective independent sample size,
    even for a moving camera. A diffuse top class cannot win by repetition.
    """

    def __init__(self):
        self.samples = deque(maxlen=WINDOW)
        self.code = None
        self.confidence = 0.0
        self.votes = Counter()
        self.last = -1

    def add(self, f, probs, quality=1.0, patch=None):
        if f <= self.last:
            return
        self.last = f
        while self.samples and f - self.samples[0][0] >= WINDOW:
            self.samples.popleft()
        if not self.samples:
            self.code, self.confidence = None, 0.0
        p = soft_faces.temperature_scale(probs)
        if p.ndim != 1:
            raise ValueError("expected one 28-way vector")
        i = int(p.argmax())
        if p[i] < 0.42:
            return
        weight = 0.45 + 0.55 * quality
        # Keep observation timestamps but count a near-identical crop only
        # once, including for the independent-read check on occlusions.
        if patch is not None:
            for _, _, w, old in self.samples:
                if w and old is not None and cv2.norm(old, patch, cv2.NORM_L1) / patch.size < 1.5:
                    weight = 0.0
                    break
        if weight and i < len(CODES):
            self.votes[CODES[i]] += weight * float(p[i])
        logp = np.log(np.maximum(p, 1e-6))
        self.samples.append((f, logp, weight, patch))
        mass = sum(x[2] for x in self.samples)
        logs = sum(w * l for _, l, w, _ in self.samples) * min(1.0, 3.0 / mass)
        q = np.exp(logs - logs.max())
        j = int(q.argmax())
        self.code = CODES[j] if j < len(CODES) else None
        self.confidence = float(q[j] / q.sum())


@dataclass
class Detection:
    tile: dict
    code: str | None
    p: float
    evidence: tuple | None
    track: int
    quad: np.ndarray | None
    strong_reads: int = 0

    @property
    def ident(self):
        return self.tile["id"]

    @property
    def x(self):
        return float(self.quad[:, 0].mean()) if self.quad is not None else 0.0


class Perception:
    """Geometry, V23 motion/strip models and the current frame's face reads."""

    def __init__(self, *, strip=True, action=True, soft=True):
        self.use_strip, self.use_action, self.use_soft = strip, action, soft
        self.images = deque(maxlen=WINDOW)
        self.motion = deque(maxlen=9)
        self.tracks = {}
        self.pools = []
        self.actions = []
        self.reader = self.strip = self.action = None
        self.v24 = False
        self.stats = Counter()

    def _networks(self, f, image, tiles, points):
        strips = defaultdict(list)
        if self.use_action:
            if self.action is None:
                self.action = vision.Network(vision.ACTION)
            self.motion.append((vision.masks(image, tiles), points))
            if len(self.motion) == 9:
                event = self.action.action(vision.action_tensor(self.motion, image.shape[1::-1]), f)
                if event:
                    self.actions.append(event)
        if not self.use_strip:
            return strips
        if self.strip is None:
            self.strip = vision.Network(vision.STRIP)
        proposals = [
            (s, outer, len(ids)) for s, outer, ids, _ in vision.proposals(tiles, image, self.reader)
        ]
        # The frozen proposal generator omits the viewer and assumes a
        # single group. Also scan contiguous runs in longer exposed rows.
        for s in SEATS:
            qs = [
                t["quad"]
                for t in tiles
                if t.get("zone") == "meld"
                and t.get("seat") == s
                and t.get("surface") == "face"
                and t.get("state") in ("clear", "small", "uncertain")
                and not t.get("border")
                and t.get("zone_score", 1) >= 0.68
            ]
            if len(qs) < 3 or (s and len(qs) <= 4 and any(x[0] == s for x in proposals)):
                continue
            qs = sorted(np.float32(qs), key=lambda q: q[:, s % 2].mean())
            for n in (3, 4):
                for j in range(len(qs) - n + 1):
                    geom = vision.upright(qs[j : j + n], s, image.shape)
                    if geom:
                        proposals.append((s, geom[0], n))
        if proposals:
            past = [(im, vision.register(old, points)) for _, im, old, _ in list(self.images)[-2:]]
            for s, outer, n in proposals:
                tensor, _ = vision.strip_tensor(image, outer, n, past)
                read = self.strip.strip(tensor, n)
                self.stats[f"strip_{s}"] += 1
                if read["accepted"] and _legal(read["codes"]):
                    strips[s].append(tuple(sorted(read["codes"])))
        return strips

    def step(self, f, image, raw):
        # Ignore aggregates, backfilled links and observations from the future.
        tiles = []
        seen_ids = set()
        for i, t in enumerate(raw["tiles"]):
            if t.get("status") in ("lost", "deleted", "missing", "predicted") or any(
                j > f for j in t.get("read_frames", ())
            ):
                continue
            tile = {
                "surface": "face",
                "state": "clear",
                "seat": 0,
                "score": 1.0,
                "zone_score": 1.0,
                "seat_score": 1.0,
                "border": False,
                "id": i,
            }
            tile.update(t)
            if tile["id"] is None:
                tile["id"] = i
            key = (tile["zone"], tile["id"])
            if key in seen_ids:
                continue
            seen_ids.add(key)
            tiles.append(tile)
        geometric = [t for t in tiles if t.get("quad") is not None]
        points = vision.anchors({"tiles": geometric})
        strips, crops = defaultdict(list), {}
        if image is not None:
            # Even an empty detector row contributes a real silhouette.
            # Skipping it would stretch the temporal field of action_v23.
            if self.reader is None:
                if self.v24:
                    raise RuntimeError("missing V24 reader")
                self.reader = vision.Reader()
            strips = self._networks(f, image, geometric, points)
        edge = max(
            (t for t in geometric if t["zone"] == "hand" and t["seat"] == 0),
            key=lambda t: sum(x for x, y in t["quad"]),
            default=None,
        )
        candidates = [
            t
            for t in tiles
            if t["zone"] in ("hand", "meld", "river")
            and (t["zone"] != "hand" or t["seat"] == 0)
            and t["surface"] == "face"
            and not t["border"]
            and (
                t["state"] in ("clear", "uncertain", "small")
                or (t["state"] == "occluded" and
                    (t is edge or (t["zone"] == "hand" and t.get("probs") is not None)))
            )
            and t["zone_score"] >= 0.6
            and t["score"] >= 0.38
        ]
        if self.use_soft and image is not None:
            soft = [
                t
                for t in candidates
                if t.get("probs") is None
                and t.get("quad") is not None
                and (not t.get("code") or t["state"] != "clear" or (t.get("confidence") or 0) < STRONG)
            ]
            if soft:
                if self.v24:
                    raise ValueError("missing calibrated V24 probabilities")
                for t, r in zip(soft, soft_faces.SoftFaces(reader=self.reader).from_frame(image, soft)):
                    # Temperature grid on matched TRAIN_CAL_CS low-confidence crops.
                    temp = 1.4 if t["zone"] == "hand" else 1.6
                    crops[id(t)] = (soft_faces.temperature_scale(r.raw, temp), r.quality, r.patch)
                self.stats["soft_crops"] += len(soft)
        self.images.append((f, image, points, crops))
        zones = defaultdict(list)
        for t in candidates:
            key = (t["zone"], t["id"])
            code = t.get("code")
            direct = None
            if t.get("probs") is not None:
                evidence = (t["probs"], t.get("quality", 1.0), t.get("patch"))
                self.stats["prob_" + t["state"]] += 1
            elif id(t) in crops:
                evidence = crops[id(t)]
            elif code in CODES and t["state"] == "clear":
                conf = float(t.get("confidence", 1.0) or 0.0)
                probabilities = np.full(28, (1 - conf) / 27)
                probabilities[CODES.index(code)] = conf
                evidence = (probabilities, 1.0, None)
                if conf >= STRONG:
                    direct = (code, conf)
            else:
                evidence = None
            idx = self.tracks.get(key)
            if idx is None or f - self.pools[idx].last > WINDOW:
                idx = self.tracks[key] = len(self.pools)
                self.pools.append(FacePosterior())
            pool = self.pools[idx]
            if evidence:
                pool.add(f, *evidence)
            face, confidence = direct or (pool.code, pool.confidence)
            # Occluded geometry can consistently crop the wrong glyph.
            # Require at least one strong independent read of this face.
            strong_reads = 0
            if t["state"] == "occluded":
                independent = [logp for _, logp, w, _ in pool.samples if w]
                if face:
                    strong_reads = sum(logp[CODES.index(face)] >= math.log(STRONG)
                                       for logp in independent)
                if len(independent) < 2 or not strong_reads:
                    face = None
            quad = np.float32(t["quad"]) if t.get("quad") is not None else None
            zones[t["zone"]].append(Detection(t, face, confidence, evidence, idx, quad, strong_reads))
        return zones, strips, points


@dataclass(eq=False)
class Slot:
    first: int
    last: int
    seat: int | None = None
    code: str | None = None
    confidence: float = 0.0
    confirmed: int | None = None
    empty: int | None = None
    taken: int | None = None
    ids: set = field(default_factory=set)
    votes: Counter = field(default_factory=Counter)
    face: FacePosterior = field(default_factory=FacePosterior)
    quad: np.ndarray | None = None
    anchors: dict = field(default_factory=dict)
    hits: int = 0
    hand_at_landing: tuple = ()
    pre_discard: tuple = ()
    landing_code: str | None = None
    alerted: bool = False


class Table:
    """A slot's reference chart is refreshed only by a matched observation."""

    def __init__(self):
        self.slots = []
        self.plays = []
        self.witness = vision.table.SlotOccupancyWitness()

    def update(self, f, image, points, detections):
        live = [
            s
            for s in self.slots
            if s.taken is None and (s.confirmed is not None or f - s.last < WINDOW)
        ]
        registrations = {}

        def register(slot):
            key = id(slot.anchors)
            if key not in registrations:
                registrations[key] = vision.register(slot.anchors, points)
            return registrations[key]

        touched = []
        # Assign existing IDs before spatially associating new/recovered IDs.
        detections.sort(key=lambda d: not any(d.ident in s.ids for s in live))
        for d in detections:
            t = d.tile
            if t.get("region_conflict") or t.get("event_uncertain"):
                continue
            available = [s for s in live if s.last < f]
            slot = next((s for s in available if d.ident in s.ids and s.empty is None), None)
            if slot is None and d.quad is not None:
                best = 0.55
                for s in available:
                    if s.quad is None or s.empty is not None:
                        continue
                    reg = register(s)
                    if not reg.registration_valid:
                        continue
                    q = vision.table.project(reg.H, s.quad)
                    scale = math.sqrt(max(1, cv2.contourArea(d.quad)))
                    dist = np.linalg.norm(q.mean(0) - d.quad.mean(0)) / scale
                    if dist < best:
                        best, slot = dist, s
            if slot is None:
                # During a large pan the chart can be unavailable. Enforce
                # one-to-one matching of same-seat copies still on the table.
                slot = next(
                    (
                        s
                        for s in available
                        if s.confirmed is not None
                        and s.code == d.code
                        and s.seat == t.get("seat")
                        and s.empty is None
                        and s.last < f - 1
                        and not register(s).registration_valid
                    ),
                    None,
                )
            if slot is None:
                slot = Slot(f, f)
                self.slots.append(slot)
            slot.last = f
            slot.hits += 1
            slot.ids.add(d.ident)
            slot.quad, slot.anchors = d.quad, points
            if d.evidence:
                slot.face.add(f, *d.evidence)
            if slot.face.code and slot.face.confidence >= STRONG:
                # A settled river face is stationary. During a crossing a
                # neighbouring discard can briefly inherit its tracked ID.
                stable = (slot.confirmed is not None and slot.face.votes[slot.code] >= 2
                          and _final_face(slot.face) == slot.code)
                if not stable or slot.face.code == slot.code:
                    slot.code, slot.confidence = slot.face.code, slot.face.confidence
            seat = t.get("seat")
            if seat in SEATS:
                slot.votes[seat] += float(t["seat_score"])
            if t.get("river_scores"):
                for i, v in enumerate(t["river_scores"]):
                    slot.votes[i] += float(v)
            touched.append((slot, d))
        for s in live:
            if (
                s.last == f
                or s.empty is not None
                or s.quad is None
                or image is None
                or s.confirmed is None
            ):
                continue
            if self.witness.check(image, s.quad, register(s))["state"] == "clear_empty":
                s.empty = f
        return touched


def project_board(hand, melds, slots):
    """MAP projection on disposable river copies. Never edit the evidence."""
    owned = Counter(hand)
    owned.update(c for side in melds for g in side for c in g)
    rivers = [[] for _ in SEATS]
    candidates = defaultdict(list)
    for slot in slots:
        if slot.code and slot.seat in SEATS:
            candidates[slot.code].append(slot)
    keep = set()
    for c, copies in candidates.items():
        copies.sort(key=lambda s: (s.empty is None, s.confidence, s.first), reverse=True)
        keep.update(copies[: max(0, 4 - owned[c])])
    for s in slots:
        if s in keep:
            rivers[s.seat].append(s.code)
    return {
        "rule": "cs-v1",
        "missing": "",
        "hand": sorted(hand),
        "rivers": rivers,
        "melds": [[list(g) for g in side] for side in melds],
    }


def _policy(view):
    if public_rules.validate(
        "cs-v1", "", view["hand"], view["rivers"], view["melds"]
    ).status != "pass" or any(len(g) == 4 for g in view["melds"][0]):
        return None
    return lesson.compare(view)["best"]


class SelfHand:
    def __init__(self):
        self.rest = []
        self.active = []
        self.tracks = set()
        self.edge = None
        self.pending = Counter()
        self.confidence = 0.0
        self.reason = "awaiting standing hand"
        self.last_discard = -1
        self.repair_frame = None
        self.heals = []
        self.opening = Counter()
        self.pre_miss = []
        self.seen_after = Counter()
        self.opening_complete = False
        self.pending_claim = False

    def ready(self, cards, confidence, reason):
        self.pending_claim = False
        self.active = sorted(cards)
        self.reason = reason
        self.confidence = confidence

    def discard(self, f, code):
        self.pending_claim = False
        self.pre_miss = self.rest if not self.active else []
        self.seen_after.clear()
        if code in self.active:
            self.rest = list(self.active)
            self.rest.remove(code)
        elif self.active or code:
            # A missed draw may have changed the resting hand. No calls
            # from that old multiset until we have seen the new one.
            self.rest = []
        self.active = []
        self.tracks.clear()
        self.edge = None
        self.pending.clear()
        self.last_discard = f
        self.reason = "awaiting draw" if self.rest else "rebuilding after discard"
        self.confidence = 0.0

    def claim(self, group, used):
        left = _cards(Counter(self.rest) - used)
        self.pending_claim = not self.rest and len(group) == 3
        self.pre_miss = []
        self.seen_after.clear()
        self.confidence = 0.0
        self.reason = "rebuilding after claim"
        self.tracks.clear()
        self.edge = None
        self.pending.clear()
        self.rest = []
        self.active = []
        if len(group) == 4:
            self.rest = left
            self.reason = "kong replacement"
        elif left:
            self.ready(left, STRONG, "self claim")

    def heal(self, f, visible, size, discard):
        # Even a partial look down can identify the unseen draw. There
        # must be exactly one excess face over the surviving standing hand.
        if not self.pre_miss or self.rest or discard not in self.pre_miss:
            return
        survivors = Counter(self.pre_miss) - Counter([discard])
        if survivors.total() != size - 1:
            return
        excess = Counter(d.code for d in visible) - survivors
        if excess.total() == 1:
            self.seen_after.update(excess)
            if self.seen_after[next(iter(excess))] >= 2:
                self.rest = _cards(survivors + excess)
                self.heals.append(f)

    def observe(self, f, visible, size, can_draw, *, allow_partial=True):
        cards = sorted(d.code for d in visible)
        if len(cards) == size + 1 and max(Counter(cards).values()) <= 4:
            # A claim consumes the source slot, so can_draw is false. A
            # short first look may also have resembled a resting hand.
            if self.pending_claim:
                self.rest = []
                self.ready(cards, min(d.p for d in visible), "self claim")
                return
            if not can_draw and not self.active and any(d.quad is not None for d in visible):
                return
            if not self.active and (not self.rest or not allow_partial
                                    or Counter(self.rest) <= Counter(cards)):
                self.ready(cards, min(d.p for d in visible), "direct full hand")
            elif cards == self.active:
                self.confidence = max(self.confidence, min(d.p for d in visible))
            elif self.active and self.reason == "standing plus draw":
                self.ready(cards, min(d.p for d in visible), "direct full hand")
            elif cards != self.active:
                self.pending[tuple(cards)] += 1
                if self.pending[tuple(cards)] >= 2:
                    self.ready(cards, min(d.p for d in visible), "full hand consensus")
            return
        if self.active:
            return
        if self.rest and can_draw and len(cards) >= size - 2 and visible:
            # A new right edge is informative even when it duplicates a
            # standing face. Require continuity of the other visible tracks.
            edge = max(visible, key=lambda d: d.x)
            same = sum(d.track in self.tracks for d in visible)
            excess = Counter(cards) - Counter(self.rest)
            for d in visible:
                if d.track in self.tracks or d.p < STRONG:
                    continue
                unique = excess == Counter([d.code])
                edge_birth = (
                    edge is d
                    and d.quad is not None
                    and same >= max(2, len(cards) - 2)
                    and self.tracks
                    and not excess
                )
                if d.quad is not None:
                    if d is not edge or not allow_partial:
                        continue
                    # Returning from a pan, a changed resting hand may
                    # already be post-discard. A single excess face is not
                    # proof of a live draw. Require a witnessed occluded
                    # arrival or wait for the complete hand.
                    witnessed = (unique and d.tile.get("patch") is not None
                                 and d.p >= .99 and len(cards) == size)
                    if not same and not (witnessed and d.code not in self.rest and d.strong_reads >= 3):
                        continue
                    if same and d.tile["score"] < .68 and not (
                        witnessed and d.strong_reads >= 2 and same >= len(cards) - 2
                        and any(v.track == self.edge for v in visible)
                    ):
                        continue
                    # A replacement track at the old rightmost position
                    # is often a fingertip over the last standing tile.
                    if (
                        self.edge is not None
                        and same >= max(2, len(cards) - 2)
                        and not any(v.track == self.edge for v in visible)
                    ):
                        continue
                if (unique or edge_birth) and self.rest.count(d.code) < 4:
                    self.ready(self.rest + [d.code], min(STRONG, d.p), "standing plus draw")
                    return
        if len(cards) == size and max(Counter(cards).values()) <= 4:
            key = tuple(cards)
            self.pending[key] += 1
            if not self.rest or cards == self.rest or (not can_draw and self.pending[key] >= 2):
                if cards != self.rest and self.last_discard >= 0:
                    self.heals.append(f)
                self.rest = cards
                self.tracks = {d.track for d in visible}
                self.edge = max(visible, key=lambda d: d.x).track


@dataclass
class Pack:
    seat: int
    group: tuple
    source: Slot | None
    start: int
    confirmed: int
    upgrade: int | None = None
    tracks: tuple = ()
    provisional: bool = False
    corrected: int | None = None


class CompanionEngine:
    def __init__(self, *, strip=True, action=True, soft=True):
        self.vision = Perception(strip=strip, action=action, soft=soft)
        self.table = Table()
        self.hand = SelfHand()
        self.melds = [[] for _ in SEATS]
        self.packs = []
        self.meld_history = [deque(maxlen=WINDOW) for _ in SEATS]
        self.wall_remaining = 108 - 4 * 13 - 2
        self.locked = False
        self._check_upgrade_until = -1
        self.live_calls = []
        self.autonomous_turns = []
        self.trace = {}
        self.last = -1
        self._policy_view = self._best = None
        self._trigger = None
        self._drawn = False
        self._last_self = None
        self.hidden_discards = []
        self.exposed = Counter()

    @property
    def standing_hand(self):
        return self.hand.rest

    @property
    def active_hand(self):
        return self.hand.active

    @property
    def rivers(self):
        return self.view()["rivers"]

    @property
    def expected(self):
        return 13 - 3 * len(self.melds[0])

    def view(self):
        return project_board(
            self.active_hand or self.standing_hand,
            self.melds,
            [s for s in self.table.plays if s.taken is None],
        )

    def _actor(self, f, kind, seat=None, since=None):
        for event in reversed(self.vision.actions):
            if event["frame"] < f - WINDOW:
                break
            if (
                event["kind"] == kind
                and (seat is None or seat == event["seat"])
                and (since is None or event["contact"] >= since)
            ):
                return event

    def _seat(self, slot, f):
        votes = slot.votes.copy()
        if not votes:
            return
        actor = self._actor(f, "discard", since=slot.first - WINDOW)
        if actor and actor["seat"] in SEATS:
            votes[actor["seat"]] += 1.5 * actor["score"]
        if self.table.plays:
            prev = self.table.plays[-1]
            claim = next(
                (
                    p
                    for p in reversed(self.packs)
                    if p.source is prev or (p.source is None and p.start > prev.confirmed)
                ),
                None,
            )
            expected = claim.seat if claim else (prev.seat + 1) % 4
            if claim or not (prev.empty or self._actor(f, "claim_river_to_meld", since=prev.first)):
                # The spatial classifier and the cached seat label share
                # pixels. Count them as one observation, not independent votes.
                votes[expected] += 1.15 * (2 if sum(slot.votes.values()) > slot.hits else 1)
        return votes.most_common(1)[0][0]

    def _landing(self, slot, f):
        slot.confirmed = f
        self.table.plays.append(slot)
        seat = slot.seat
        claimed = (
            any(
                p.seat == seat and p.confirmed > self.table.plays[-2].confirmed and len(p.group) == 3
                for p in self.packs
            )
            if len(self.table.plays) > 1
            else False
        )
        if not claimed and (seat or not self._drawn):
            self.wall_remaining = max(0, self.wall_remaining - 1)
        if seat == 0:
            slot.pre_discard = tuple(self.active_hand)
            slot.landing_code = slot.code
            self._last_self = slot
            self.hand.discard(f, slot.code)
            self._trigger = None
            self._drawn = False
            return
        if self.active_hand:
            # An intervening opposing discard invalidates an old suggestion
            # even if the viewer's landing itself was not visible.
            self.hand.discard(f, None)
            self._trigger = None
            self._drawn = False
        self._alert(slot, f)

    def _calls_locked(self):
        return self.locked

    def _alert(self, slot, f):
        if slot.alerted or not slot.seat or self.active_hand:
            return
        # Two adjacent landings from the same player cannot be consecutive
        # discards. End-of-hand reveals can otherwise trigger a fresh call.
        if len(self.table.plays) >= 2 and self.table.plays[-2].seat == slot.seat:
            return
        seat = slot.seat
        slot.hand_at_landing = tuple(self.standing_hand)
        if len(self.standing_hand) != self.expected or slot.confidence < STRONG:
            return
        slot.alerted = True
        calls = legal_calls(
            self.standing_hand, self.melds[0], seat, slot.code, self.wall_remaining, locked=self._calls_locked()
        )
        if calls:
            self.live_calls.append(
                {
                    "frame": f,
                    "from_seat": seat,
                    "tile": slot.code,
                    "calls": sorted(calls),
                    "confidence": slot.confidence,
                }
            )

    def _landings(self, f, touched):
        new = [(s, d) for s, d in touched if s.confirmed is None and s.code and s.votes]
        for s, d in new:
            t = d.tile
            if d.quad is not None:
                # A boundary landing may have modest river probability.
                # Two consistent seat votes and strong face/shape evidence
                # can corroborate it without accepting one-frame motion.
                # Immediately after a pickup the moving meld may itself
                # cross the river. Retain the normal zone threshold there.
                previous = self.table.plays[-1] if self.table.plays else None
                repeated = (not (previous and (previous.empty is not None or previous.taken is not None))
                            and s.hits >= 2 and s.confidence >= .99 and t["score"] >= .8
                            and t.get("seat") in SEATS and t["seat_score"] >= .8
                            and s.votes[t["seat"]] >= 1.6)
                if (t["zone_score"] < 0.8 and not repeated) or t["score"] < 0.5:
                    continue
                # Simultaneous reveals (e.g. birds) cannot both be plays.
                if any(
                    x is not s
                    and x.confirmed is None
                    and abs(x.first - s.first) <= WINDOW // 2
                    and det.tile.get("code")
                    and det.tile["code"] != s.code
                    for x, det in touched
                ):
                    continue
                if self.table.plays and s.first - self.table.plays[-1].confirmed <= WINDOW:
                    continue
                if s.hits < 2 and (s.confidence < 0.99 or t["score"] < 0.80 or t["zone_score"] < 0.93):
                    continue
            s.seat = self._seat(s, f)
            if s.seat is not None:
                self._landing(s, f)

    def _commit(self, f, seat, group, slot, start, tracks, used=None, provisional=False):
        if len(self.melds[seat]) >= 4:
            return
        self.melds[seat].append(list(group))
        if slot:
            slot.taken = start
        if seat and slot is None and self.table.plays and self.table.plays[-1].seat == 3:
            # A hidden viewer landing can be witnessed by the receiver's
            # complete group. Infer it only for a unique possible face.
            possible = set(group) & set(self.active_hand or self.standing_hand)
            if len(possible) == 1 and (seat == 1 or len(set(group)) == 1):
                c = next(iter(possible))
                self.hand.discard(f, c)
                self._last_self = Slot(start, f, seat=0, code=c, confirmed=f, taken=f)
                self.hidden_discards.append(self._last_self)
                self._trigger = None
                self._drawn = False
        if seat and self.active_hand and slot is None:
            self.hand.discard(f, None)
            self._trigger = None
            self._drawn = False
        self.packs.append(Pack(seat, group, slot, start, f, tracks=tracks, provisional=provisional))
        self.meld_history[seat].clear()
        if seat == 0:
            # A source-less reveal may be historical. A hand difference
            # alone cannot tell whether the discard has already occurred.
            if slot is None and len(group) == 3 and self.table.plays:
                self.hand.rest = []
            self.hand.claim(group, used or Counter())
            self.locked |= len(group) == 4
            self._trigger = None

    def _meld(self, f, seat, reads, strips, hand):
        known = Counter(c for g in self.melds[seat] for c in g)
        tracks = tuple(d.track for d in reads)
        counts = Counter(d.code for d in reads)
        history = self.meld_history[seat]
        history.append((f, counts, strips))
        # A two-face PENG inferred from an emptied river slot is provisional.
        # While that claim is still the latest event, reconcile against an
        # entire legal strip and independently read faces from this seat.
        # Keep the consumed river, original start and past responses intact.
        if seat and self.melds[seat]:
            pack = next(p for p in reversed(self.packs) if p.seat == seat)
            if pack.provisional and self.table.plays[-1] is pack.source:
                others = known - Counter(pack.group)
                observed = counts - others
                if observed == Counter(pack.group):
                    pack.provisional = False
                elif observed.total() == 3 and others <= counts:
                    group = tuple(_cards(observed))
                    legal = {g for g, _ in _takes(pack.source.code, seat, pack.source.seat)}
                    if group in strips and group in legal:
                        self.melds[seat][-1] = list(group)
                        pack.group, pack.tracks = group, tracks if not others else ()
                        pack.provisional, pack.corrected = False, f
                        history.clear()
                        self.vision.stats["corrected_melds"] += 1
                        return
        # Keep multiplicity from simultaneous detections, never sum copies
        # across time. Disjoint clear frames can still complete a run.
        confirmed = Counter()
        for _, sample, lines in history:
            confirmed |= sample
            for line in lines:
                confirmed |= Counter(line)
        for i, old in enumerate(self.melds[seat]):
            if len(old) != 3 or len(set(old)) != 1 or confirmed[old[0]] != 4:
                continue
            # A moving second group can split an existing track for one
            # frame. An upgrade is irreversible, so require four copies
            # now and in one of the two preceding frames. A strip and its
            # component faces in one frame count as a single observation.
            code = old[0]
            kong = (code,) * 4
            current = counts[code] == 4 or kong in strips
            if not current or not any(
                sample[code] == 4 or kong in lines
                for j, sample, lines in history if f - 2 <= j < f
            ):
                # Do not let the unverified fourth tile contaminate the
                # next group when its source discard was out of view.
                confirmed[code] = 3
                if not seat and current:
                    self._check_upgrade_until = f + 2
                continue
            new = old + [old[0]]
            self.melds[seat][i] = new
            pack = next(p for p in self.packs if p.seat == seat and p.group == tuple(old))
            pack.group, pack.upgrade = tuple(new), f
            pack.provisional = False
            if not seat:
                self.locked = True
                self.hand.active = []
                self.hand.rest = []
                self._trigger = None
            return
        extra = confirmed - known
        resting, seen = Counter(self.standing_hand), Counter(d.code for d in hand)
        candidates = []
        for slot in reversed(self.table.plays):
            if slot.taken is not None or slot.seat == seat:
                continue
            actor = self._actor(f, "claim_river_to_meld", seat, slot.first)
            linked = any(d.ident in slot.ids for d in reads)
            following = next((s for s in self.table.plays if s.confirmed > slot.confirmed), None)
            if following:
                actor = next(
                    (
                        a
                        for a in self.vision.actions
                        if a["kind"] == "claim_river_to_meld"
                        and a["seat"] == seat
                        and slot.first <= a["contact"] < following.first
                    ),
                    None,
                )
                # When an exposed group is revealed late, the receiver's
                # subsequent discard bounds the time of the claim.
                if not (
                    slot.empty
                    or linked
                    or actor
                    or (following.seat == seat and slot.last < following.first)
                ):
                    continue
            for g, used in _takes(slot.code, seat, slot.seat):
                need = Counter(g)
                aligned = g in strips
                support = (extra & need).total()
                exact = need <= extra or (aligned and not need <= known)
                missing = resting - seen
                diff = bool(resting and missing == used and seen <= resting)
                corroborated = slot.empty is not None or actor or linked or support
                if following and not (
                    slot.empty
                    or linked
                    or actor
                    or (exact and (len(set(g)) > 1 or (slot.seat + 1) % 4 != seat))
                ):
                    continue
                if seat == 0:
                    if self.active_hand or (resting and not used <= resting):
                        continue
                    if not ((diff and corroborated) or exact):
                        continue
                    # An occlusion during the first contribution can mimic
                    # another legal run. Require a repeated hand difference.
                    ambiguous = diff and not exact and len(set(g)) > 1 and support < 2
                    if ambiguous and (not self.trace or self.trace[f - 1]["visible"] != _cards(seen)):
                        continue
                    if not resting and seen.total() != self.expected - 2 and not (
                        len(g) == 3 and exact and (need <= counts - known or aligned)
                    ):
                        continue
                    if len(g) == 4 and not (exact or support >= 3 and diff):
                        continue
                elif not exact and not (
                    len(g) == 3
                    and support == 2
                    and slot.empty is not None
                    and extra.total() == 2
                    and len(set(g)) == 1
                    and sum(sample[slot.code] >= 2 for _, sample, _ in history) >= 2
                ):
                    continue
                if len(g) == 3 and len(set(g)) == 1 and extra[g[0]] >= 4:
                    continue
                score = (
                    int(exact),
                    int(aligned),
                    int(diff and seat == 0),
                    int(linked or bool(actor) or slot.empty is not None),
                    slot.first,
                    support,
                )
                first = next(
                    (
                        j
                        for j, sample, lines in history
                        if j >= slot.first and ((sample - known) & need or g in lines)
                    ),
                    f,
                )
                start = min(
                    first,
                    slot.empty or f,
                    actor["contact"] if actor else f,
                    following.first - 1 if following else f,
                )
                candidates.append((score, g, slot, max(slot.first + 1, start), used))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            score, group, slot, start, used = candidates[0]
            self._commit(f, seat, group, slot, start, tracks, used,
                         provisional=bool(seat and not score[0]))
        elif extra.total() in (3, 4) and _legal(_cards(extra)):
            # The original play can have been out of view. Require a full
            # observed group, never invent its source or a missing face.
            group = tuple(_cards(extra))
            if not (extra <= counts or group in strips):
                return
            if seat:
                self._commit(f, seat, group, None, f, tracks)
            elif not self.active_hand:
                if (
                    len(set(group)) > 1
                    and self.table.plays
                    and self.table.plays[-1].seat != 3
                    and self.table.plays[-1].code in group
                ):
                    return
                if not resting and len(group) == 3 and (extra <= counts - known or group in strips):
                    self._commit(f, seat, group, None, f, tracks)
                    return
                options = [(c, extra - Counter([c])) for c in extra if extra - Counter([c]) <= resting]
                compatible = [take for _, take in options if seen <= resting - take]
                if len(compatible) == 1 and (
                    seen.total() == resting.total() - len(group) + 1 or group in strips
                ):
                    self._commit(f, seat, group, None, f, tracks, compatible[0])

    def _decision(self, f, *, pixels=False):
        view = self.view()
        if view != self._policy_view:
            self._policy_view = view
            won = (
                self.active_hand
                and self.hand.reason != "self claim"
                and _legacy_hu(self.active_hand, self.melds[0])
            )
            self._best = _policy(view) if self.active_hand and not self.locked and not won else None
        best = None if f <= self._check_upgrade_until else self._best
        # A newly seen rightmost tile can still be in flight. If it is
        # itself the suggestion, wait for another frame before speaking.
        if (pixels and best and self._trigger is None and best not in self.standing_hand
                and self.hand.reason != "self claim"
                and not self.trace.get(f - 1, {}).get("active")):
            best = None
        if best and best in self.active_hand:
            if self._trigger is None:
                self._trigger = {
                    "start_frame": f,
                    "last_frame": f,
                    "discard": best,
                    "confidence": self.hand.confidence,
                }
                self.autonomous_turns.append(self._trigger)
            self._trigger["last_frame"] = f
            reason = self.hand.reason
        else:
            best = None
            reason = "unverified, winning or locked hand" if self.active_hand else self.hand.reason
        return {
            "status": "play" if best else "glimpse_request",
            "discard": best,
            "view": view,
            "decision_frame": f,
            "source_frame": f,
            "confidence": self.hand.confidence if best else 0.0,
            "reason": reason,
        }

    def step(self, frame_idx, image_bgr, raw_frame_obs):
        f = frame_idx
        if f != self.last + 1 or raw_frame_obs.get("frame", f) != f:
            raise ValueError("expected next anonymous frame")
        self.last = f
        zones, strips, points = self.vision.step(f, image_bgr, raw_frame_obs)
        # A tracked face already exposed in our own group cannot be
        # drawn again when the hand/meld boundary moves with the camera.
        exposed = {c for group in self.melds[0] for c in group}
        self.exposed.update(
            (d.ident, d.code) for d in zones["meld"] if d.code and d.tile["seat"] == 0 and d.p >= STRONG
        )
        visible = [
            d
            for d in zones["hand"]
            if d.code
            and d.p >= STRONG
            and not (d.code in exposed and self.exposed[d.ident, d.code] >= 2)
        ]
        touched = self.table.update(f, image_bgr, points, zones["river"])
        if not self.hand.opening_complete and not self.packs and not self.active_hand:
            self.hand.opening |= Counter(
                d.code for d in visible if d.p >= 0.99 and d.tile["score"] >= 0.65
            )
            if self.hand.opening.total() == self.expected and not self.standing_hand:
                self.hand.rest = _cards(self.hand.opening)
        self._landings(f, touched)
        own = self._last_self
        if own and not self.active_hand:
            if (
                own.landing_code != own.code
                and own.code in own.pre_discard
                and len(own.pre_discard) == self.expected + 1
            ):
                self.hand.rest = list(own.pre_discard)
                self.hand.rest.remove(own.code)
                self.hand.heals.append(f)
                own.landing_code = own.code
            # A newly recognized historical discard may already be followed
            # by a complete standing hand in the current frame.
            if f > own.confirmed or f == self.hand.repair_frame:
                self.hand.heal(f, visible, self.expected, own.code)
        if self.table.plays:
            latest = self.table.plays[-1]
            if f - latest.confirmed <= 1:
                self._alert(latest, f)
        for seat in SEATS:
            reads = [
                d
                for d in zones["meld"]
                if d.tile.get("seat") == seat
                and d.code
                and d.p >= STRONG
                and d.tile["seat_score"] >= 0.8
            ]
            self._meld(f, seat, reads, strips[seat], visible)
        last = self.table.plays[-1] if self.table.plays else None
        can_draw = (
            not last
            or (last.seat == 3 and last.taken is None)
            or bool(self._actor(f, "draw", 0, last.first))
        )
        if self._last_self is not own and self._last_self is not None:
            self.hand.heal(f, visible, self.expected, self._last_self.code)
        if self.active_hand and len(visible) == self.expected:
            # A missed river can also be closed by a stable post-motion
            # hand and an independent actor observation.
            left = Counter(d.code for d in visible)
            gone = Counter(self.active_hand) - left
            if (
                gone.total() == 1
                and self.trace
                and self.trace[f - 1]["visible"] == _cards(left)
                and self._actor(f, "discard", 0, self._trigger["start_frame"] if self._trigger else f)
            ):
                self.hand.discard(f, next(iter(gone)))
                self._trigger = None
                self._drawn = False
        if f != self.hand.last_discard:
            # During dealing and sorting the edge may change repeatedly.
            # The first player can still act on a fully observed hand.
            self.hand.observe(f, visible, self.expected, can_draw,
                              allow_partial=bool(self.table.plays))
        if self.active_hand and not self._drawn and self.hand.reason != "self claim":
            self.wall_remaining = max(0, self.wall_remaining - 1)
            self._drawn = True
        if self.active_hand or self.packs or self.hand.last_discard >= 0:
            self.hand.opening_complete = True
        result = self._decision(f, pixels=image_bgr is not None)
        self.trace[f] = {
            "live": result,
            "hand_tracks": [d.track for d in zones["hand"]],
            "visible": sorted(d.code for d in visible),
            "resting": tuple(self.standing_hand),
            "active": tuple(self.active_hand),
            "detections": len(zones["hand"]),
            "alerts": len(self.live_calls),
            "states": dict(
                Counter(
                    t.get("state", "clear")
                    for t in raw_frame_obs["tiles"]
                    if t["zone"] == "hand" and t.get("seat", 0) == 0
                )
            ),
        }
        return result


def _final_face(pool):
    if not pool.votes:
        return None
    face, mass = pool.votes.most_common(1)[0]
    return face if mass >= 0.9 and mass >= 0.65 * pool.votes.total() else None


def smooth_offline(engine, frames=None):
    """Reconcile a finished trace. 'frames' selects output samples only.

    In reverse time a landing fixes the *preceding* hand until the preceding
    draw/claim. Stop collecting resting hands before the next action. No
    reconstructed face, snapshot or decision is assigned back to the engine.
    """
    from dataclasses import replace

    trace = engine.trace
    final = [_final_face(pool) for pool in engine.vision.pools]
    observations = {}
    for j, row in reversed(trace.items()):
        observations[j] = tuple(sorted(final[k] for k in row["hand_tracks"] if final[k]))
    slots = []
    for slot in engine.table.plays:
        face = _final_face(slot.face) or slot.code
        slots.append(replace(slot, code=face))
    # An exposed group sometimes proves the viewer's hidden discard
    # even though that tile was never visible in the river. It must not
    # contribute a second public copy.
    slots.extend(replace(s) for s in engine.hidden_discards)
    slots.sort(key=lambda s: s.first)
    packs = []
    for p in engine.packs:
        group = tuple(sorted(final[k] for k in p.tracks if final[k]))
        if len(group) != len(p.group) or not _legal(group) or (p.source and p.source.code not in group):
            group = p.group
        start = p.start
        if p.source:
            contacts = [
                a["contact"]
                for a in engine.vision.actions
                if a["kind"] == "claim_river_to_meld"
                and a["seat"] == p.seat
                and p.source.first < a["contact"] <= p.confirmed
            ]
            start = min([start, *contacts])
            for s in slots:
                if s.first == p.source.first and s.seat == p.source.seat:
                    s.taken = start
                    s.code = p.source.code
        packs.append(replace(p, group=group, start=start))

    def consensus(start, stop, size):
        votes = Counter()
        for j in range(start, stop):
            direct = tuple(trace[j]["visible"])
            for h in (observations[j], direct):
                if len(h) == size and max(Counter(h).values()) <= 4:
                    votes[h] += 1
        return votes.most_common(1)[0] if votes else ((), 0)

    results = []
    for f in trace if frames is None else frames:
        melds = [[] for _ in SEATS]
        for p in packs:
            if p.start <= f:
                melds[p.seat].append(p.group[:3] if p.upgrade and f < p.upgrade else p.group)
        size = 14 - 3 * len(melds[0])
        hand = trace[f]["active"]
        pre, weight = consensus(max(0, f - WINDOW + 1), f + 1, size)
        if pre and (len(hand) != size or (weight >= 4 and trace[f]["live"]["reason"] != "self claim")):
            hand = pre
        landing = next((s for s in slots if s.first > f), None)
        if (
            landing
            and landing.seat == 0
            and (landing.first - f <= 2 * WINDOW or landing.taken == landing.first)
        ):
            stop = min(
                [s.first for s in slots if s.first > landing.first]
                + [engine.last + 1, landing.first + 2 * WINDOW]
            )
            post, strength = consensus(landing.first, stop, size - 1)
            if post and (len(hand) != size or (strength >= 4 and landing.code not in hand)):
                hand = tuple(sorted((*post, landing.code)))
            elif not trace[f]["active"]:
                # Use a partial post view only if the one missing draw
                # can be solved from the pre-discard base by conservation.
                old = Counter(trace[f]["resting"])
                if old[landing.code] and old.total() == size - 1:
                    survivors = old - Counter([landing.code])
                    votes = Counter()
                    for j in range(f + 1 if landing.taken == landing.first else landing.first, stop):
                        diff = Counter(trace[j]["visible"]) - survivors
                        if diff.total() == 1:
                            votes.update(diff)
                    if votes and votes.most_common(1)[0][1] >= 2:
                        hand = tuple(_cards(old + Counter([votes.most_common(1)[0][0]])))
        if not hand:
            hand = trace[f]["resting"]
        present = [s for s in slots if s.first <= f and (s.taken is None or f < s.taken)]
        view = project_board(hand, melds, present)
        results.append({"deadline_frame": f, "view": view, "discard": _policy(view)})
    return results

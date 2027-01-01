"""Opt-in, forward-only reconciliation for long Changsha games."""
from collections import Counter, deque
from typing import NamedTuple

import numpy as np

from .engine import STRONG, WINDOW, _cards, _takes, vision
from .kongs import KongEngine
from .recovery import LOST


class LongGameEngine(KongEngine):
    class _Sample(NamedTuple):
        frame: int
        group: tuple
        support: int
        public: bool
        edge: tuple
        reads: tuple

    def __init__(self, **options):
        super().__init__(**options)
        self._source = None
        self._samples = deque(maxlen=2 * WINDOW)
        self._pickup = self._contribution = None
        self._late = self._late_match = None
        self._unconfirmed = set()
        self._reveals = set()
        self._edge_codes = set()
        self._positions = {}

    def step(self, frame_idx, image_bgr, raw_frame_obs):
        was_active = bool(self.active_hand)
        result = super().step(frame_idx, image_bgr, raw_frame_obs)
        # A contact before activation cannot end the turn just opened.
        if self.active_hand and not was_active and self.vision.actions:
            last = self.vision.actions[-1]
            if (last["frame"] == frame_idx and last["seat"] == 0
                    and last["kind"] == "discard" and last["contact"] < frame_idx):
                self.vision.actions.pop()

        # Retain positions even when an exposed id was already excluded
        # by the inherited visible filter.
        if self.melds[0]:
            own = {c for group in self.melds[0] for c in group}
            spots = {}
            for t in raw_frame_obs["tiles"]:
                code = t.get("code")
                if (code not in own or t.get("seat", 0) != 0
                        or t.get("zone") not in ("hand", "meld") or t.get("quad") is None
                        or t.get("state", "clear") != "clear" or (t.get("confidence", 1) or 0) < STRONG
                        or t.get("status") in ("moving", "lost", "deleted", "missing", "predicted")
                        or any(j > frame_idx for j in t.get("read_frames", ()))
                        or self.exposed[t.get("id"), code] < 2):
                    continue
                spots.setdefault(code, []).append(np.float32(t["quad"]).mean(0))
            for code, centres in spots.items():
                self._positions[code] = (self.vision.images[-1][2], np.array(centres))
        return result

    def _public(self):
        return Counter(c for side in self.melds for group in side for c in group)

    def _commit(self, f, seat, group, slot, start, tracks, used=None, provisional=False):
        if max((self._public() + Counter(group)).values()) > 4:
            return
        super()._commit(f, seat, group, slot, start, tracks, used, provisional)

    def _guard_upgrades(self, seat, reads, strips, hand):
        # The base decoder upgrades in place, bypassing _commit. Mask just
        # the impossible fourth observation, including its strip equivalent.
        public = self._public()
        blocked = {g[0] for g in self.melds[seat]
                   if len(g) == 3 and len(set(g)) == 1 and public[g[0]] >= 4}
        if not seat:
            # Disallow impossible concealed quads before KongEngine can
            # enter the supplement state following a rejected commit.
            blocked.update(c for c, n in Counter(self.active_hand).items() if n == 4 and public[c])
            hand[:] = [d for d in hand if public[d.code] < 4]
        if blocked:
            seen = Counter()
            keep = []
            for d in reads:
                seen[d.code] += 1
                if d.code not in blocked or seen[d.code] <= 3:
                    keep.append(d)
            reads = keep
            strips = [g for g in strips if not (len(g) == 4 and g[0] in blocked)]
        # A provisional opponent pack can also be replaced in place by
        # a complete strip. Charge the replacement against the other packs.
        if seat and self.melds[seat] and strips:
            pack = next(p for p in reversed(self.packs) if p.seat == seat)
            if pack.provisional:
                others = public - Counter(pack.group)
                strips = [g for g in strips if len(g) != 3 or
                          max((others + Counter(g)).values()) <= 4]
        return reads, strips

    def _alert(self, slot, f):
        plays = self.table.plays
        prev = plays[-2] if len(plays) > 1 else None
        if plays and plays[-1] is not slot:
            prev = plays[-1]
        if (prev and prev.taken is None and prev.empty is None
                and slot.seat != (prev.seat + 1) % 4
                and self.returned is None
                and not self._actor(f, "claim_river_to_meld", since=prev.first)
                and not self._actor(f, "discard", slot.seat, slot.first - WINDOW)):
            return
        super()._alert(slot, f)

    def _landings(self, f, touched):
        opening = not self.table.plays and not self.active_hand
        # Re-entry has its own ordered, non-alerting reconstruction.
        prev = self.table.plays[-1] if self.table.plays else None
        reentry = f if self.away >= LOST else self.returned
        recovering = (prev and prev.taken is None and reentry is not None and f - reentry < WINDOW
                      and not self._actor(f, "claim_river_to_meld", since=prev.first))
        new = [s for s, d in touched if s.confirmed is None and (s.code or d.tile.get("code"))
               and not (recovering and s.first < reentry + 3)]
        self._unconfirmed = {s for s in self._unconfirmed
                             if s.confirmed is None and f - s.last < WINDOW}
        self._unconfirmed.update(new)
        self._reveals = {s for s in self._reveals if s.confirmed is None and f - s.last < WINDOW}
        for s in new:
            for other in self._unconfirmed:
                if other is not s and abs(other.first - s.first) <= WINDOW // 2:
                    self._reveals.update((s, other))
        kept = []
        for s, d in touched:
            if s.confirmed is None:
                seat = self._seat(s, f)
                if opening and (seat == 0 or d.tile.get("seat") == 0):
                    if not self._actor(f, "discard", 0, s.first - WINDOW):
                        continue
                if s in self._reveals and not self._actor(f, "discard", seat, s.first - WINDOW):
                    continue
            kept.append((s, d))
        super()._landings(f, kept)

    def _undo_sort(self, f, hand):
        if (len(self.table.plays) != 1 or self.packs or self.active_hand or len(hand) != 13
                or any(d.tile["state"] != "clear" for d in hand)):
            return
        slot = self.table.plays[0]
        cards = Counter(d.code for d in hand)
        if (slot.seat != 0 or slot.taken is not None or slot.empty is None
                or not slot.confirmed <= slot.empty <= f <= slot.confirmed + WINDOW
                or not cards[slot.code] or max(cards.values()) > 4
                or self._actor(f, "claim_river_to_meld", since=slot.first)):
            return
        self.table.plays.clear()
        if slot in self.table.slots:
            self.table.slots.remove(slot)
        self._last_self = None
        self.wall_remaining += 1
        self.hand = type(self.hand)()
        self.hand.opening = cards
        self.hand.rest = _cards(cards)
        self.away = 0
        self.returned = None

    def _mark(self, detections, *, boundary=False):
        # step() already excludes (id, face) pairs witnessed twice in meld.
        # A confirmed contribution is conclusive even on its first frame.
        for d in detections:
            if getattr(d, "ident", None) is None:
                continue
            key = (d.ident, d.code)
            self.exposed[key] = max(2, self.exposed[key])
            if boundary:
                self._edge_codes.add(d.code)

    @staticmethod
    def _split(hand, remaining, need):
        """Reserve concealed multiplicity and assign excess from the meld end."""
        budget = (Counter(d.code for d in hand) - remaining) & need
        exposed, concealed = [], []
        for d in sorted(hand, key=lambda d: d.x):
            if budget[d.code]:
                exposed.append(d)
                budget[d.code] -= 1
            else:
                concealed.append(d)
        return exposed, concealed

    def _at_exposure(self, d):
        if d.code not in self._positions:
            return False
        anchors, centres = self._positions[d.code]
        current = self.vision.images[-1][2]
        if anchors and current:
            reg = vision.register(anchors, current)
            if reg.registration_valid:
                centres = vision.table.project(reg.H, centres)
        width = max(1., float(np.ptp(d.quad[:, 0])))
        return np.linalg.norm(centres - d.quad.mean(0), axis=1).min() < .4 * width

    def _peel(self, reads, hand):
        # This is the actual visible list passed by CompanionEngine.step,
        # before SelfHand.observe, motion closure, the decision and the trace.
        if not self.melds[0] or not hand:
            return
        if self.hand.reason == "self claim" and self.active_hand:
            moved, _ = self._split(hand, Counter(self.active_hand), Counter(self.melds[0][-1]))
            self._mark(moved, boundary=True)
        # Track births after a pan can belong to the separated ledge on
        # the left. Never blanket-filter a pung's fourth copy.
        budget = Counter(c for g in self.melds[0] for c in g) - Counter(d.code for d in reads)
        row = sorted((d for d in hand if d.quad is not None), key=lambda d: d.x)
        for i, d in enumerate(row):
            if budget[d.code] <= 0 or not (d.code in self._edge_codes or d.code in self._positions):
                continue
            width = max(1., float(np.ptp(d.quad[:, 0])))
            # Without registration, require both separation from the hand
            # and adjacency to a visible exposed tile. A gap alone could be
            # the new, detached fourth copy.
            separated = i + 1 < len(row) and row[i + 1].x - d.x > 1.6 * width
            adjacent = d.code in self._edge_codes and separated and any(
                r.quad is not None and np.linalg.norm(r.quad.mean(0) - d.quad.mean(0)) < 1.7 * width
                for r in reads)
            if self._at_exposure(d) or adjacent:
                self._mark([d], boundary=True)
                budget[d.code] -= 1
        hand[:] = [d for d in hand if self.exposed[d.ident, d.code] < 2]

    def _options(self, slot, rest):
        public = self._public()
        options = [(g, used) for g, used in _takes(slot.code, 0, slot.seat)
                   if used <= rest and max((public + Counter(g)).values()) <= 4]
        # Apply the same pung/chi guards before and after the next discard.
        return [(g, used) for g, used in options if len(g) == 3 and
                (rest[slot.code] == 2 if len(set(g)) == 1 else len(options) == 1)]

    def _claim_motion(self, f, slot):
        # A distant slot may never yield a clear view of its empty position.
        # Keep both motions tied to this discard, even across a camera pan.
        if slot is not self._source:
            self._source = slot
            self._pickup = self._contribution = None
            self._samples.clear()
        self._pickup = self._actor(f, "claim_river_to_meld", 0, slot.first) or self._pickup
        contribution = self._actor(f, "contribute_hand_to_meld", 0, slot.first)
        if slot.empty is None:
            contribution = contribution or self._contribution
        self._contribution = contribution
        return bool(self._pickup and contribution)

    def _claim_start(self, slot, limit):
        if slot.empty is not None:
            return slot.empty
        contact = self._pickup["contact"] if self._pickup else limit
        return max(slot.first + 1, min(contact, limit))

    def _claim(self, f, reads, hand):
        slot = self.table.plays[-1] if self.table.plays else None
        if (not slot or not slot.seat or slot.taken is not None or self.active_hand
                or len(self.standing_hand) != self.expected or len(self.melds[0]) >= 4):
            return False
        motion = self._claim_motion(f, slot)
        witnessed = slot.empty is not None
        window = WINDOW if witnessed else 2 * WINDOW
        rest = Counter(self.standing_hand)
        known = Counter(c for g in self.melds[0] for c in g)
        extra = Counter(d.code for d in reads) - known
        for group, used in self._options(slot, rest):
            pung = len(set(group)) == 1
            need, remaining = Counter(group), rest - used
            edge, left = self._split(hand, remaining, need)
            # One physical id can straddle both zones in an anonymous input.
            ids = {d.ident for d in reads}
            support = ((extra + Counter(d.code for d in edge if d.ident not in ids)) & need).total()
            if not (pung and support == 3) and not Counter(d.code for d in left) <= remaining:
                continue
            linked = any(d.code == slot.code and d.ident in slot.ids for d in reads + edge)
            separated = (edge and left and all(d.quad is not None for d in edge + left)
                         and left[0].x - edge[-1].x > 1.6 * np.ptp(edge[-1].quad[:, 0]))
            public = support == 3 or linked or bool(extra & need) or bool(separated)
            if support >= 2 and (public or (self._pickup and all(d.quad is None for d in edge))):
                faces = tuple(d for d in reads if d.code in need)
                self._samples.append(self._Sample(f, group, support, public, tuple(edge), faces))
            samples = [s for s in self._samples if s.group == group and f - s.frame < window]
            # An unchanged pair in the standing row is not independent
            # evidence. Without motion require repeated new public faces.
            full = any(s.support == 3 for s in samples)
            supported = motion and (full or len(samples) >= 2)
            if witnessed:
                ready = supported or sum(s.public for s in samples) >= 2
                provisional = full or self._pickup or linked or separated
            else:
                ready = supported and slot.last < f
                # Only the upstream seat can pass an ordinary draw to us.
                provisional = self._pickup or (support == 3 and slot.seat in (1, 2))
            if not ready:
                # Keep a crossing face out of SelfHand.observe without
                # permanently marking its id before the claim is confirmed.
                if (provisional and edge and samples and samples[-1].frame == f
                        and not self._actor(f, "draw", 0, slot.first)):
                    hand[:] = left
                    return True
                continue
            start = self._claim_start(slot, samples[0].frame)
            self._commit(f, 0, group, slot, start,
                         tuple(d.track for d in reads + edge if d.code in need), used)
            for sample in samples:
                self._mark(sample.reads)
                self._mark(sample.edge, boundary=True)
            self._mark(edge, boundary=True)
            hand[:] = left
            return True
        return False

    def _landing(self, slot, f):
        if slot.seat == 0:
            self._late = self._late_match = None
            prev = self.table.plays[-1] if self.table.plays else None
            if (prev and prev.seat and prev.taken is None
                    and not self.active_hand and len(self.standing_hand) == self.expected
                    and len(self.melds[0]) < 4):
                motion = self._claim_motion(f, prev)
                skipped = prev.seat in (1, 2)
                if prev.empty is not None or (prev.last < f and (skipped or motion)):
                    before = Counter(self.standing_hand)
                    if self._options(prev, before):
                        self._late = (prev, slot, before, self._claim_start(prev, slot.first))
        super()._landing(slot, f)

    def _repair(self, f, reads, hand):
        source, following, before, start = self._late
        if (source.taken is not None or self.active_hand or self.expected != before.total()
                or (source.empty is None and source.last == f)
                or self._last_self is not following
                or self._actor(f, "draw", 0, following.first)
                or self._actor(f, "claim_river_to_meld", 0, following.first)):
            self._late = None
            return False
        matches = []
        for group, used in self._options(source, before):
            if not (before - used)[following.code]:
                continue
            remaining = before - used - Counter([following.code])
            edge, left = self._split(hand, remaining, Counter(group))
            if Counter(d.code for d in left) == remaining:
                matches.append((group, used, edge, left))
        if len(matches) != 1:
            self._late_match = None
            return False
        group, used, edge, left = matches[0]
        match = (group, following.code)
        if self._late_match != (f - 1, match):
            self._late_match = (f, match)
            return False
        # Replay the two hand transitions now, without publishing a play
        # for the intervening turn or rewriting any earlier frame.
        self.hand.rest = _cards(before)
        self._commit(f, 0, group, source, start,
                     tuple(d.track for d in reads + edge if d.code in group), used)
        self.hand.discard(following.confirmed, following.code)
        self.hand.heals.append(f)
        self.wall_remaining += 1  # the following play did not require a draw
        self._mark(edge, boundary=True)
        hand[:] = left
        self._late = self._late_match = None
        return True

    def _meld(self, f, seat, reads, strips, hand):
        reads, strips = self._guard_upgrades(seat, reads, strips, hand)
        if seat:
            return super()._meld(f, seat, reads, strips, hand)
        self._undo_sort(f, hand)
        self._peel(reads, hand)
        old = len(self.melds[0])
        repaired = self._late and self._repair(f, reads, hand)
        if not repaired and not self._late and not self._claim(f, reads, hand):
            super()._meld(f, seat, reads, strips, hand)
        if len(self.melds[0]) > old:
            self._mark(d for d in reads if d.code in self.melds[0][-1])
            self._peel(reads, hand)
        self._visible = Counter(d.code for d in hand)

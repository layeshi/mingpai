"""Opt-in causal recovery after losing both the hand and the river."""
from collections import Counter, defaultdict

from .engine import CompanionEngine, SelfHand, STRONG, WINDOW

LOST = 8


class RecoveryHand(SelfHand):
    def heal(self, f, visible, size, discard):
        # A historical discard can be recognized after the concealed hand
        # is already fully visible. Do not blank that hand for one frame.
        if (f == self.repair_frame and len(self.pre_miss) == size and len(visible) == size
                and discard not in self.pre_miss and Counter(d.code for d in visible) == Counter(self.pre_miss)):
            self.observe(f, visible, size, can_draw=False, allow_partial=False)
            return
        super().heal(f, visible, size, discard)


class RecoveryEngine(CompanionEngine):
    def __init__(self, **options):
        super().__init__(**options)
        self.hand = RecoveryHand()
        self.away = 0
        self.returned = None
        self.recovered = []
        self._hand_visible = False

    def step(self, frame_idx, image_bgr, raw_frame_obs):
        self._hand_visible = any(t.get("seat") == 0 and t["zone"] == "hand"
                                 and t.get("state") == "clear" and t.get("code")
                                 for t in raw_frame_obs["tiles"])
        return super().step(frame_idx, image_bgr, raw_frame_obs)

    def _recover(self, f, touched):
        # Count physical copies by seat. Reappearing old IDs or new IDs alone
        # do not imply a discard. Require stable views and normal turn order.
        present = defaultdict(list)
        for slot, d in touched:
            t = d.tile
            if (t["state"] == "clear" and d.p >= STRONG and d.code and slot.code == d.code
                    and t.get("seat") in range(4) and t["seat_score"] >= .8 and t["zone_score"] >= .8
                    and slot.hits >= 2 and slot.votes[t["seat"]] >= 1.6):
                present[t["seat"], d.code].append(slot)
        known = Counter((s.seat, s.code) for s in self.table.plays if s.taken is None)
        added = {}
        for (seat, code), slots in present.items():
            if len(slots) <= known[seat, code]:
                continue
            candidates = [s for s in slots if s.confirmed is None and s.first >= self.returned]
            if candidates:
                added.setdefault(seat, []).append(max(candidates, key=lambda s: s.hits))
        while added:
            last = self.table.plays[-1]
            if last.taken is not None or last.empty is not None:
                break
            seat = (last.seat + 1) % 4
            options = added.pop(seat, [])
            if len(options) != 1:
                break
            slot, = options
            slot.seat = seat
            # The response window may already be closed. This is a repair,
            # never an invitation to claim an old discard.
            slot.alerted = True
            self._landing(slot, f)
            if seat == 0:
                self.hand.repair_frame = f
            self.recovered.append((f, seat, slot.code))

    def _landings(self, f, touched):
        last = self.table.plays[-1] if self.table.plays else None
        if last and (last.taken is not None or self._actor(f, "claim_river_to_meld", since=last.first)):
            # The last river tile can leave the table during a perfectly
            # visible claim. Its successor is a live discard, not a repair.
            self.away = 0
            self.returned = None
            return super()._landings(f, touched)
        if not self.table.plays:
            # Moving tiles during the deal can traverse the river for several
            # frames, even with a clear face. Before seeing the initial hand,
            # corroborate a supposed own discard with an independent motion.
            if not self.standing_hand and not self.active_hand:
                touched = [
                    (s, d) for s, d in touched
                    if d.tile["state"] == "clear" and (
                        d.tile.get("seat") != 0 or self._actor(f, "discard", 0, s.first - WINDOW))
                ]
        if not touched and not self._hand_visible and self.table.plays and self.hand.opening_complete:
            self.away += 1
        else:
            if self.away >= LOST:
                self.returned = f
            self.away = 0
        if self.returned is not None:
            # Only treat tracks that appeared during re-entry as history.
            # Later landings must still be eligible for live responses.
            first = self.returned
            if f - first < WINDOW:
                self._recover(f, [(s, d) for s, d in touched if s.first < first + 3])
                touched = [(s, d) for s, d in touched if s.first >= first + 3]
            else:
                self.returned = None
        super()._landings(f, touched)

"""Visual cs-v1 supplements, using only recognized tiles and the current hand."""
from collections import Counter

import numpy as np

from .engine import CODES, _cards, _legacy_hu, _takes
from .recovery import RecoveryEngine


def open_possible(rest, packs):
    """The cs-v1 OPEN action requires ready() after removing the four-tile group."""
    if len(rest) + 3 * len(packs) != 13:
        return True  # incomplete evidence cannot rule out a lock
    owned = Counter(rest)
    for group in packs:
        owned.update(group)
    if any(n > 4 for n in owned.values()):
        return True
    return any(owned[c] < 4 and _legacy_hu([*rest, c], packs) for c in CODES)


def aligned_fourth(triple, other):
    """A fourth equal face must extend the row, not just sit near the same end."""
    if len(triple) != 3 or other.quad is None or any(d.quad is None for d in triple):
        return False
    a, b, c = [d.quad.mean(0) for d in sorted(triple, key=lambda x: x.x)]
    pitch = np.linalg.norm(c-a)/2
    if pitch < 8 or np.linalg.norm(b-(a+c)/2) > .18*pitch:
        return False
    p = other.quad.mean(0)
    return min(np.linalg.norm(p-(2*c-b)), np.linalg.norm(p-(2*a-b))) < .28*pitch


class KongEngine(RecoveryEngine):
    """B10 still abstains with an own kong. Calls depend on a separate lock check."""

    def __init__(self, **options):
        super().__init__(**options)
        self.uncertain_lock = False
        self.kong_hint = None
        self._choice = None
        self._visible = Counter()

    def _calls_locked(self):
        return self.locked and self.uncertain_lock

    def _supplement(self, rest):
        self.hand.rest = sorted(rest)
        self.hand.active = []
        self.hand.tracks.clear()
        self.hand.pending.clear()
        self.hand.pre_miss = []
        self.hand.edge = None
        self._drawn = False
        self._trigger = None
        self.locked = True
        self.uncertain_lock |= open_possible(rest, self.melds[0])

    def _commit(self, f, seat, group, slot, start, tracks, used=None, provisional=False):
        old = self.standing_hand.copy()
        count = len(self.packs)
        super()._commit(f, seat, group, slot, start, tracks, used, provisional)
        if seat or not slot or len(self.packs) == count:
            return
        if len(group) == 3 and len(set(group)) == 1 and old.count(group[0]) == 3:
            # When the receiver held all three copies, the first visible
            # triple may still be in transit to a four-tile supplement.
            self._check_upgrade_until = max(self._check_upgrade_until, f + 1)
        elif len(group) == 4:
            take = Counter({group[0]: 3})
            if take <= Counter(old):
                self._supplement(_cards(Counter(old)-take))
            else:
                self.uncertain_lock = True

    def _meld(self, f, seat, reads, strips, hand):
        if seat:
            return super()._meld(f, seat, reads, strips, hand)
        active = Counter(self.active_hand)
        before = [tuple(g) for g in self.melds[0]]
        # A fourth face on the boundary is sometimes classified as a hand
        # tile. Require four simultaneous faces and the normal two-frame
        # upgrade check below. An already exposed quad leaves zero free copies.
        for group in before:
            if len(set(group)) != 1:
                continue
            code = group[0]
            triple = [d for d in reads if d.code == code]
            for d in list(hand):
                if d.code != code:
                    continue
                if len(group) == 4:
                    hand.remove(d)
                elif active[code] == 1 and d.p >= .99 and aligned_fourth(triple, d):
                    reads = [*reads, d]
                    hand.remove(d)
                    break
        if self.hand.reason == "self claim" and active:
            # A newly exposed tile can still be assigned to the hand zone.
            # There is no intervening draw between a claim and its discard.
            moved = set(before[-1]) if before else set()
            hand[:] = [d for d in hand if d.code not in moved or active[d.code]]
        self._visible = Counter(d.code for d in hand)
        last = self.table.plays[-1] if self.table.plays else None
        if (last and last.seat in (1, 2) and last.empty is not None and last.taken is None
                and not active and self.standing_hand.count(last.code) == 2 and len(before) < 4
                and self._actor(f, "claim_river_to_meld", 0, last.first)
                and self._actor(f, "contribute_hand_to_meld", 0, last.first)):
            # A non-upstream discard cannot be used for a run. Two matching
            # exposures on consecutive frames corroborate the two own copies.
            pair = [d for d in reads if d.code == last.code]
            if (len(pair) == 2 and any(d.ident in last.ids for d in pair)
                    and not self._visible[last.code] and self.meld_history[0]
                    and self.meld_history[0][-1][1][last.code] >= 2):
                self._commit(f, 0, (last.code,)*3, last, last.empty,
                             tuple(d.track for d in pair), Counter({last.code:2}))
                return
        if (last and last.seat == 3 and last.empty is not None and last.taken is None
                and not active and len(self.standing_hand) == self.expected and len(before) < 4
                and self._actor(f, "claim_river_to_meld", 0, last.first)
                and self._actor(f, "contribute_hand_to_meld", 0, last.first)):
            rest = Counter(self.standing_hand)
            options = [(g, used) for g, used in _takes(last.code, 0, 3) if used <= rest]
            if len(options) == 1:
                group, used = options[0]
                history = self.meld_history[0]
                known = Counter(c for g in before for c in g)
                corroborated = any(d.code in used and not known[d.code] and history
                                   and history[-1][1][d.code] for d in reads)
                if len(set(group)) > 1 and corroborated and rest - used == self._visible:
                    self._commit(f, 0, group, last, last.empty, tuple(d.track for d in reads), used)
                    return
        # An own draw may supply all four copies. No river slot is consumed.
        for code, count in active.items():
            if count != 4 or self._visible[code] or len(before) == 4:
                continue
            quad = (code,) * 4
            direct = [d.track for d in reads if d.code == code]
            if len(direct) != 4 and quad not in strips:
                continue
            previous = [j for j, sample, lines in self.meld_history[0]
                        if f-2 <= j < f and (sample[code] == 4 or quad in lines)]
            if previous:
                self._commit(f, 0, quad, None, previous[0], tuple(direct))
                self._supplement(_cards(active-Counter(quad)))
                return
        super()._meld(f, seat, reads, strips, hand)
        for old, new in zip(before, self.melds[0]):
            if len(old) == 3 and len(new) == 4:
                if active[old[0]] == 1:
                    self._supplement(_cards(active-Counter([old[0]])))
                else:
                    self.uncertain_lock = True

    def _decision(self, f, *, pixels=False):
        self.kong_hint = None
        groups = self.melds[0]
        cards = Counter(self.active_hand)
        if (not cards or self.hand.reason == "self claim" or self._calls_locked()
                or self.wall_remaining <= 0 or _legacy_hu(self.active_hand, groups)):
            self._choice = None
            return super()._decision(f, pixels=pixels)
        pungs = {g[0] for g in groups if len(g) == 3 and len(set(g)) == 1}
        options = sorted(c for c,n in cards.items() if n == 4 or (n == 1 and c in pungs))
        if not options:
            self._choice = None
        else:
            tile = options[0]
            if not self._choice or self._choice[0] != tile:
                # Seeing an entire hand again after a long absence cannot
                # establish that the player has not already offered an upgrade.
                timely = any(len(self.trace.get(j, {}).get("visible", ())) >= self.expected - 1
                             for j in range(f-3, f))
                self._choice = (tile, f, timely)
            age = f - self._choice[1]
            if self._choice[2] and age < 3 and self._visible[tile] == cards[tile]:
                self.kong_hint = dict(tile=tile, form="upgrade" if tile in pungs else "hand")
            # If the hand remains intact after the option, resume normal B10.
            # A hand already moving to the exposed row must not receive it.
            if not self._choice[2] or age < 3 or self._visible != cards:
                self._check_upgrade_until = max(f, self._check_upgrade_until)
        return super()._decision(f, pixels=pixels)

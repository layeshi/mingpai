"""V15. Reconcile independently observed positions, never clip a tile count."""

import itertools

import numpy as np
from action_memory import key, readable
from melds import public_face
from river_stay import RiverInventory
from taken import AnchoredReadings, Departure


def geometry(tile, direction=(1, 0)):
    q = np.asarray(tile["quad"], dtype=float)
    a, b, c, d = q
    edges = [(b + c - a - d) / 2, (c + d - a - b) / 2]
    along = max(edges, key=lambda v: abs(v @ direction) / max(1, np.linalg.norm(v)))
    return q.mean(0), along if along[0] > 0 else -along


def neighbour(left, right):
    """How many pitches to the right? Permit one missed detection."""
    delta = np.mean(right["quad"], axis=0) - np.mean(left["quad"], axis=0)
    if delta[0] <= abs(delta[1]):
        return None
    p, u = geometry(left, delta)
    q, v = geometry(right, delta)
    step = (u + v) / 2
    norm = step @ step
    if norm < 16 or u @ v < 0.8 * norm:
        return None
    delta = q - p
    pitch = (step @ delta) / norm
    n = round(pitch)
    if n not in (1, 2) or abs(pitch - n) > 0.34:
        return None
    if np.linalg.norm(delta - pitch * step) > 0.30 * np.sqrt(norm):
        return None
    return n


class OwnStrip:
    """Learn the wearer's displayed order from complete, simultaneous pack views."""

    def __init__(self):
        self.reference = None
        self.last = set()

    def check(self, row, packs):
        if not packs:
            self.reference = None
            return {}
        known = {v["id"]: (p.number, v["code"]) for p in packs for v in p.witnesses}
        signature = tuple(
            (p.number, p.codes) for p in sorted(packs, key=lambda p: p.number)
        )
        if self.reference and self.reference[0] != signature:
            self.reference = None
        visible = sorted(
            (
                t
                for t in row["tiles"]
                if t["seat"] == 0
                and readable(t)
                and t["zone"] in ("meld", "hand")
                and t["state"] == "clear"
                and (t.get("confidence") or 0) >= 0.90
            ),
            key=lambda t: sum(x for x, _ in t["quad"]),
        )
        displayed = [
            t
            for t in visible
            if t["zone"] == "meld"
            and t["id"] in known
            and t["code"] == known[t["id"]][1]
        ]
        if len(displayed) == len(known):
            if all(neighbour(a, b) == 1 for a, b in itertools.pairwise(displayed)):
                self.reference = (
                    signature,
                    row["frame"],
                    [known[t["id"]] for t in displayed],
                    [t["id"] for t in displayed],
                )
            return {}
        if (
            not self.reference
            or len(visible) < 3
            or not any(t["zone"] == "meld" for t in visible)
        ):
            return {}
        _, frame, strip, ids = self.reference
        # Each solution aligns real observations to a single consecutive
        # portion of a previously observed row. Never fill in a missing face.
        choices = []
        for start, first in enumerate(visible):
            if first["zone"] != "meld" or first["zone_score"] < 0.70:
                continue
            for n, (_, name) in enumerate(strip):
                if name != first["code"]:
                    continue
                matched = [(first, n)]
                for t in visible[start + 1 :]:
                    step = neighbour(matched[-1][0], t)
                    if step is None:
                        break
                    slot = matched[-1][1] + step
                    if slot >= len(strip) or strip[slot][1] != t["code"]:
                        break
                    matched.append((t, slot))
                if len(matched) >= 3:
                    choices.append(matched)
        if not choices:
            return {}
        best = max(map(len, choices))
        possible = [m for m in choices if len(m) == best]
        certain = set.intersection(*({t["id"] for t, _ in m} for m in possible))
        return {
            t["id"]: {
                "pack": strip[n][0],
                "reference_frame": frame,
                "reference_id": ids[n],
                "anchor": possible[0][0][0]["id"],
                "support": [a["id"] for a, _ in possible[0]],
            }
            for t, n in possible[0]
            if t["id"] in certain and t["zone"] == "hand"
        }


class ReconciledInventory(RiverInventory):
    def __init__(self):
        super().__init__()
        self.strip = OwnStrip()
        self.isolated = set()
        self.departure = Departure()
        self.occupied = AnchoredReadings()
        self.removed = {}

    def _own(self, entries, confirmed, public, row):
        packs = [p for p in self.packs if p.seat == 0 and p.number not in self.disputes]
        shadow = self.strip.check(row, packs)
        # A separately confirmed hand track cannot be withdrawn just
        # because a different copy in the pack is briefly out of view.
        if self.hand_time is not None:
            for v in self.hand:
                if v["ms"] >= self.hand_time and v["id"] in shadow:
                    shadow.pop(v["id"])
        previous = self.strip.last
        self.strip.last = set(shadow)
        if shadow:
            for t in entries:
                i = t["id"]
                if i in shadow and i not in previous:
                    self._log(row, "pack_overlap", observation=t, **shadow[i])
            entries = [t for t in entries if t["id"] not in shadow]
            self.hand = [v for v in self.hand if v["id"] not in shadow]
        return super()._own(entries, confirmed, public, row)

    def _public(self, entries, confirmed, row):
        rejected = self.occupied.check(row, self.anchors, self.public)
        kept = []
        for item in entries:
            old = rejected.get(item["id"])
            if old and item["zone"] == "river" and item["code"] == old["code"]:
                if row["t_ms"] == old["ms"]:
                    self._log(
                        row,
                        "occupied_river",
                        observation=item,
                        origin=old["origin"],
                        references=old["references"],
                    )
                continue
            kept.append(item)
        public = super()._public(kept, confirmed, row)
        now = row["t_ms"]
        for i, (src, start) in list(self.removed.items()):
            if now - start > 3000:
                del self.removed[i]
                continue
            # Normal two-frame confirmation may restore the removed track.
            # Only report the reversal once the original region is observed.
            back = next(
                (
                    v
                    for v in public
                    if v["id"] == i and key(v) == key(src) and v["ms"] == now
                ),
                None,
            )
            if back:
                self._log(row, "source_restored", removed=src, observation=back)
                del self.removed[i]
        transfer = self.departure.step(row, public)
        if transfer:
            src = transfer["removed"]
            i, where = src["id"], key(src)
            public.remove(src)
            self.public[where].remove(src)
            if not self.public[where]:
                del self.public[where]
            self.anchors.pop(i, None)
            self.slots.pop(i, None)
            self.offers.pop(i, None)
            self.removed[i] = (src, now)
            self._log(row, "source_vacated", **transfer)
        self._isolated(row, public)
        return public

    def _isolated(self, row, public):
        # A spurious face far above an otherwise coherent row can inherit
        # its seat. Compare only against a simultaneously visible set.
        if not self.packs:
            return
        current = {t["id"]: t for t in row["tiles"] if public_face(t)}
        for v in list(public):
            if v.get("pack") or not v["seat"] or v["zone"] != "meld":
                continue
            i, s = v["id"], v["seat"]
            t = current.get(i)
            if not t or v["frame"] != row["frame"] or t["zone_score"] >= 0.90:
                continue
            same = [
                p
                for p in self.packs
                if p.seat == s
                and p.ids <= current.keys()
                and all(current[j]["seat"] == s for j in p.ids)
            ]
            if not same:
                continue
            points = [geometry(current[j]) for p in same for j in sorted(p.ids)]
            pos, edge = geometry(t)
            pitch = float(np.median([np.linalg.norm(d) for _, d in points]))
            if pitch < 4 or np.linalg.norm(edge) < 1.6 * pitch:
                continue
            if min(np.linalg.norm(pos - q) for q, _ in points) < 4 * pitch:
                continue
            if any(
                j != i
                and a["seat"] == s
                and np.linalg.norm(geometry(a)[0] - pos) < 2 * pitch
                for j, a in current.items()
            ):
                continue
            public.remove(v)
            self.adjacent.pop(i, None)
            if i not in self.isolated:
                self._log(
                    row,
                    "isolated_meld",
                    observation=v,
                    reference_frame=row["frame"],
                    support=sorted(same[0].ids),
                    pack=same[0].number,
                )
            self.isolated.add(i)

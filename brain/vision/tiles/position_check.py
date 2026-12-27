"""V15C. Resolve overlapping positions from observed groups and table motion."""

from collections import Counter

from action_memory import evidence, key, readable
from landings import centre
from melds import public_face
from packs import alignment, pattern
from returning import distance
from river_stay import strong
from transfer_window import TransferInventory


def separate(packs, seat, code, tiles, row):
    """A chow and a pung may both contain the same name after a turn."""
    known = [p for p in packs if p.seat == seat and code in p.codes]
    if not any(p.codes == (code,) * 3 for p in known):
        return None
    chows = [p for p in known if pattern(p.codes) == "chow"]
    if len(chows) != 1:
        return None
    chow = chows[0]
    # Match two disjoint aligned triples. Keep the existing classification
    # only if each name is actually read at its own location.
    visible = [
        t
        for t in tiles
        if t["seat"] == seat
        and public_face(t)
        and readable(t)
        and t["zone_score"] >= 0.68
    ]
    copies = [t for t in visible if t["code"] == code]
    if len(copies) != 4:
        return None
    rest = [t for t in visible if t["code"] in chow.codes and t["code"] != code]
    if len(rest) != 2 or len({t["code"] for t in rest}) != 2:
        return None
    if alignment(copies) is not None:
        return None
    options = []
    for t in copies:
        a = rest + [t]
        b = [u for u in copies if u["id"] != t["id"]]
        if alignment(a) is not None and alignment(b) is not None:
            options.append((a, b))
    if len(options) != 1:
        return None
    result = []
    for group in options[0]:
        refs = sorted(
            [evidence(t, row) for t in group], key=lambda v: (v["code"], v["id"])
        )
        result.append(
            (
                seat,
                tuple(v["code"] for v in refs),
                refs,
                frozenset(v["id"] for v in refs),
            )
        )
    return result


class PositionInventory(TransferInventory):
    def __init__(self):
        super().__init__()
        self.sightings = {}
        self.early = {}
        self.inconclusive = {}
        self.just_taken = {}
        self.paired = set()
        self.calls_seen = {}
        self.independent = None

    def _groups(self, row):
        proposals = list(super()._groups(row))
        # A complete independently visible group can stand on its own even
        # when the take was missed. Do not infer the source from that group.
        if (
            not any(seat == 0 for seat, *_ in proposals)
            and self.full_start
            and self.played_ids
            and not any(p.seat == 0 for p in self.packs)
        ):
            own = [t for t in row["tiles"] if t["seat"] == 0 and public_face(t)]
            hand = [t for t in row["tiles"] if t["seat"] == 0 and t["zone"] == "hand"]
            if (
                len(own) == 3
                and 4 <= len(hand) <= 11
                and all(
                    readable(t)
                    and t["state"] == "clear"
                    and t["zone_score"] >= 0.82
                    and t["seat_score"] >= 0.9
                    and (t["confidence"] or 0) >= 0.95
                    for t in own
                )
                and pattern([t["code"] for t in own])
                and alignment(own) is not None
            ):
                w = row["size"][0]
                right = max(own, key=lambda t: centre(t, w)[0][0])
                left = min(hand, key=lambda t: centre(t, w)[0][0])
                a, r = centre(right, w)
                b, q = centre(left, w)
                if b[0] - a[0] > 1.95 * max(q, r):
                    refs = sorted(
                        [evidence(t, row) for t in own],
                        key=lambda v: (v["code"], v["id"]),
                    )
                    codes = tuple(t["code"] for t in refs)
                    ids = frozenset(t["id"] for t in own)
                    proposals.append((0, codes, refs, ids))
                    if (
                        (0, codes, 0) in self.trials
                        and len(ids & self.trials[0, codes, 0][2]) >= 2
                        and row["t_ms"] - self.trials[0, codes, 0][3] >= 90
                    ):
                        self.independent = row["t_ms"]
                        self._log(
                            row,
                            "separate_row",
                            arrivals=refs,
                            first_frame=self.trials[(0, codes, 0)][0],
                            hand=left["id"],
                        )
        for group in proposals:
            seat, codes, refs, ids = group
            if len(codes) == 4:
                split = separate(self.packs, seat, codes[0], row["tiles"], row)
                if split:
                    k = (seat, codes[0])
                    if k not in self.paired:
                        self._log(
                            row,
                            "separate_groups",
                            seat=seat,
                            code=codes[0],
                            chow=split[0][2],
                            pung=split[1][2],
                        )
                        self.paired.add(k)
                    yield from split
                    continue
            yield group

    def _brief(self, row):
        """Keep location evidence even when the discard itself was not reported."""
        now = row["t_ms"]
        if any(e["kind"] == "discard" for e in row["changes"]):
            self.early.clear()
        self.early = {i: v for i, v in self.early.items() if now - v[0]["ms"] <= 6000}
        current = {}
        for t in row["tiles"]:
            i = t["id"]
            if not readable(t) or t["zone"] != "river" or not t["seat"]:
                continue
            old = self.sightings.get(i)
            if (
                t["state"] != "clear"
                or t.get("border")
                or t.get("inferred_link")
                or t.get("old_id") is not None
                or t["zone_score"] < 0.92
                or t["seat_score"] < 0.8
                or (t.get("confidence") or 0) < 0.96
            ):
                continue
            obs = evidence(t, row)
            current[i] = (obs, strong(t))
            if (
                old
                and old[1]
                and key(old[0]) == key(obs)
                and 90 <= now - old[0]["ms"] <= 450
                and not self.public.get(key(t))
                and i not in self.played_ids
                and i not in self.exposure
                and not any(k[0] == "meld" and k[2] == t["code"] for k in self.public)
            ):
                self.early[i] = (old[0], obs)
        self.sightings = current

    def _settle(self, row, items):
        for note in list(self.notes):
            if (
                note["kind"] != "pack_confirmed"
                or not note["seat"]
                or len(set(note["codes"])) != 1
            ):
                continue
            seat = note["seat"]
            code = note["codes"][0]
            options = [
                v
                for v in items
                if v["zone"] == "river"
                and v["code"] == code
                and v["id"] in self.early
                and v["seat"] != seat
                and key(v) == key(self.early[v["id"]][0])
                and 500 <= row["t_ms"] - v["ms"] <= 5400
                and v["frame"] < note["first_frame"]
                and len(self.public[key(v)]) == 1
            ]
            if len(options) != 1:
                continue
            src = options[0]
            if any(
                t["id"] == src["id"] or t["zone"] == "river" and t["code"] == code
                for t in row["tiles"]
            ):
                continue
            group = next(p for p in self.packs if p.number == note["pack"])
            if any(v["ms"] <= src["ms"] for v in group.witnesses):
                continue
            items.remove(src)
            del self.public[key(src)]
            for mapping in (self.anchors, self.slots, self.reinstate, self.offers):
                mapping.pop(src["id"], None)
            self.removed[src["id"]] = (src, row["t_ms"])
            self.just_taken[group.number] = row["t_ms"]
            self._log(
                row,
                "brief_arrival",
                removed=src,
                prior=list(self.early.pop(src["id"])),
                arrivals=group.witnesses,
                seat=seat,
                pack=group.number,
            )

    def _partial(self, row, items):
        # A small, isolated conflicting read at the edge of an exposed
        # triple is kept for review. Do not supply the missing fourth name.
        now = row["t_ms"]
        visible = {t["id"]: t for t in row["tiles"] if public_face(t)}
        self.inconclusive = {
            i: t for i, t in self.inconclusive.items() if now - t["ms"] < 30000
        }
        for v in list(items):
            if v["zone"] != "meld" or not v["seat"] or v.get("pack"):
                continue
            i = v["id"]
            t = visible.get(i)
            prior = self.inconclusive.get(i)
            if prior and key(prior) != key(v):
                self.inconclusive.pop(i)
                prior = None
            if (
                not prior
                and t
                and v["frame"] == row["frame"]
                and t["state"] == "small"
                and (t.get("confidence") or 0) < 0.95
            ):
                for p in self.packs:
                    if now - self.just_taken.get(p.number, -1e6) > 6500:
                        continue
                    if (
                        p.seat != t["seat"]
                        or not p.ids <= visible.keys()
                        or p.frame != row["frame"]
                        or pattern(p.codes) != "pung"
                        or p.codes[0] == v["code"]
                        or p.codes[0][0] != v["code"][0]
                    ):
                        continue
                    if alignment([visible[n] for n in sorted(p.ids)] + [t]) is None:
                        continue
                    if any(
                        a["seat"] == p.seat
                        and a["id"] not in p.ids | {i}
                        and readable(a)
                        and distance(a, t, row["size"][0]) < 2.0
                        for a in visible.values()
                    ):
                        continue
                    self._log(
                        row,
                        "edge_read",
                        observation=v,
                        pack=p.number,
                        support=p.witnesses,
                    )
                    prior = self.inconclusive[i] = v
                    break
            if prior:
                if (
                    t
                    and t["state"] == "clear"
                    and any(
                        a["id"] != i
                        and a["seat"] == t["seat"]
                        and a["code"] == t["code"]
                        for a in visible.values()
                    )
                ):
                    self.inconclusive.pop(i)
                    continue
                items.remove(v)

    def _public(self, entries, confirmed, row):
        self._brief(row)
        items = super()._public(entries, confirmed, row)
        self._settle(row, items)
        self._partial(row, items)
        for u in self.notes:
            if u["kind"] == "river_to_meld" and u["seat"] == 0:
                self.calls_seen[u["code"]] = u
        return items

    def _own(self, entries, confirmed, public, row):
        prior = self.hand.copy()
        when = self.hand_time
        own = super()._own(entries, confirmed, public, row)
        if any(t.get("called_peers") for t in row["tiles"]):
            self.independent = row["t_ms"]
        if (
            self.independent is not None
            and row["t_ms"] - self.independent <= 3500
            and when is not None
            and 90 <= row["t_ms"] - when <= 450
            and len(own) == 13 - 3 * self.meld_count
            and len(prior) == len(own) + 1
            and (
                self.hand_time == row["t_ms"]
                or any(u["kind"] == "hand_confirmed" for u in self.notes)
            )
            and not {v["id"] for v in prior} & {v["id"] for v in public}
            and not any(
                e["kind"] == "discard" or e["kind"] == "transfer"
                for e in row["changes"]
            )
            and Counter(key(v) for v in own) <= Counter(key(v) for v in prior)
        ):
            absent = Counter(key(v) for v in prior) - Counter(key(v) for v in own)
            missing = next(
                v
                for v in prior
                if absent[key(v)]
                and not any(t["id"] == v["id"] and key(t) == key(v) for t in own)
            )
            # One incomplete frame at the end of a pan is not a departure.
            if not any(
                t["id"] == missing["id"] and t["zone"] in ("river", "meld", "moving")
                for t in row["tiles"]
            ):
                self.hand = own = prior
                self._log(row, "pending_hand_edge", observation=missing)
                self.hand_time = when
                self.notes = [u for u in self.notes if u["kind"] != "hand_confirmed"]

        return own

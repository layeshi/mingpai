"""Stabilise public river counts using witnessed throws and independent subsequent play."""

from collections import Counter
from dataclasses import dataclass, field

from action_memory import PUBLIC_MS, evidence, key, readable
from moves import MoveInventory


def strong(t, threshold=0.9):
    if (
        not readable(t)
        or t["zone"] != "river"
        or t["state"] != "clear"
        or t.get("inferred_link")
        or t.get("border")
        or t.get("seat_pending")
        or (t.get("confidence") or 0) < 0.94
        or t["seat_score"] < 0.92
        or t["zone_score"] < threshold
    ):
        return False
    scores = t.get("river_scores")
    return bool(scores and scores[t["seat"]] >= threshold)


@dataclass
class Slot:
    play: dict
    reads: list = field(default_factory=list)
    following: int | None = None
    latest: dict | None = None
    extended: bool = False

    def proof(self):
        return {
            "play_frame": self.play["frame"],
            "reads": [r["frame"] for r in self.reads],
            "next_frame": self.following,
        }


class RiverInventory(MoveInventory):
    def __init__(self):
        super().__init__()
        self.slots = {}
        self.collisions = {}
        self.played_ids = set()
        self.hand_return = {}

    def _observe(self, row, entries):
        # A tracker can hand its old ID to a newly released copy. Seeing a
        # separate, stable copy at the old seat rules out a simple camera pan.
        now = row["t_ms"]
        still = {}
        self.played_ids.update(
            e["id"] for e in row["changes"] if e["kind"] == "discard"
        )
        # A provisional river face can belong to the opening hand. It
        # must reappear clearly twice in the wearer's own row to be withdrawn.
        check = {}
        for t in row["tiles"]:
            if (
                t["zone"] != "hand"
                or not readable(t)
                or t["id"] in self.played_ids
                or t["state"] != "clear"
                or t.get("border")
                or t.get("inferred_link")
                or (t.get("confidence") or 0) < 0.95
                or t["zone_score"] < 0.9
                or t["seat_score"] < 0.95
            ):
                continue
            pos = ("river", 0, t["code"])
            src = next(
                (v for v in self.public.get(pos, []) if v["id"] == t["id"]), None
            )
            if not src:
                continue
            prev = self.hand_return.get(t["id"])
            if prev and prev["code"] == t["code"] and 90 <= now - prev["ms"] <= 450:
                self.public[pos].remove(src)
                if not self.public[pos]:
                    del self.public[pos]
                self._log(
                    row,
                    "hand_return",
                    source=src,
                    support_frame=prev["frame"],
                    current=evidence(t, row),
                )
            else:
                check[t["id"]] = evidence(t, row)
        self.hand_return = check
        for e in row["changes"]:
            if e.get("basis") == "separate_copies":
                t = next(t for t in row["tiles"] if t["id"] == e["id"])
                self._log(
                    row,
                    "river_split",
                    origin=e["former"],
                    current=evidence(t, row),
                    sibling=e["sibling"],
                    support_frame=e["support_frame"],
                )
        certain = [t for t in row["tiles"] if strong(t)]
        for t in certain:
            i = t["id"]
            old = self.anchors.get(i)
            if (
                not old
                or old["seat"] == t["seat"]
                or old["code"] != t["code"]
                or now - old["ms"] > 2000
            ):
                continue
            siblings = [u for u in certain if key(u) == key(old) and u["id"] != i]
            if len(siblings) != 1:
                continue
            other = siblings[0]
            pair = i, other["id"], t["seat"], t["code"]
            prior = self.collisions.get(pair)
            if not prior:
                if other["seen"] <= 2:
                    still[pair] = row["frame"], now
                continue
            if not 90 <= now - prior[1] <= 450:
                continue
            self.anchors.pop(i, None)
            self.slots.pop(i, None)
            self.offers.pop(i, None)
            self._log(
                row,
                "river_split",
                origin=old,
                current=evidence(t, row),
                sibling=evidence(other, row),
                support_frame=prior[0],
            )
        self.collisions = still
        return super()._observe(row, entries)

    def _retire(self, row, i, why):
        slot = self.slots.pop(i)
        if slot.extended:
            self._log(
                row, "river_released", reason=why, source=slot.latest, **slot.proof()
            )

    def _public(self, entries, confirmed, row):
        public = super()._public(entries, confirmed, row)
        now = row["t_ms"]
        seen = {t["id"]: t for t in row["tiles"]}
        by_id = {v["id"]: v for v in public}
        copies = Counter(map(key, public))
        plays = [e for e in row["changes"] if e["kind"] == "discard"]
        moves = [u for u in self.notes if u["kind"] in ("river_to_meld", "river_taken")]
        removed = {
            u["id"] if u["kind"] == "river_to_meld" else u["removed"]["id"]
            for u in moves
        }
        for i, slot in list(self.slots.items()):
            start = slot.play
            age = now - start["ms"]
            where = key(start)
            item = by_id.get(i)
            t = seen.get(i)
            # Any loss of continuity before normal expiry permanently cancels
            # the extension. A withheld, renamed or transferred track is not
            # a fresh sighting of the old river copy.
            if (
                i in removed
                or (item and key(item) != where)
                or (
                    t
                    and (
                        t.get("event_uncertain")
                        or t.get("old_id") is not None
                        or (readable(t) and key(t) != where)
                    )
                )
                or any(v.get("old_id") == i for v in row["tiles"])
            ):
                self._retire(row, i, "position")
                continue
            if copies[where] > int(item is not None) or any(
                u["id"] != i and readable(u) and key(u) == where for u in row["tiles"]
            ):
                self._retire(row, i, "another_copy")
                continue
            if slot.following is None:
                if (
                    age > 12000
                    or any(
                        u["seat"] != start["seat"]
                        and (
                            u.get("code") == start["code"]
                            or start["code"] in u.get("codes", [])
                        )
                        for u in self.notes
                        if u["kind"]
                        in ("pack_confirmed", "river_to_meld", "river_taken")
                    )
                    or any(
                        v["zone"] == "meld"
                        and v["seat"] != start["seat"]
                        and v["code"] == start["code"]
                        and v["ms"] > start["ms"]
                        for v in public
                    )
                ):
                    self._retire(row, i, "call_window")
                    continue
                if (
                    not plays
                    and t
                    and item
                    and age <= 2400
                    and strong(t)
                    and item["frame"] == row["frame"]
                    and (not slot.reads or now - slot.reads[-1]["ms"] >= 150)
                    and len(slot.reads) < 4
                ):
                    slot.reads.append(evidence(t, row))
                if plays:
                    if (
                        len(plays) == 1
                        and plays[0]["id"] != i
                        and plays[0]["seat"] != start["seat"]
                        and len(slot.reads) >= 3
                        and slot.reads[-1]["ms"] - slot.reads[0]["ms"] >= 400
                        and age >= 900
                    ):
                        slot.following = row["frame"]
                    else:
                        self._retire(row, i, "weak")
                        continue
            if item:
                slot.latest = item
                slot.extended = False
                continue
            if (
                slot.following is None
                or slot.latest is None
                or now - slot.latest["ms"] <= PUBLIC_MS
            ):
                self._retire(row, i, "interrupted")
                continue
            if not slot.extended:
                self._log(row, "river_retained", source=slot.latest, **slot.proof())
                slot.extended = True
            public.append(dict(slot.latest, retained_river=slot.proof()))
        for e in plays:
            t = seen.get(e["id"])
            item = by_id.get(e["id"])
            if (
                t
                and item
                and strong(t)
                and item["frame"] == row["frame"]
                and copies[key(item)] == 1
                and key(item) == ("river", e["seat"], e["code"])
                and not e.get("superseded_id")
            ):
                self.slots[e["id"]] = Slot(play=item, reads=[item], latest=item)
        return public

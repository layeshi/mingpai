"""Causal checks for an extra tile, a second row and partially visible pungs."""

from collections import defaultdict, deque
from itertools import combinations
from math import dist, hypot

from action_memory import evidence, key, readable
from landings import centre
from melds import public_face
from packs import alignment, pattern


def clear(t):
    return (
        public_face(t)
        and readable(t)
        and not t.get("border")
        and t["state"] == "clear"
        and t["zone_score"] >= 0.82
        and t["seat_score"] >= 0.9
        and (t["confidence"] or 0) >= 0.95
    )


def independent(row, packs, proposals):
    """Partition a visible row using all old sets before considering new tiles."""
    old = [p for p in packs if not p.seat]
    if not 1 <= len(old) < 4:
        return None
    own = [t for t in row["tiles"] if t["seat"] == 0 and public_face(t)]
    hand = [t for t in row["tiles"] if t["seat"] == 0 and t["zone"] == "hand"]
    if len(own) != sum(len(p.codes) for p in old) + 3 or not 3 <= len(
        hand
    ) <= 11 - 3 * len(old):
        return None
    used = set()
    for p in old:
        matched = [
            ids
            for seat, codes, _, ids in proposals
            if seat == 0 and codes == p.codes and len(p.ids & ids) >= 2
        ]
        if len(matched) != 1 or used & matched[0]:
            return None
        used.update(matched[0])
    free = [t for t in own if t["id"] not in used]
    if len(free) != 3 or not all(clear(t) for t in free) or alignment(free) is None:
        return None
    if any(seat == 0 and ids - used for seat, _, _, ids in proposals):
        return None
    w = row["size"][0]
    a, r = max((centre(t, w) for t in own), key=lambda v: v[0][0])
    b, q = min((centre(t, w) for t in hand), key=lambda v: v[0][0])
    refs = sorted((evidence(t, row) for t in free), key=lambda v: (v["code"], v["id"]))
    codes = tuple(t["code"] for t in refs)
    if not pattern(codes) or b[0] - a[0] <= 1.95 * max(q, r):
        return None
    return 0, codes, refs, frozenset(t["id"] for t in refs)


def end_tile(prior, refs, current):
    """Find the old aligned three, including a separate fourth after another group."""
    if not all(v["id"] in current for v in refs):
        return None
    options = []
    for v in refs:
        peers = [current[u["id"]] for u in refs if u != v]
        error = alignment(peers)
        if error is None:
            continue
        points = [centre(t, 640)[0] for t in peers]
        gap = max(dist(a, b) for a, b in combinations(points, 2)) / 2
        q, _ = centre(current[v["id"]], 640)
        if min(dist(q, p) for p in points) < 0.65 * gap:
            continue
        options.append((v["id"] in prior.ids, error, v["id"]))
    if options:
        return min(options)[2]
    return None


class Fourth:
    def __init__(self):
        self.history = {}
        self.verified = {}
        self.lines = {}
        self.added = {}
        self.disputed = defaultdict(list)

    def observe(self, row):
        now = row["t_ms"]
        self.history = {
            i: x for i, x in self.history.items() if now - x[-1]["ms"] <= 1200
        }
        for t in row["tiles"]:
            i = t["id"]
            if t.get("old_id") is not None:
                self.history.pop(t["old_id"], None)
                self.history.pop(i, None)
            if readable(t) and i in self.history and key(t) != key(self.history[i][-1]):
                self.history.pop(i)
            if (
                readable(t)
                and public_face(t)
                and not t.get("border")
                and (t["confidence"] or 0) >= 0.85
            ):
                self.history.setdefault(i, deque(maxlen=8)).append(evidence(t, row))

    def check(self, row, prior, refs, packs, visible):
        i = end_tile(prior, refs, visible)
        if (
            i is None
            or i not in self.history
            or any(i in p.ids for p in packs if p != prior)
        ):
            return None
        t = visible[i]
        pos, size = centre(t, 640)
        for other in visible.values():
            if other["id"] == i or other["seat"] != prior.seat:
                continue
            q, r = centre(other, 640)
            if dist(pos, q) < 0.42 * max(size, r):
                return None
        now = row["t_ms"]
        face = ("meld", prior.seat, prior.codes[0])
        proof = [v for v in self.history[i] if now - v["ms"] <= 1000 and key(v) == face]
        if not proof or t["code"] not in (None, face[2]):
            return None
        # A straight four can straddle a brief occlusion. Require
        # all four *locations* in both views and actual names in the union.
        ids = frozenset(v["id"] for v in refs)
        line = alignment([visible[j] for j in sorted(ids)])
        last = self.lines.get(prior.number)
        if line is not None and line <= 0.42:
            self.lines[prior.number] = (now, ids, refs, row["frame"])
            if (
                last
                and 90 <= now - last[0] <= 900
                and last[1] == ids
                and {v["id"] for v in refs + last[2] if now - v["ms"] <= 1000} == ids
                and sum(v["ms"] == now for v in refs) >= 2
            ):
                return (
                    proof[0],
                    next(v for v in refs if v["id"] == i),
                    last[3],
                    "positions",
                )
            if (
                len(proof) >= 2
                and proof[-1]["ms"] == now
                and now - proof[0]["ms"] >= 90
            ):
                return proof[0], proof[-1], proof[0]["frame"], "faces"
        # A separated fourth needs repeated direct readings and must not
        # overlap a neighbour or borrow another set's recently observed slot.
        if (
            clear(t)
            and len(proof) >= 2
            and now - proof[0]["ms"] >= 90
            and proof[-1]["ms"] == now
        ) and (len(proof) >= 3 or line is None):
            return proof[0], proof[-1], proof[0]["frame"], "faces"
        return None

    def reversal(self, row, pack, current):
        if pack.number not in self.added:
            return None
        fourth = self.added[pack.number]
        i = fourth["id"]
        t = current.get(i)
        refs = [current.get(j) for j in sorted(pack.ids - {i})]
        # Losing sight of the fourth is never a reason to demote a kong.
        if (
            len(refs) != 3
            or not t
            or not clear(t)
            or t["seat"] != pack.seat
            or t["code"] == pack.codes[0]
            or t.get("old_id") is not None
            or not all(
                v and clear(v) and key(v) == ("meld", pack.seat, pack.codes[0])
                for v in refs
            )
            or alignment(refs) is None
        ):
            self.disputed.pop(pack.number, None)
            return None
        disputed = self.disputed[pack.number]
        if disputed and (
            key(disputed[-1]) != key(t) or row["t_ms"] - disputed[-1]["ms"] > 450
        ):
            disputed.clear()
        disputed.append(evidence(t, row))
        if len(disputed) < 3 or row["t_ms"] - disputed[0]["ms"] < 300:
            return None
        self.added.pop(pack.number)
        self.disputed.pop(pack.number)
        return [evidence(v, row) for v in refs], fourth, disputed


class Staggered:
    """Use three co-visible pairs, including both ends, to prove three positions."""

    def __init__(self):
        self.pairs = {}

    def step(self, row, calls, groups, packs):
        now = row["t_ms"]
        seats = {p.seat for p in packs} | {seat for seat, *_ in groups}
        self.pairs = {
            k: q
            for k, q in self.pairs.items()
            if now - q[0] <= 2400 and k[0] not in seats
        }
        for seat, call in calls.items():
            if (
                not seat
                or seat in seats
                or call.get("kind") != "river_to_meld"
                or now - call["ms"] > 5500
            ):
                continue
            code = call["code"]
            where = (seat, code)
            shown = [
                t
                for t in row["tiles"]
                if t["seat"] == seat and public_face(t) and readable(t)
            ]
            if len(shown) != 2 or any(
                t["code"] != code
                or t["zone_score"] < 0.70
                or t["seat_score"] < 0.9
                or t.get("old_id") is not None
                or t.get("border")
                or (t["confidence"] or 0) < 0.8
                for t in shown
            ):
                continue
            a, b = sorted(shown, key=lambda t: t["id"])
            p, r = centre(a, 640)
            q, s = centre(b, 640)
            unit = (r + s) * 0.5
            if unit < 1 or not 0.54 <= dist(p, q) / unit <= 2.5:
                continue
            k = (*where, a["id"], b["id"])
            vec = tuple(float(v) for v in (q - p) / unit)
            self.pairs[k] = (now, vec, evidence(a, row), evidence(b, row))
            pairs = {ids[2:]: v for ids, v in self.pairs.items() if ids[:2] == where}
            ids = sorted({i for pair in pairs for i in pair})
            if len(ids) != 3 or len(pairs) != 3 or call["id"] not in ids:
                continue
            x, y, z = ids
            u, v, w = (pairs[k][1] for k in ((x, y), (y, z), (x, z)))
            lengths = sorted(hypot(*a) for a in (u, v, w))
            if not (
                lengths[2] >= max(1.2, 1.24 * lengths[1])
                and dist((u[0] + v[0], u[1] + v[1]), w) < 0.38 * lengths[2]
                and abs(u[0] * v[1] - u[1] * v[0]) < 0.45 * hypot(*u) * hypot(*v)
            ):
                continue
            witnesses = {}
            for _, _, a, b in sorted(pairs.values(), key=lambda r: r[0]):
                witnesses.update({a["id"]: a, b["id"]: b})
            if any(
                t["id"] in ids
                and (
                    not public_face(t)
                    or t["seat"] != seat
                    or t["code"] not in (None, code)
                )
                for t in row["tiles"]
            ):
                continue
            yield (
                (seat, (code,) * 3, [witnesses[i] for i in ids], frozenset(ids)),
                [list(p[2:]) for p in pairs.values()],
            )

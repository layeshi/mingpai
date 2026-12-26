"""Causal associations in image space, with conservative recovery and separate visible counts."""

from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from regions import region
from scipy.optimize import linear_sum_assignment

HOLD = 3500
MAX_INTERVAL = 700


def visible_tiles(tiles):
    """Collapse competing occluded boxes only in the visible snapshot.

    Keep the old hypotheses internally: a hand may later reveal two separate
    backs. Two adjacent copies of the same face are independent observations.
    """
    ambiguous = [
        t for t in tiles if t["state"] == "occluded" and t["surface"] == "back"
    ]
    taken = []
    hidden = set()
    for t in sorted(ambiguous, key=lambda o: (o["seen"], o["score"]), reverse=True):
        q = np.float32(t["quad"])
        area = cv2.contourArea(q)
        key = (t["zone"], t["seat"])
        if any(
            other == key and cv2.intersectConvexConvex(q, p)[0] > 0.45 * min(area, b)
            for other, p, b in taken
        ):
            hidden.add(t["id"])
        else:
            taken.append((key, q, area))
    return [t for t in tiles if t["id"] not in hidden], hidden


def snapshot(tiles):
    """Only current observations contribute. Never add a hidden track or sum consecutive frames."""
    groups = {}
    for t in tiles:
        key = (t["zone"], t["seat"])
        if key not in groups:
            groups[key] = {
                "zone": t["zone"],
                "seat": t["seat"],
                "visible": 0,
                "known": 0,
                "codes": Counter(),
                "ids": [],
            }
        part = groups[key]
        part["visible"] += 1
        part["ids"].append(t["id"])
        if t["code"] and (t["zone"] != "hand" or t["seat"] == 0):
            part["known"] += 1
            part["codes"][t["code"]] += 1
    return list(groups.values())


@dataclass
class Track:
    id: int
    born: float
    t: float
    centre: np.ndarray
    scale: float
    surface: str
    prob: np.ndarray
    name: str | None = None
    votes: deque = field(default_factory=lambda: deque(maxlen=7))
    hits: int = 0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    gap: int = 0
    rest: int = 0
    last_zone: str | None = None
    last_seat: int | None = None
    candidate: bool = False
    held: bool = False
    retired: bool = False
    played: bool = False
    origin: str | None = None
    origin_seat: int | None = None
    last_grip: float = -1e6
    last_play: float = -1e6
    inferred: bool = False

    def update(self, obs, p, xy, scale, ms):
        dt = max(10, ms - self.t)
        delta = xy - self.centre
        dist = np.linalg.norm(delta) / max(self.scale, scale, 1)
        motion = self.hits > 0 and self.gap == 0 and dist > 0.36
        moving = motion or p[13] > 0.65
        self.rest = 0 if moving else self.rest + 1
        reacquired = self.gap > 0
        before_held = self.held
        self.held = obs["state"] == "carried"
        if self.held:
            self.last_grip = ms
        self.velocity = delta / dt if motion else np.zeros(2)
        if motion or dist > 0.6 or self.surface != obs["surface"] or before_held:
            self.prob = p
        else:
            self.prob = self.prob * 0.80 + p * 0.20
        self.t = ms
        self.scale = scale
        self.centre = xy
        self.surface = obs["surface"]
        self.hits += 1
        self.gap = 0
        label = region(self.prob)
        if moving:
            label.update(zone="moving", seat=None, zone_score=None, seat_score=None)
        if obs["code"]:
            self.votes.append(obs["code"])
            self.name = Counter(self.votes).most_common(1)[0][0]
        elif obs["surface"] == "back" and not self.held:
            self.votes.clear()
            self.name = None
        code = obs["code"]
        if code and self.name != code:
            code = None
            obs["state"] = "uncertain"
        if label["zone"] == "hand" and label["seat"] != 0:
            code = None
            if obs["surface"] == "face":
                obs["state"] = "private"
        return dict(
            obs,
            **label,
            id=self.id,
            inferred_link=self.inferred,
            code=code,
            seen=self.hits,
            status="new"
            if self.hits == 1
            else "recovered"
            if reacquired
            else "moving"
            if moving
            else "matched",
        )


def assign(tracks, obs, centres, sizes, ms):
    if not tracks or not obs:
        return {}
    prev = np.array([t.centre for t in tracks])
    dt = ms - np.array([t.t for t in tracks])
    shifted = (
        prev + np.array([t.velocity for t in tracks]) * np.minimum(120, dt)[:, None]
    )
    scale = np.maximum(1.0, np.array([t.scale for t in tracks])[:, None])
    scale2 = np.maximum(1.0, sizes[None])
    sizes_mean = (scale + scale2) * 0.5
    d = np.linalg.norm(prev[:, None] - centres, axis=-1) / sizes_mean
    dv = np.linalg.norm(shifted[:, None] - centres, axis=-1) / sizes_mean
    motion = np.minimum(d, dv + 0.16)
    old = np.array([t.name or "-" for t in tracks])
    new = np.array([o["code"] or "-" for o in obs])
    known = (old[:, None] != "-") & (new[None] != "-")
    same = known & (old[:, None] == new[None])
    conflict = known & ~same
    flip = np.array([t.surface for t in tracks])[:, None] != np.array(
        [o["surface"] for o in obs]
    )
    age = np.minimum(dt[:, None] / 2000, 0.7)
    cost = (
        motion
        + 0.27 * np.abs(np.log(scale / scale2))
        + flip * 0.85
        + conflict * 2.7
        + age * 0.27
    )
    gate = np.where(same, 2.6, np.where(flip, 1.45, 0.89))
    # Fast visible movement can span several widths. Allow predictions using measured velocity.
    gate += np.array([0.65 if t.rest == 0 else 0 for t in tracks])[:, None]
    gate = np.where(conflict, 0.35, gate)
    # Bias hidden tracks away from an adjacent stationary meld when its
    # neighbour is set down. Stable exposed groups rarely slide sideways.
    fixed = np.array([t.last_zone in ("river", "meld") and t.rest > 1 for t in tracks])[
        :, None
    ]
    gate = np.where(fixed & ~same, np.minimum(gate, 0.64), gate)
    carried = np.array([o["state"] == "carried" for o in obs])[None, :]
    previously_held = np.array([t.held for t in tracks])[:, None]
    # Do not let an uncertain grip take the ID of an object still on the table.
    cost += carried * 0.72
    gate = np.where(previously_held & carried, 2.45, gate)
    cost = np.where(previously_held & carried, cost * 0.5, cost)
    # A carried tile cannot come from a long-missing background track.
    gate = np.where(carried & ~previously_held & (dt[:, None] > 200), 0.0, gate)
    gate = np.where(carried & ~previously_held & flip, 0.35, gate)
    cost = np.where(motion <= gate, cost, 1000)
    # Missing tracks compete only for genuinely free observations.
    cost = np.concatenate((cost, np.full((len(tracks), len(tracks)), 2.3)), axis=1)
    ii, jj = linear_sum_assignment(cost)
    pairs = {int(j): tracks[i] for i, j in zip(ii, jj) if j < len(obs)}
    # Reconnect on the first reliable name, even if earlier frames were
    # marked uncertain. Only consider tracks that are not visible elsewhere.
    used = {t.id for t in pairs.values()}
    available = [
        t for t in tracks if t.id not in used and t.hits >= 2 and ms - t.t <= 1850
    ]
    for j, o in enumerate(obs):
        if o["surface"] != "face":
            continue
        provisional = pairs.get(j)
        if provisional and (
            provisional.name
            or (provisional.last_zone is not None and provisional.hits > 5)
            or ms - provisional.born > 1200
        ):
            continue
        z = region(np.asarray(o["prob"]))
        group = z["zone"]
        if group not in ("meld", "river", "hand"):
            continue
        recent = [
            tr
            for tr in available
            if -30 < tr.centre[0] < 670
            and (ms - tr.t >= 135 or tr.held)
            and (not tr.name or not o["code"] or tr.name == o["code"])
        ]
        # A disappearing public discard has priority over the claimant's hand.
        # A recent, named discard can first look upright while it is being turned.
        claimed = [
            tr
            for tr in recent
            if tr.last_zone == "river"
            and ms - tr.last_play <= 2800
            and (
                group == "meld"
                or (
                    group == "hand"
                    and ms - tr.t >= 540
                    and o["code"]
                    and tr.name == o["code"]
                )
            )
        ]
        if group == "river" and z["seat"] is not None:
            offers = [
                tr
                for tr in recent
                if tr.last_zone == "hand"
                and tr.last_seat == z["seat"]
                and (tr.name == o["code"] or tr.surface == "back")
            ]
        elif claimed:
            offers = claimed
        elif group != "hand" and z["seat"] is not None:
            offers = [
                tr
                for tr in recent
                if tr.last_zone == "hand"
                and tr.last_seat == z["seat"]
                and (
                    (tr.name and tr.name == o["code"])
                    or (
                        tr.hits >= 4
                        and (tr.surface == "back" or ms - tr.last_grip < 950)
                        and ms - tr.t < 1250
                    )
                )
            ]
            held = [tr for tr in offers if ms - tr.last_grip <= 900]
            if len(held) == 1:
                offers = held
            # Stable appearances of another exposed group preclude a new handoff.
            if provisional and provisional.last_zone == "meld":
                continue
        else:
            continue
        # A transfer without a readable code requires one source and one
        # destination in that area, not a guess between newly visible rows.
        competing = sum(
            k not in pairs
            and (
                (o["code"] and t["code"] == o["code"])
                or (
                    not o["code"]
                    and t["surface"] == "face"
                    and region(np.asarray(t["prob"]))["zone"] == group
                )
            )
            for k, t in enumerate(obs)
        )
        if len(offers) == 1 and competing <= 1:
            source = offers[0]
            source.inferred = True
            if provisional:
                source.candidate = source.candidate or provisional.candidate
                provisional.retired = True
            pairs[j] = source
            available.remove(source)
    return pairs


class Tracker:
    def __init__(self):
        self.serial = 0
        self.epoch = 0
        self.reset()

    def reset(self):
        self.epoch += 1
        self.tracks = []
        self.history = deque(maxlen=70)
        self.previous = None
        self.last = None
        self.size = None

    def warp(self, H):
        if self.tracks:
            pos = np.float32([t.centre for t in self.tracks])
            both = np.concatenate([pos, pos + [4.0, 0.0], pos + [0.0, 4.0]])
            c, x, y = np.split(cv2.perspectiveTransform(both[None], H)[0], 3)
            valid = []
            for t, p, ax, ay in zip(self.tracks, c, x - c, y - c):
                mag = np.sqrt(abs(ax[0] * ay[1] - ax[1] * ay[0])) / 4
                if not 0.3 < mag < 3 or np.linalg.norm(p) > 4000:
                    continue
                t.scale *= mag
                t.centre = p
                valid.append(t)
            self.tracks = valid
        for _, mat, _ in self.history:
            mat[:] = H @ mat

    def previously_empty(self, pos, scale, ms):
        # Require positive evidence for observing the location before a new landing.
        # Re-entry from outside the camera cannot establish an event or its ordering.
        h = 640 * self.size[1] / self.size[0]
        n = 0
        for before, H, points in reversed(self.history):
            if ms - before < 280:
                continue
            if ms - before > 1400:
                break
            try:
                xy = np.linalg.solve(H, [*pos, 1.0])
            except np.linalg.LinAlgError:
                return False
            if abs(xy[2]) < 1e-6:
                continue
            x, y = xy[:2] / xy[2]
            if min(x, y, 640 - x, h - y) < scale * 0.75:
                continue
            if (
                len(points)
                and np.linalg.norm(points - [x, y], axis=1).min() < 0.68 * scale
            ):
                return False
            n += 1
            if n >= 3:
                return True
        return False

    def step(self, row):
        ms = row["t_ms"]
        if self.last == ms and self.previous is not None and self.size == row["size"]:
            return dict(
                self.previous,
                frame=row["frame"],
                changes=[],
                reset=False,
                duplicate=True,
            )
        H = row["motion"]
        reset = self.last is not None and (
            ms <= self.last
            or ms - self.last > MAX_INTERVAL
            or self.size != row["size"]
            or H is None
        )
        if reset:
            self.reset()
        self.size = row["size"]
        if self.last is not None:
            self.warp(np.float64(H))
        self.last = ms
        self.tracks = [
            t for t in self.tracks if ms - t.t <= HOLD and (t.hits > 1 or t.gap <= 1)
        ]
        det = row["tiles"]
        q = np.float32([t["quad"] for t in det]).reshape(-1, 4, 2) * 640 / self.size[0]
        centres = q.mean(1)
        sizes = np.sqrt(np.array([cv2.contourArea(v) for v in q]))
        pairs = assign(self.tracks, det, centres, sizes, ms)
        in_view = {t.id for t in pairs.values()}
        for t in self.tracks:
            if t.id not in in_view:
                t.gap += 1
        tiles = []
        changes = []
        for j, (raw, pos, scale) in enumerate(zip(det, centres, sizes)):
            o = raw.copy()
            p = np.array(o.pop("prob"))
            o.pop("xy", None)
            tr = pairs.get(j)
            if tr is None:
                self.serial += 1
                tr = Track(self.serial, ms, ms, pos, scale, o["surface"], p)
                self.tracks.append(tr)
                if o["surface"] == "face" and p[4:8].sum() > 0.4:
                    tr.candidate = self.previously_empty(pos, scale, ms)
            if tr.held and o["surface"] == "face" and p[4:8].sum() > 0.5:
                tr.candidate = tr.candidate or self.previously_empty(pos, scale, ms)
            value = tr.update(o, p, pos, scale, ms)
            tr.inferred = False
            tiles.append(value)
            zone = value["zone"]
            seat = value["seat"]
            if zone in ("unknown", "moving") or tr.rest < 2:
                continue
            if (
                tr.last_zone is None
                and zone == "river"
                and not tr.played
                and tr.rest <= 3
                and ms - tr.born <= 1500
            ):
                tr.candidate = tr.candidate or self.previously_empty(pos, scale, ms)
            # An exposed tile cannot return to the concealed hand. In particular,
            # a brief area misclassification must not create a second discard.
            # Leave the raw region in the observation for manual review.
            if (tr.last_zone == "river" and zone not in ("river", "meld")) or (
                tr.last_zone == "meld" and zone != "meld"
            ):
                value["region_conflict"] = True
                continue
            if tr.last_zone != zone:
                if tr.last_zone:
                    tr.origin = tr.last_zone
                    tr.origin_seat = tr.last_seat
                    if zone == "river" and tr.origin == "hand":
                        tr.candidate = True
                    changes.append(
                        {
                            "kind": "transfer",
                            "id": tr.id,
                            "previous": tr.origin,
                            "zone": zone,
                            "seat": seat,
                            "code": value["code"],
                            "t_ms": ms,
                        }
                    )
                tr.last_zone = zone
            if seat is not None:
                tr.last_seat = seat
            if (
                zone == "river"
                and seat is not None
                and value["code"]
                and not tr.played
                and tr.candidate
                and tr.votes.count(value["code"]) >= 2
                and (ms - tr.born < 1450 or tr.origin == "hand" or tr.rest <= 4)
            ):
                changes.append(
                    {
                        "kind": "discard",
                        "id": tr.id,
                        "seat": seat,
                        "code": value["code"],
                        "t_ms": ms,
                    }
                )
                tr.played = True
                tr.last_play = ms
        self.tracks = [tr for tr in self.tracks if not tr.retired]
        self.history.append(
            (ms, np.eye(3), centres[[d["state"] != "carried" for d in det]])
        )
        tiles, hidden = visible_tiles(tiles)
        self.previous = {
            "frame": row["frame"],
            "t_ms": ms,
            "size": self.size,
            "segment": self.epoch,
            "reset": reset,
            "tiles": tiles,
            "groups": snapshot(tiles),
            "overlap_suppressed": len(hidden),
            "changes": [c for c in changes if c["id"] not in hidden],
        }
        return self.previous

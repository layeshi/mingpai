"""V22.4 candidate-only replay. No edits to the V21 stream or the lesson book.

DrawWitness.step consumes one visual observation and optional current face
votes. It emits immutable-in-time proposals, never searches a history of
hands when a discard is seen. The second half of this file grades proposals
after replay, with separate wall sets for calibration and measurement.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from recovery_hand import continuous
from soft_faces import CODES, SoftFaces, TrackFaces, temperature_scale


def names(tiles):
    return Counter(t["code"] for t in tiles)


def center(t):
    return np.mean(t["quad"], axis=0)


def reading(t):
    return (
        t.get("code") in CODES
        and t.get("surface") == "face"
        and t.get("state") == "clear"
        and not t.get("border")
        and (t.get("confidence") or 0) >= 0.95
        and (t.get("seat_score") or 0) >= 0.95
    )


def signature(hand):
    return tuple((t["id"], t["code"]) for t in hand)


def straight(hand):
    return len(hand) >= 2 and continuous(hand)


def hand_row(row):
    hand = sorted(
        (t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0),
        key=lambda t: center(t)[0],
    )
    # A separated cluster of disputed, low-zone-score exposed tiles may
    # precede the actual standing row. Never discard an interior slot.
    for j in range(1, len(hand)):
        left = hand[j - 1]
        if not left.get("region_conflict") or (left.get("zone_score") or 0) >= 0.90:
            break
        if math.dist(center(left), center(hand[j])) > 2 * math.sqrt(
            cv2.contourArea(np.float32(left["quad"]))
        ):
            return hand[j:]
    return hand


def fitted(slots, tiles):
    """Fit the camera's current row to unchanged old slot indices plus one.

    Partial occlusion requires both ends and at least 70% of old identities.
    An internal hole cannot be reused as the draw slot.
    """
    indexes = {i: k for k, (i, _) in enumerate(slots)}
    old = tiles[:-1]
    if (
        len(old) < max(3, 0.70 * len(slots))
        or old[0]["id"] != slots[0][0]
        or old[-1]["id"] != slots[-1][0]
    ):
        return False
    order = [indexes[t["id"]] for t in old]
    if order != sorted(order):
        return False
    if len(old) == len(slots):
        return straight(tiles)
    points = np.array([center(t) for t in tiles])
    step = (points[-2] - points[0]) / (len(slots) - 1)
    size = np.median([math.sqrt(cv2.contourArea(np.float32(t["quad"]))) for t in tiles])
    pitch = np.linalg.norm(step)
    predicted = points[0] + np.outer(order + [len(slots)], step)
    return (
        step[0] > 0.8 * pitch
        and 0.65 * size < pitch < 1.35 * size
        and np.linalg.norm(points - predicted, axis=1).max() < 0.28 * pitch
    )


def call_kind(source, pair):
    codes = [source["code"], *pair]
    if len(set(codes)) == 1:
        return "PENG"
    if source["seat"] == 3 and len({c[0] for c in codes}) == 1:
        a, b, c = sorted(int(x[1]) for x in codes)
        if a + 1 == b == c - 1:
            return "CHI"


class DrawWitness:
    """A short-lived standing row, one right-edge entrant and one call."""

    def __init__(self, *, draws=True, calls=True, soft=False):
        self.draws, self.calls, self.soft = draws, calls, soft
        self.last = None
        self.foreign = set()
        self.reset()

    def reset(self):
        self.anchor = self.previous = self.entrant = self.source = None
        self.history = deque(maxlen=24)
        self.transfers = {}
        self.claiming = self.emitted = False
        self.reason = "no_stable_row"

    def lose(self, reason):
        self.reset()
        self.reason = reason

    def publish(self, reason, **evidence):
        # Keep no live references to the published object. Re-arm on a
        # subsequent action, never on a change to the observed discard code.
        self.reset()
        self.emitted = True
        self.reason = reason
        return evidence

    def step(self, row, scores=None):
        self.reason = "observing"
        f, now, seg = row["frame"], row["t_ms"], row["segment"]
        gap = self.last and (
            seg != self.last[2] or f != self.last[0] + 1 or not 0 < now - self.last[1] <= 450
        )
        self.last = f, now, seg
        m = row["memory"]
        if row.get("reset") or gap:
            self.foreign.clear()
            return self.lose("discontinuity")
        if row.get("duplicate") or m.get("conflict") or m.get("hand_pending"):
            return self.lose("duplicate_or_conflict")
        events = row["changes"]
        plays = [e for e in events if e["kind"] == "discard"]
        updates = m["updates"]
        if plays:
            self.reset()
            if len(plays) != 1 or plays[0].get("seat") not in (1, 2, 3):
                return self.lose("discard")
            e = plays[0]
            if e.get("code") in CODES:
                self.source = {
                    "id": e["id"],
                    "seat": e["seat"],
                    "code": e["code"],
                    "frame": f,
                    "ms": now,
                }
        if m["turn"]["state"] == "played" or any(
            e["kind"] == "transfer"
            and e.get("previous") == "hand"
            and e.get("zone") == "river"
            and e.get("seat") in (0, None)
            for e in events
        ):
            return self.lose("departure")
        if any(u["kind"] == "pack_confirmed" and u.get("seat") != 0 for u in updates):
            return self.lose("other_call")
        public = [t for t in m["items"] if t["zone"] != "hand"]
        occupied = {t["id"] for t in public}
        self.foreign.update(occupied)
        self.foreign.update(
            t["id"]
            for t in row["tiles"]
            if t["zone"] in ("meld", "river") or t["zone"] == "hand" and t["seat"] not in (0, None)
        )
        if self.emitted:
            return
        hand = hand_row(row)
        ids = {t["id"] for t in hand}
        counts = Counter(t["id"] for t in row["tiles"])
        if len(ids) != len(hand) or ids & occupied or any(counts[i] != 1 for i in ids):
            return self.lose("cross_zone_or_duplicate")
        memory = [t for t in m["items"] if t["zone"] == "hand"]
        size = 13 - 3 * sum(p["seat"] == 0 for p in m["packs"])
        if size < 1:
            return self.lose("size")
        # A complete second sighting of the same row can coincide with the
        # first edge detection when all old track numbers were reacquired.
        if (
            not self.anchor
            and self.previous
            and len(hand) == size + 1
            and signature(hand[:-1]) == self.previous
            and names(hand[:-1]) == names(memory)
            and straight(hand[:-1])
            and all(reading(t) for t in hand[:-1])
        ):
            self.anchor = self.previous, f, now
        if self.anchor:
            slots, _, at = self.anchor
            fixed = dict(slots)
            for e in events:
                if e["kind"] != "transfer":
                    continue
                if e.get("seat") != 0:
                    if e.get("id") in fixed or e.get("code") and e.get("previous") == "river":
                        return self.lose("other_transfer")
                    continue
                if e.get("zone") == "meld" and e.get("previous") in ("hand", "river"):
                    if (
                        e.get("code")
                        and e["id"] in fixed
                        and e["code"] != fixed[e["id"]]
                        or e["previous"] == "river"
                        and self.source
                        and (
                            e["id"] != self.source["id"]
                            or e.get("code") not in (None, self.source["code"])
                        )
                    ):
                        return self.lose("transfer_conflict")
                    self.claiming = True
                    self.transfers[e["id"]] = e["previous"]
                elif e.get("previous") == "hand" or e.get("zone") != "hand":
                    return self.lose("action")
            if any(
                u.get("seat") == 0
                and u["kind"] in ("pack_confirmed", "river_taken", "river_to_meld")
                for u in updates
            ):
                self.claiming = True
            # An old slot in flight immediately ends draw eligibility. Keep
            # its pre-move reference only for two verified hand-to-set moves.
            if any(
                t["id"] in fixed
                and (t["zone"] == "moving" or t["zone"] == "meld" and t["seat"] == 0 and reading(t))
                for t in row["tiles"]
            ):
                self.claiming = True
            if self.claiming:
                self.entrant = None
                if not self.calls or not self.source or now - self.source["ms"] > 5000:
                    return self.lose("unverified_source")
                if not names(memory) <= Counter(fixed.values()):
                    return self.lose("call_hand_changed")
                self.history.append((f, now, hand, row["tiles"], updates))
                return self.after_call(row, memory, occupied, size)
            if len(slots) != size or now - at > 2000:
                return self.lose("expired_or_size_changed")
            if fixed.keys() & occupied or any(
                t["id"] in fixed and t["zone"] in ("river", "meld") for t in row["tiles"]
            ):
                return self.lose("old_id_public")
            if (
                len(memory) != size
                or names(memory) != Counter(fixed.values())
                or any(t["id"] in fixed and fixed[t["id"]] != t["code"] for t in memory)
            ):
                return self.lose("standing_changed")
            old = [t for t in hand if t["id"] in fixed]
            if (
                any(t["code"] and t["code"] != fixed[t["id"]] for t in old)
                or [i for i, _ in slots if i in ids] != [t["id"] for t in old]
                or len(old) == size
                and not straight(old)
            ):
                return self.lose("reordered_or_changed")
            new = ids - fixed.keys()
            if new:
                if not self.draws:
                    return self.lose("draw_disabled")
                return self.draw(row, hand, new, public, scores or {})
            if self.entrant and now - self.entrant["last_ms"] > 600:
                return self.lose("entrant_lost")
            if self.entrant and any(
                t["id"] == self.entrant["id"] and t["zone"] != "hand" for t in row["tiles"]
            ):
                return self.lose("entrant_departed")
        if (
            len(hand) == size == len(memory)
            and size >= 4
            and names(hand) == names(memory)
            and straight(hand)
            and all(
                reading(t) and (t.get("zone_score") or 0) >= 0.95 and not t.get("inferred_link")
                for t in hand
            )
        ):
            slots = signature(hand)
            # A disputed old face can only reconfirm an existing count after
            # two identical visual rows. It cannot supply an entrant.
            clean = all(not t.get("event_uncertain") and not t.get("region_conflict") for t in hand)
            current = dict(slots) == dict(signature(memory)) and all(
                0 <= now - t["ms"] <= 1000 for t in memory
            )
            if (clean and current) or self.previous == slots:
                self.anchor = slots, f, now
                self.reason = "standing"
            self.previous = slots
        else:
            self.previous = None
        if self.anchor and self.calls:
            self.history.append((f, now, hand, row["tiles"], updates))

    def draw(self, row, hand, new, public, scores):
        slots, first, _ = self.anchor
        f, now = row["frame"], row["t_ms"]
        edge = hand[-1]
        i = edge["id"]
        if (
            new != {i}
            or i in self.foreign
            or edge["surface"] != "face"
            or any(t["id"] == i for t in row["memory"]["items"])
            or edge.get("inferred_link")
            or edge.get("event_uncertain")
            or edge.get("region_conflict")
            or edge.get("border")
            or (edge.get("seat_score") or 0) < 0.95
            or (edge.get("zone_score") or 0) < 0.70
            or any(not reading(t) or (t.get("zone_score") or 0) < 0.95 for t in hand[:-1])
            or not fitted(slots, hand)
        ):
            return self.lose("ambiguous_geometry_or_identity")
        if self.entrant is None:
            if len(hand) != len(slots) + 1:
                return self.lose("no_complete_entry")
            self.entrant = {"id": i, "frame": f, "last_ms": now, "reads": []}
        obj = self.entrant
        if obj["id"] != i or now - obj["last_ms"] > 600:
            return self.lose("entrant_changed")
        obj["last_ms"] = now
        vote = scores[i][1] if self.soft and i in scores else None
        hard = edge["code"] if reading(edge) else None
        soft = vote.code if vote else None
        obj["reads"].append(
            {
                "frame": f,
                "hard": hard,
                "confidence": edge.get("confidence"),
                "soft": soft,
                "fused": vote.confidence if vote else None,
                "zone": edge.get("zone_score"),
                "observed": edge.get("code"),
            }
        )
        seen = {r[k] for r in obj["reads"] for k in ("observed", "soft") if r[k]}
        # A vetoed soft vote is an abstention. It cannot overturn direct
        # clear reads. Two contradictory named reads do invalidate the object.
        if len(seen) > 1:
            return self.lose("face_conflict")
        code = hard or soft
        if (
            not code
            or edge["state"] not in ("clear", "uncertain", "occluded")
            or not hard
            and (vote.distinct < 3 or vote.weight < 2 or vote.confidence < 0.98)
            or (edge.get("zone_score") or 0) < 0.95
            and sum(r["hard"] == code for r in obj["reads"]) < 2
        ):
            self.reason = "entrant_unconfirmed"
            return
        cards = [c for _, c in slots] + [code]
        if max((Counter(cards) + names(public)).values()) > 4:
            return self.lose("over_four")
        return self.publish(
            "draw_verified",
            action="DRAW",
            frame=f,
            standing_frame=first,
            hand=cards,
            standing=slots,
            entrant=obj,
            used_soft=not hard,
        )

    def after_call(self, row, memory, occupied, size):
        slots, first, _ = self.anchor
        src, now = self.source, row["t_ms"]
        if len(slots) not in (size, size + 3) or len(slots) < 4:
            return self.lose("call_size")
        # Source either crosses with its ID intact or is explicitly linked
        # by a confirmed river_taken. No matching by name alone.
        removed = {i: c for i, c in slots if i in self.transfers or i in occupied}
        if len(removed) > 2:
            return self.lose("too_many_contributions")
        if len(removed) != 2 or any(self.transfers.get(i) != "hand" for i in removed):
            self.reason = "need_two_transfers"
            return
        kind = call_kind(src, removed.values())
        if not kind:
            return self.lose("illegal_call")
        rest = tuple((i, c) for i, c in slots if i not in removed)
        target = Counter(dict(rest).values())
        if not target <= names(memory):
            return self.lose("lost_remainder")
        if not (
            set(removed).isdisjoint(t["id"] for t in hand_row(row)) and names(memory) == target
        ):
            self.reason = "rest_not_booked"
            return
        stable, groups = [], []
        taken = None
        for f, ms, hand, tiles, updates in self.history:
            if f <= first:
                continue
            hand = [
                t
                for t in hand
                if not (
                    t["id"] in self.foreign
                    and t.get("border")
                    and t["state"] == "truncated"
                    and t.get("region_conflict")
                )
            ]
            if signature(hand) == rest and straight(hand) and all(reading(t) for t in hand):
                stable.append((f, ms))
            meld = {
                t["id"]: t
                for t in tiles
                if t["zone"] == "meld"
                and t["seat"] == 0
                and reading(t)
                and not t.get("inferred_link")
            }
            for u in updates:
                if (
                    u["kind"] == "river_taken"
                    and u["seat"] == 0
                    and all(u["origin"][k] == src[k] for k in ("id", "code", "seat"))
                    and set(removed) < set(u["ids"])
                    and len(set(u["ids"])) == 3
                    and any(
                        p["kind"] == "pack_confirmed"
                        and p["seat"] == 0
                        and p["pack"] == u["pack"]
                        and set(p["ids"]) == set(u["ids"])
                        for p in updates
                    )
                ):
                    taken = next(iter(set(u["ids"]) - set(removed)))
            origin = taken if taken is not None else src["id"]
            expected = {**removed, origin: src["code"]}
            if (
                len(expected) == 3
                and (taken is not None or self.transfers.get(origin) == "river")
                and all(i in meld and meld[i]["code"] == c for i, c in expected.items())
                and straight(list(map(meld.get, expected)))
            ):
                groups.append((f, ms, origin))
        if not groups or now - groups[-1][1] > 400:
            self.reason = "no_linked_group"
            return
        if len(stable) < 2 or now - stable[-1][1] > 600 or stable[-1][1] - stable[-2][1] > 1000:
            self.reason = "unstable_rest"
            return
        # A later partial view can cover old slots, but may not contradict them.
        for f, _, hand, _, _ in self.history:
            if f < stable[-2][0]:
                continue
            visible = [t for t in hand if t["code"]]
            if (
                not names(visible) <= target
                or any(t["id"] in removed for t in visible)
                or any(t["id"] in dict(rest) and dict(rest)[t["id"]] != t["code"] for t in visible)
            ):
                return self.lose("rest_changed")
        return self.publish(
            "call_verified",
            action=kind,
            frame=row["frame"],
            standing_frame=first,
            standing=slots,
            hand=[c for _, c in rest],
            source=src,
            source_meld_id=groups[-1][2],
            contributions=list(removed.items()),
            stable=[f for f, _ in stable],
            meld_frames=[f for f, _, _ in groups],
            used_soft=False,
        )


# Offline harness. This part never modifies the observations or a lesson.
ROOT = Path(__file__).resolve().parents[3]
HOLDOUT = ROOT / "brain/evidence/vision-public/holdout"
NEW = ROOT / "build/v21/new"


def locations(clip):
    return NEW / clip["group"] / clip["clip"], NEW / "sealed" / clip["clip"]


def replay_frames(clip):
    job, sealed = locations(clip)
    capture = cv2.VideoCapture(str(job / "video.mp4"))
    try:
        with gzip.open(sealed / "candidate.tracks.gz") as stream:
            for n, line in enumerate(stream):
                row = json.loads(line)
                ok, image = capture.read()
                if not ok or n != row["frame"] or list(image.shape[1::-1]) != row["size"]:
                    raise ValueError("video/track misalignment")
                yield row, image
            if capture.grab():
                raise ValueError("missing observations")
    finally:
        capture.release()


def links(labels, tiles):
    from evaluate import match

    return {
        labels[j]["id"]: tiles[k]
        for j, k in match([{"quad": t["quad_px"]} for t in labels], tiles).items()
    }


def calibrate(clips, model):
    """Grid search only a scalar T on different walls, never regular scores."""
    samples, targets, counts = [], [], {}
    for clip in clips:
        job, _ = locations(clip)
        tracks = TrackFaces(model)
        start = len(samples)
        with (job / "frames.jsonl").open("rb") as labels:
            for (row, im), line in zip(replay_frames(clip), labels, strict=True):
                if row["frame"] % 4:
                    continue
                scores = tracks.step(row, im)
                truth = json.loads(line)["tiles"]
                matched = links(truth, row["tiles"])
                for t in truth:
                    tile = matched.get(t["id"])
                    if tile and tile["id"] in scores and t["surface"] == "face" and t["visible"]:
                        samples.append(scores[tile["id"]][0].raw)
                        targets.append(CODES.index(t["code"]))
        counts[clip["wall"]] = len(samples) - start
    if not samples:
        raise ValueError("no calibration data")
    loss = {}
    for temp in (1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0):
        p = temperature_scale(samples, temp)[np.arange(len(samples)), targets]
        loss[temp] = float(-np.log(np.maximum(p, 1e-12)).mean())
    return {
        "temperature": min(loss, key=loss.get),
        "nll": loss,
        "samples_by_wall": counts,
        "scope": "Every fourth stress frame, matched visible faces, T>=1, no model update",
    }


def threshold(p, minimum):
    k = int(p.argmax())
    return CODES[k] if k < len(CODES) and p[k] >= minimum else None


def describe(score):
    face, vote, average = score
    return {
        "hard88": threshold(face.raw, 0.88),
        "hard95": threshold(face.raw, 0.95),
        "average95": threshold(average, 0.95),
        "soft95": vote.code,
        "raw_top": threshold(face.raw, 0),
        "raw_p": float(face.raw.max()),
        "calibrated_p": float(face.probabilities.max()),
        "fused_top": threshold(vote.probabilities, 0),
        "fused_p": vote.confidence,
        "distinct": vote.distinct,
        "weight": vote.weight,
        "conflict": vote.conflict,
        "quality": face.quality,
        "area": face.area,
        "sharpness": face.sharpness,
        "entropy": face.entropy,
        "reject": face.reject,
        "top_k": face.top_k,
        "raw_distribution": face.raw.tolist(),
    }


def replay(clip, model):
    """No event windows, hand labels, reference wall or discard targets."""
    tracks = TrackFaces(model)
    observers = {
        "draw_only": DrawWitness(calls=False),
        "calls_only": DrawWitness(draws=False),
        "both": DrawWitness(),
        "both_soft": DrawWitness(soft=True),
    }
    result = []
    for row, im in replay_frames(clip):
        scores = tracks.step(row, im)
        proposals = {k: obs.step(row, scores) for k, obs in observers.items()}
        m = row["memory"]
        result.append(
            {
                "scores": {i: describe(s) for i, s in scores.items()},
                "proposals": proposals,
                "reason": observers["both_soft"].reason,
                "hand": [
                    (t["id"], t["code"])
                    for t in m["items"]
                    if t["zone"] == "hand" and t["seat"] == 0
                ],
                "state": m["turn"]["state"],
                "transfers": [
                    e for e in row["changes"] if e["kind"] == "transfer" and e.get("seat") == 0
                ],
                "discards": [e["seat"] for e in row["changes"] if e["kind"] == "discard"],
                "updates": [u["kind"] for u in m["updates"] if u.get("seat") == 0],
                "tiles": [
                    {k: t[k] for k in ("id", "quad", "seat", "zone", "state", "code")}
                    for t in row["tiles"]
                ],
            }
        )
    return result


def windows(events, viewer):
    last = None
    for event in events:
        if event["seat"] != viewer:
            continue
        if event["action"] == "PLAY":
            if not last or last["action"] not in ("DRAW", "CHI", "PENG"):
                raise ValueError("unexpected decision window")
            yield math.ceil(5 * last["time"]), math.ceil(5 * event["time"]) - 1, last
        last = event


def public_check(record, truth, viewer):
    from replay_score import public
    from round_metrics import bag, side

    target = bag(dict(t, seat=side(t["seat"], viewer)) for t in truth if t["zone"] != "hand")
    match = public(record) == target
    return {
        "exact": match,
        "blocked": record["blocked"],
        "obstacle": not match or bool(record["blocked"]),
    }


def grade_proposal(proposal, action, target, event, before, labels, viewer, records, rule, end):
    from round_metrics import side

    f = proposal["frame"]
    good = proposal["action"] == action and Counter(proposal["hand"]) == target
    if action == "DRAW":
        good = good and proposal["hand"][-1] == event["code"]
    elif proposal["action"] != "DRAW":
        costs = Counter(before[i] for i in event["tiles"] if i in before)
        good = (
            good
            and costs == Counter(c for _, c in proposal["contributions"])
            and proposal["source"]["seat"] == side(event["source"], viewer)
            and proposal["source"]["code"]
            == next(
                t["code"]
                for t in labels[end]
                if t["id"] in event["tiles"] and t["id"] not in before
            )
        )
    return dict(
        proposal,
        correct=good,
        margin_frames=end - f,
        public=public_check(records[f][rule], labels[end], viewer),
    )


def readout(observed, matched, labels, start, end, tid):
    samples = []
    for f in range(start, end + 1):
        t = next(t for t in labels[f] if t["id"] == tid)
        if not t["visible"] or t["surface"] != "face":
            continue
        box = matched[f].get(tid)
        score = observed[f]["scores"].get(box["id"]) if box else None
        samples.append(
            {
                "frame": f,
                "detected": bool(box),
                "read": bool(box and box["code"] == t["code"]),
                "assigned": bool(
                    box and box["code"] == t["code"] and (box["zone"], box["seat"]) == ("hand", 0)
                ),
                "in_memory": bool(
                    box
                    and box["code"] == t["code"]
                    and box["zone"] == "hand"
                    and box["seat"] == 0
                    and (box["id"], t["code"]) in observed[f]["hand"]
                ),
                "track": box and box["id"],
                "state": box and box["state"],
                "score": score,
            }
        )
    return samples


def grade_game(clip, game, observed):
    """Match by time first. Never find a proposal by matching a played face."""
    from event_audit import read
    from round_metrics import side

    job, sealed = locations(clip)
    viewer, seed = game["viewer"], game["seed"]
    events = read(job / "plan.json")["events"]
    records = read(sealed / "candidate.json.gz")["records"]
    timing = list(windows(events, viewer))
    if [b for _, b, _ in timing] != [t["frame"] for t in game["turns"]]:
        raise ValueError("turn alignment")
    turns = {t["frame"]: t["candidate"] for t in game["turns"]}
    left = [c for c in game["calls"] if c["seat"] == 3 and c["first"] is None]
    spans = [(a, b) for a, b, _ in timing] + [(c["start"], c["stop"]) for c in left]
    want = {i for a, b in spans for i in range(a - 1, b + 1)}
    with (job / "frames.jsonl").open("rb") as stream:
        labels = {i: json.loads(line)["tiles"] for i, line in enumerate(stream) if i in want}
    matched = {f: links(ts, observed[f]["tiles"]) for f, ts in labels.items()}

    def held(f):
        return {
            t["id"]: t["code"] for t in labels[f] if t["seat"] == viewer and t["zone"] == "hand"
        }

    def entity(group, start, end, tid):
        samples = readout(observed, matched, labels, start, end, tid)
        code = next(t["code"] for t in labels[end] if t["id"] == tid) if samples else None
        return {
            "group": group,
            "seed": seed,
            "start": start,
            "frame": end,
            "tile": tid,
            "truth": code,
            "samples": samples,
        }

    faces, details = [], []
    for c in left:
        for tid in events[c["index"]]["tiles"]:
            faces.append(entity("left_ungrouped", c["start"], c["stop"], tid))
    arms = list(observed[0]["proposals"])
    for start, end, ev in timing:
        action, baseline = ev["action"], turns[end]
        span = range(start, end + 1)
        before, after = held(start - 1), held(end)
        target = Counter(after.values())
        matching = [f for f in span if Counter(c for _, c in observed[f]["hand"]) == target]
        ready = [f for f in matching if observed[f]["state"] == "ready"]
        timely = baseline["source"] is not None and baseline["source"] <= end
        d = {
            "seed": seed,
            "start": start,
            "frame": end,
            "action": action,
            "status": baseline["status"],
            "located": baseline["reported"] is not None,
            "baseline_source": baseline["source"],
            "baseline_margin": end - baseline["source"] if baseline["source"] is not None else None,
            "baseline_timely": timely,
            "valid": baseline["ok"],
            "matching": matching,
            "ready": ready,
            "first_ready": ready[0] if ready else None,
            "first_ready_margin": end - ready[0] if ready else None,
        }
        if action == "DRAW":
            face = entity("draw", start, end, ev["tiles"][0])
            faces.append(face)
            samples = face["samples"]
            for stage in ("visible", "detected", "read", "assigned", "in_memory"):
                d[stage] = next(
                    (x["frame"] for x in samples if stage == "visible" or x[stage]), None
                )
            if not timely:
                d["case"] = (
                    "read_not_booked"
                    if d["assigned"] is not None
                    else "unseen"
                    if not samples
                    else "other"
                )
        else:
            taken = [i for i in ev["tiles"] if i in before]
            d["call_audit"] = {
                "consumed": len(taken),
                "contributions": [before[i] for i in taken],
                "source_seat": side(ev["source"], viewer),
                "rest_matches": {i: c for i, c in before.items() if i not in taken} == after,
                "transfers": [dict(e, frame=f) for f in span for e in observed[f]["transfers"]],
                "updates": [
                    (f, u)
                    for f in span
                    for u in observed[f]["updates"]
                    if u in ("river_taken", "river_to_meld", "pack_confirmed")
                ],
            }
            if not timely:
                d["case"] = {"无候选": action, "未定位": "unlocated", "时点过晚": "late"}[
                    baseline["status"]
                ]
            if baseline["status"] == "未定位":
                d["nearby_discard_seats"] = [
                    (f, s)
                    for f in range(end + 1, min(end + 16, len(observed)))
                    for s in observed[f]["discards"]
                ]
                d["detection_review"] = (
                    "no_discard_detected"
                    if not d["nearby_discard_seats"]
                    else "other_seat_only"
                    if all(s != 0 for _, s in d["nearby_discard_seats"])
                    else "unmatched_detection"
                )
        d["proposals"] = {}
        for arm in arms:
            found = [observed[f]["proposals"][arm] for f in span if observed[f]["proposals"][arm]]
            if len(found) > 1:
                raise ValueError("multiple proposals in a turn")
            if found:
                d["proposals"][arm] = grade_proposal(
                    found[0], action, target, ev, before, labels, viewer, records, game["rule"], end
                )
        if not timely:
            d["witness_trace"] = [
                (f, observed[f]["reason"])
                for f in span
                if f == start or observed[f]["reason"] != observed[f - 1]["reason"]
            ]
        # The shadow overlay is additive. Original source and availability
        # never depend on whether the projected hand scores as correct.
        d["overlay"] = {}
        for arm in arms:
            p = d["proposals"].get(arm)
            source = baseline["source"] if timely else p["frame"] if p else None
            d["overlay"][arm] = {
                "source": source,
                "margin": end - source if source is not None else None,
                "origin": "v21" if timely else "witness" if p else None,
                "compared": baseline["ok"],
            }
        details.append(d)
    extra = [
        {"seed": seed, "frame": f, "proposals": r["proposals"]}
        for f, r in enumerate(observed)
        if any(r["proposals"].values()) and not any(a <= f <= b for a, b, _ in timing)
    ]
    return details, faces, extra


METHODS = ("hard88", "hard95", "average95", "soft95")


def face_metrics(entities):
    points = [(e["truth"], s["score"]) for e in entities for s in e["samples"] if s["score"]]
    out = {
        "targets": len(entities),
        "visible_frames": sum(len(e["samples"]) for e in entities),
        "crops": len(points),
        "missed_or_outside_reader": sum(
            not any(x["score"] for x in e["samples"]) for e in entities
        ),
    }
    for method in METHODS:
        accepted = [(truth, s[method]) for truth, s in points if s[method]]
        first = [
            (
                e["truth"],
                next(
                    (s["score"][method] for s in e["samples"] if s["score"] and s["score"][method]),
                    None,
                ),
            )
            for e in entities
        ]
        out[method] = {
            "reads": len(accepted),
            "correct": sum(c == t for t, c in accepted),
            "false_accepts": sum(c != t for t, c in accepted),
            "first_correct": sum(c == t and bool(c) for t, c in first),
            "first_wrong": sum(c != t and bool(c) for t, c in first),
        }
    for base in ("hard88", "hard95"):
        gains = [(t, s) for t, s in points if not s[base] and s["soft95"]]
        out["extra_vs_" + base] = {
            "correct": sum(s["soft95"] == t for t, s in gains),
            "false_accepts": sum(s["soft95"] != t for t, s in gains),
            "new_correct_targets": sum(
                not any(s["score"] and s["score"][base] for s in e["samples"])
                and any(s["score"] and s["score"]["soft95"] == e["truth"] for s in e["samples"])
                for e in entities
            ),
        }
    out["below_088"] = {
        "crops": sum(s["raw_p"] < 0.88 for _, s in points),
        "recovered": sum(s["raw_p"] < 0.88 and s["soft95"] == t for t, s in points),
        "wrong": sum(
            s["raw_p"] < 0.88 and bool(s["soft95"]) and s["soft95"] != t for t, s in points
        ),
    }
    for key, top in (("raw_p", "raw_top"), ("calibrated_p", "raw_top"), ("fused_p", "fused_top")):
        bins = Counter()
        for truth, s in points:
            bins[min(9, int(10 * s[key]))] += s[key] - int(s[top] == truth)
        out["ece10_" + key] = sum(map(abs, bins.values())) / len(points) if points else None
    return out


def summarize(details, extras, arm):
    baseline = [d for d in details if d["baseline_timely"]]
    preserved = [
        d
        for d in baseline
        if d["overlay"][arm]["origin"] == "v21"
        and d["overlay"][arm]["source"] == d["baseline_source"]
    ]
    new = [(d, d["proposals"][arm]) for d in details if d["overlay"][arm]["origin"] == "witness"]
    correct = [(d, p) for d, p in new if p["correct"]]
    return {
        "recovered": len(correct),
        "recovered_by_case": dict(Counter(d["case"] for d, _ in correct)),
        "games": len({d["seed"] for d, _ in correct}),
        "public_obstacle": sum(p["public"]["obstacle"] for _, p in correct),
        "public_blocked": sum(bool(p["public"]["blocked"]) for _, p in correct),
        "public_wrong": sum(not p["public"]["exact"] for _, p in correct),
        "original_timely_preserved": len(preserved),
        "original_valid_preserved": sum(
            d["valid"] and d["overlay"][arm]["compared"] for d in preserved
        ),
        "original_replaced": len(baseline) - len(preserved),
        "new_comparisons": sum(d["overlay"][arm]["compared"] for d, _ in new),
        "recovered_and_valid": sum(d["overlay"][arm]["compared"] for d, _ in correct),
        "wrong_new": len(new) - len(correct),
        "unseen_proposals": sum(d["case"] == "unseen" for d, _ in new),
        "outside_windows": sum(bool(x["proposals"][arm]) for x in extras),
        "recovered_keys": [f"{d['seed']}/{d['frame']}" for d, _ in correct],
        "public_obstacle_keys": [
            f"{d['seed']}/{d['frame']}" for d, p in correct if p["public"]["obstacle"]
        ],
    }


def run(out):
    from event_audit import checked_archive, digest, input_receipt

    cv2.setNumThreads(3)
    clips = checked_archive(HOLDOUT / "selection.json")
    receipts = {r["clip"]: r for r in checked_archive(HOLDOUT / "predictions.json")}
    freeze = checked_archive(HOLDOUT / "freeze.json")["runtime"]
    weights = {k: v for k, v in freeze.items() if k.endswith("/faces.onnx")}
    if len(weights) < 2 or any(digest(ROOT / k) != v for k, v in weights.items()):
        raise ValueError("frozen weights mismatch")
    if len({c["wall"] for c in clips}) != len(clips):
        raise ValueError("calibration/evaluation overlap")
    for clip in clips:
        job, sealed = locations(clip)
        receipt = receipts[clip["clip"]]
        checked = input_receipt(
            job / "video.mp4",
            sealed / "candidate.tracks.gz",
            sealed / "receipt.json",
            "candidate",
            archived=receipt,
        )
        if (
            not checked["verified"]
            or digest(job / "plan.json") != clip["plan"]
            or digest(job / "frames.jsonl") != receipt["labels"]["frames.jsonl"]
            or digest(sealed / "candidate.json.gz") != receipt["predictions"]["candidate"][0]
        ):
            raise ValueError("input mismatch")
    model = SoftFaces()
    details, faces, extras = [], [], []
    try:
        calibration = calibrate([c for c in clips if c["group"] == "stress"], model)
        model.temperature = calibration["temperature"]
        games = {
            g["clip"]: g
            for g in checked_archive(HOLDOUT / "games.json.gz")
            if g["group"] == "regular"
        }
        for clip in clips:
            if clip["group"] == "stress":
                continue
            predicted = replay(clip, model)
            game = games[clip["clip"]]
            if clip["wall"] != game["wall"]:
                raise ValueError("wall mismatch")
            turns, crops, other = grade_game(clip, game, predicted)
            details.extend(turns)
            faces.extend(crops)
            extras.extend(other)
    finally:
        model.close()
    cases = Counter(d["case"] for d in details if "case" in d)
    draws = [d for d in details if d["action"] == "DRAW"]
    if (len(games), len(details), len(draws), cases) != (
        16,
        81,
        60,
        Counter(read_not_booked=6, unseen=5, CHI=2, PENG=3, unlocated=2, late=1),
    ):
        raise ValueError(f"baseline mismatch {cases}")
    weak = {(d["seed"], d["frame"]) for d in draws if d.get("case") == "read_not_booked"}
    groups = {k: [e for e in faces if e["group"] == k] for k in ("draw", "left_ungrouped")}
    groups["read_not_booked"] = [e for e in groups["draw"] if (e["seed"], e["frame"]) in weak]
    groups["all"] = faces
    trial = {
        a: summarize(details, extras, a) for a in ("draw_only", "calls_only", "both", "both_soft")
    }
    ablation = {
        "scope": "A regular, additive diagnostic only. Keep the frozen timely candidate first. No new lesson issued.",
        "games": len(games),
        "decisions": len(details),
        "missing_cases": cases,
        "baseline": {
            "timely": sum(d["baseline_timely"] for d in details),
            "valid": sum(d["valid"] for d in details),
        },
        "unseen_keys": [f"{d['seed']}/{d['frame']}" for d in draws if d.get("case") == "unseen"],
        "public_test": "V21 book at first proposal vs deadline public multiset. Obstacle = blocked or unequal.",
        "arms": trial,
        "soft_hand_delta": trial["both_soft"]["recovered"] - trial["both"]["recovered"],
    }
    audit = {
        "draws": len(draws),
        "baseline_funnel": {
            k: sum(d[k] is not None for d in draws)
            for k in ("visible", "detected", "read", "assigned", "in_memory", "first_ready")
        },
        "baseline_draw_valid": sum(d["valid"] for d in draws),
        "cases": cases,
        "turns": details,
        "extras": extras,
    }
    soft = {
        "calibration": calibration,
        "weights": weights,
        "distribution_order": CODES + ["reject"],
        "scope": "Matched visible target crops on the observed hand right edge and seat 3 melds. "
        "Thresholds use the same V19 raw probabilities before state gates. No truth-based pooling. "
        "First counts are per target. Other reads are per crop-frame. ECE uses all scored crops.",
        "metrics": {k: face_metrics(es) for k, es in groups.items()},
        "soft_hand_delta": ablation["soft_hand_delta"],
        "targets": faces,
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("soft_faces_audit", soft), ("draw_audit", audit), ("ablation", ablation)):
        (out / (name + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
    print(json.dumps({"arms": trial, "faces": soft["metrics"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))

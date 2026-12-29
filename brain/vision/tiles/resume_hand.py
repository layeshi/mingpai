"""Local re-read of a single occluded edge tile. Operates on a copy of the hand only."""

from collections import Counter

import numpy as np
from features import CODES, rectify
from recovery_hand import continuous


def local_read(image, reader, t):
    q = np.float32(t["quad"])
    c = q.mean(0)
    probs = reader.classify(
        [rectify(image, c + (q - c) * s) for s in (1.0, 0.94, 1.06)]
    )
    idx = int(probs[0].argmax())
    if (
        idx >= len(CODES)
        or not np.all(probs.argmax(1) == idx)
        or probs[:, idx].min() < 0.66
    ):
        return None
    return CODES[idx], float(probs[:, idx].mean())


class ResumeHand:
    def __init__(self):
        self.prior = None

    def step(self, row, read):
        last, self.prior = self.prior, None
        m = row["memory"]
        if (
            row.get("reset")
            or row.get("duplicate")
            or m.get("conflict")
            or m.get("hand_pending")
            or m["turn"]["state"] != "observing"
            or any(e["kind"] in ("discard", "transfer") for e in row["changes"])
        ):
            return row
        prior = {t["id"]: t for t in m["items"] if t["zone"] == "hand"}
        expected = 14 - 3 * sum(p["seat"] == 0 for p in m["packs"])
        if expected < 5 or len(prior) != expected - 1:
            return row
        visible = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0]
        if len(visible) != expected or len({t["id"] for t in visible}) != expected:
            return row
        visible.sort(key=lambda t: sum(x for x, y in t["quad"]))
        t = visible[-1]
        if (
            t["id"] in {u["id"] for u in m["items"]}
            or t.get("code")
            or t["state"] not in ("uncertain", "occluded")
            or not continuous(visible)
            or any(
                u.get("border")
                or u["surface"] != "face"
                or u.get("event_uncertain")
                or u.get("inferred_link")
                or u.get("region_conflict")
                or (u.get("zone_score") or 0) < 0.95
                or (u.get("seat_score") or 0) < 0.95
                for u in visible
            )
        ):
            return row
        for u in visible[:-1]:
            old = prior.get(u["id"])
            if (
                not old
                or old["code"] != u["code"]
                or u["state"] != "clear"
                or (u.get("confidence") or 0) < 0.95
                or not 0 <= row["t_ms"] - old["ms"] <= 1800
            ):
                return row
        vote = read(t)
        if not vote:
            return row
        code, confidence = vote
        if (
            code not in CODES
            or not 0.78 <= confidence <= 1
            or Counter(u["code"] for u in m["items"])[code] >= 4
        ):
            return row
        key = (
            row["segment"],
            t["id"],
            code,
            tuple((u["id"], u["code"]) for u in visible[:-1]),
        )
        ms, f = row["t_ms"], row["frame"]
        if not last or key != last[0] or not 0 < ms - last[1] <= 450:
            self.prior = key, ms, f, confidence
            return row
        self.prior = last
        if ms - last[1] < 150 or confidence + last[3] < 1.66:
            return row
        proof = {
            "kind": "edge_reread",
            "frames": [last[2], f],
            "confidence": [last[3], confidence],
            "id": t["id"],
        }
        # A fully hidden digit can produce a high-confidence, stable wrong glyph.
        # Keep the evidence for an explicit hand edit, never promote a turn.
        hint = dict(
            proof,
            frame=f,
            ms=ms,
            proposed=code,
            standing=[u["code"] for u in visible[:-1]],
        )
        return dict(row, memory=dict(m, turn=dict(m["turn"], edgeHint=hint)))

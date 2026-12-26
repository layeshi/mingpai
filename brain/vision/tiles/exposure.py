"""Re-read a newly exposed small face before deciding if a track can cross zones."""

import numpy as np
from meld_focus import shape
from melds import public_face
from predict import intersection
from river_links import Links


def localized(t, boxes):
    """Only accept a unique crop detection at this box, not a nearby neighbour."""
    q, centre, area = shape(t)
    found = []
    for box in boxes:
        v, p, size = shape(box)
        if (
            0.55 * area < size < 1.7 * area
            and np.linalg.norm(p - centre) < 0.36 * min(size, area) ** 0.5
            and intersection(q, v) > 0.48 * max(area, size)
        ):
            found.append(box)
    return found[0] if len(found) == 1 else None


class Exposure(Links):
    def __init__(self):
        super().__init__()
        self.scan = None
        self.probes = {}

    def _associate(self, row, trail, hints):
        origin = self.origin
        now = row["t_ms"]
        self.probes = {
            key: value for key, value in self.probes.items() if now - value[0] <= 650
        }
        if (
            self.scan
            and 300 <= now - origin.seen <= 2100
            and now - origin.reported <= 3000
            and not any(t["id"] == origin.id for t in row["tiles"])
        ):
            self._read(row, origin)
        super()._associate(row, trail, hints)

    def _read(self, row, origin):
        now = row["t_ms"]
        exposed = {
            t["seat"]
            for t in row["tiles"]
            if t["zone"] == "hand" and t["surface"] == "face"
        }
        # Look at the first small face in a previously empty public location.
        # Matching the called face alone never establishes a physical link.
        for t in row["tiles"]:
            i = t["id"]
            if (
                not public_face(t)
                or t["seat"] in (0, origin.seat)
                or t["seat"] in exposed
                or t["code"]
                or t["state"] not in ("small", "uncertain")
                or t["zone_score"] < 0.85
                or t["seat_score"] < 0.90
                or self.visible.get(i, now) <= origin.seen
                or (t["seat"], origin.code) in self.known
                or t.get("inferred_link")
            ):
                continue
            _, p, area = shape(t)
            if area > 420 * (row["size"][0] / 1024) ** 2:
                continue
            hit = localized(t, self.scan(p))
            key = (origin.id, origin.frame, t["seat"], i)
            if not hit:
                continue
            if hit["code"] != origin.code:
                self.probes.pop(key, None)
                continue
            t["probe_match"] = True
            first = self.probes.setdefault(key, (now, row["frame"]))
            if now - first[0] < 90:
                continue
            t.update(
                code=hit["code"],
                confidence=hit["confidence"],
                zoom_read=True,
                zoom_repeat=True,
                probe_frame=first[1],
                probe_id=i,
                multi_frame=True,
            )

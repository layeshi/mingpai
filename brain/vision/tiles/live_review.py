"""Additional confirmation for adjacent flips in sampled browser video."""

import numpy as np
from landings import centre
from settling import Settling
from v11 import Observer


def companion(row, candidate, anchor):
    # A different copy is still in the wearer's hand. A same-name match
    # alone cannot overrule the nearby unresolved flip.
    if not any(
        t["zone"] == "hand"
        and t["seat"] == 0
        and t["surface"] == "face"
        and t["code"] == candidate["code"]
        and t["id"] != candidate["id"]
        and not t.get("region_conflict")
        for t in row["tiles"]
    ):
        return False
    width = row["size"][0]
    x, a = centre(candidate, width)
    y, b = centre(anchor, width)
    return bool(0.6 * max(a, b) < np.linalg.norm(x - y) < 2.5 * max(a, b))


class StreamSettling(Settling):
    def __init__(self):
        super().__init__()
        self.unresolved = None

    def _screen(self, row):
        super()._screen(row)
        now = row["t_ms"]
        if self.notes:
            self.unresolved = (now, self.notes[0])
            return
        if not self.unresolved:
            return
        at, note = self.unresolved
        if now - at > 1600 or self.last["id"] != note["after_id"]:
            self.unresolved = None
            return
        anchor = next(
            (
                t
                for t in row["tiles"]
                if t["id"] == note["id"]
                and t["surface"] == "face"
                and t["code"] == note["code"]
            ),
            None,
        )
        if not anchor:
            return
        for t in row["tiles"]:
            i = t["id"]
            if (
                t["zone"] == "river"
                and t["seat"] == 0
                and t["surface"] == "face"
                and t["code"]
                and i not in self.standing
                and i not in self.emitted
                and i not in self.blocked
                and i not in self.first
                and companion(row, t, anchor)
            ):
                self.blocked[i] = "unconfirmed_source"
                self.notes.append(
                    dict(
                        note,
                        id=i,
                        frame=row["frame"],
                        code=t["code"],
                        nearby_id=anchor["id"],
                    )
                )


class LiveObserver(Observer):
    def reset(self):
        super().reset()
        self.gate = StreamSettling()

"""V18.2. Recheck isolated oversized river reads against the same seat's row."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import cv2
from dual_reader import DualReader, layout
from meld_focus import shape
from moving import Moving
from observe import observe
from predict import frames
from v18 import Observer as Prior


class RiverEvidence:
    """Keep raw observations. Separate a probable multi-tile box from a discard."""

    def __init__(self):
        self.last = None
        self.outliers = {}
        self.reported = set()
        self.previous = {}
        self.last_play = None
        self.first_seat = {}
        self.reads = {}
        self.distinct = {}

    def namesakes(self, row, river, current, updates):
        """Resolve a new drop only when both earlier copies are still visible."""
        now = row["t_ms"]
        for t in river.values():
            self.first_seat.setdefault(t["id"], t["seat"])
        for e in row["changes"]:
            if e["kind"] == "discard":
                self.last_play = e
        last = self.last_play
        seen = {}
        for t in row["tiles"]:
            i = t["id"]
            if t["zone"] != "river" or i not in self.first_seat or t.get("border"):
                continue
            seat, code = t["seat"], t["code"]
            if (
                i in self.reported
                or i in self.distinct
                or not last
                or last["seat"] is None
                or seat != (last["seat"] + 1) % 4
                or last["code"] != code
                or last["id"] not in current
                or now - last["reported_ms"] > 5000
                or seat == self.first_seat[i]
                or t.get("inferred_link")
                or t.get("seat_pending")
                or t["state"] != "clear"
                or (t.get("seat_score") or 0) < 0.9
                or (t.get("zone_score") or 0) < 0.9
            ):
                continue
            old = [
                j
                for j, o in current.items()
                if j in self.reported
                and j != last["id"]
                and o["code"] == code
                and o["seat"] == self.first_seat[i]
            ]
            if len(old) != 1 or current[last["id"]]["code"] != code:
                continue
            key = i, seat, code, old[0], last["id"]
            seen[key] = [*self.reads.get(key, []), row["frame"]]
            if len(seen[key]) >= 3 and i in current:
                self.distinct[i] = (river[i], old[0], last["id"])
                updates.append(
                    {
                        "kind": "distinct_landing",
                        "frame": row["frame"],
                        "ms": now,
                        "observation": river[i],
                        "frames": seen[key],
                        "peers": [old[0], last["id"]],
                    }
                )
        self.reads = seen
        self.distinct = {
            i: (old, j, k)
            for i, (old, j, k) in self.distinct.items()
            if i not in self.reported
            and all(p in river and river[p]["code"] == old["code"] for p in (i, j, k))
        }
        for i, (old, j, k) in self.distinct.items():
            if river[i]["seat"] == old["seat"]:
                self.distinct[i] = river[i], j, k
            elif (
                river[i]["seat"] == self.first_seat[i]
                and river[j]["seat"] == self.first_seat[i]
            ):
                river[i] = old

    def step(self, row):
        now = row["t_ms"]
        if row.get("duplicate") and self.last and not row["reset"]:
            return dict(row, memory=dict(self.previous, updates=[]))
        if (
            row["reset"]
            or self.last
            and (self.last[0] != row["segment"] or not 0 < now - self.last[1] <= 700)
        ):
            self.__init__()
        self.last = row["segment"], now
        memory = row["memory"]
        updates = list(memory["updates"])
        self.reported.update(e["id"] for e in row["changes"] if e["kind"] == "discard")
        river = {t["id"]: t for t in memory["items"] if t["zone"] == "river"}
        # A foreshortened group near the edge of the picture can be read as a
        # single face. Require two already recorded neighbours in this seat.
        current = {
            t["id"]: t
            for t in row["tiles"]
            if t["zone"] == "river"
            and t["id"] in river
            and t["code"]
            and not t.get("border")
            and t["seat"] == river[t["id"]]["seat"]
            and t["code"] == river[t["id"]]["code"]
        }
        self.namesakes(row, river, current, updates)
        self.outliers = {
            i: old
            for i, old in self.outliers.items()
            if i in river
            and i not in self.reported
            and (old["code"], old["seat"]) == (river[i]["code"], river[i]["seat"])
        }
        width, height = row["size"]
        for i, t in current.items():
            if (
                i in self.reported
                or t["seat"] is None
                or river[i]["frame"] != row["frame"]
            ):
                continue
            axis = t["seat"] % 2
            _, centre, area = shape(t)
            coordinate = centre[axis] / (width, height)[axis]
            peers = [
                (j, *shape(v)[1:])
                for j, v in current.items()
                if j in self.reported and v["seat"] == t["seat"]
            ]
            if len(peers) < 2:
                continue
            typical = median(a for _, _, a in peers)
            if (
                min(coordinate, 1 - coordinate) < 0.16
                and area > 1.85 * typical
                and min(abs(c[axis] - centre[axis]) for _, c, _ in peers)
                > 5 * typical**0.5
            ):
                if i not in self.outliers:
                    updates.append(
                        {
                            "kind": "group_box",
                            "frame": row["frame"],
                            "ms": now,
                            "origin": river[i],
                            "peers": [j for j, _, _ in peers],
                            "area": round(area),
                            "typical": round(typical),
                        }
                    )
                self.outliers[i] = river[i]
            elif i in self.outliers and area <= 1.5 * typical:
                del self.outliers[i]
        items = [
            river.get(t["id"], t)
            for t in memory["items"]
            if t["id"] not in self.outliers
        ]
        self.previous = dict(
            memory,
            items=items,
            updates=updates,
            stale=sum(t["ms"] < now for t in items),
        )
        return dict(row, memory=self.previous)


class Observer(Prior):
    def reset(self):
        super().reset()
        self.review = RiverEvidence()

    def step(self, raw, image=None, reader=None):
        return self.review.step(super().step(raw, image, reader))


def run(path, fp, interval=1):
    observer, reader, areas, grip = Observer(), DualReader(), layout(), Moving()
    preview = None
    for f, ms, image in frames(path, interval, 0):
        preview, row = observe(reader, areas, preview, image, ms, f, grip)
        print(
            json.dumps(
                observer.step(row, image, reader),
                separators=(",", ":"),
                allow_nan=False,
            ),
            file=fp,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--interval", type=int, default=1)
    p.add_argument("--output", "-o", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(3)
    if args.output:
        with args.output.open("x") as fp:
            run(args.input, fp, args.interval)
    else:
        run(args.input, sys.stdout, args.interval)

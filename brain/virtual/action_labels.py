"""Offline V22.7 contact exporter. No labels or camera parameters enter inference."""

import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from .trajectory import Performance
else:
    from trajectory import Performance


def read(path):
    return json.loads(path.read_bytes())


def wall(job):
    w = read(job / "plan.json")["record"]["wall"]
    if sorted(w) != sorted(list(range(27)) * 4):
        raise ValueError("invalid wall")
    return hashlib.sha256(bytes(w)).hexdigest()


def frames(job):
    path = job / "frames.jsonl"
    with path.open("rb") if path.exists() else gzip.open(str(path) + ".gz") as stream:
        yield from map(json.loads, stream)


def wrist(performance, seat, side, time):
    """people.pose at full contact, where idle weight is zero. Table cm."""
    p, u, g, _ = performance.grip(seat, side, time)
    assert u > 0.999 and g > 0.999
    a = math.pi + seat * math.pi / 2 - side * 0.23
    c, s = math.cos(a), math.sin(a)
    return (
        (p[:3] + [c * side * 0.85 - s * 10.75, s * side * 0.85 + c * 10.75, 7.75])
        .round(4)
        .tolist()
    )


def contacts(job):
    plan = read(job / "plan.json")
    meta = read(job / "events.json")
    perf = Performance(plan)
    fps = meta["video"]["format"][2]
    start = meta["source_start"]
    assert meta["game_id"] == plan["record"]["id"]
    result = []
    checks = defaultdict(list)
    for seat, side, i, a, b in perf.holds:
        first, stop = [math.ceil((v - start) * fps - 1e-8) for v in (a, b)]
        if first < 0 or stop >= meta["video"]["frames"]:
            continue
        (idx,) = [
            j
            for j, e in enumerate(meta["events"])
            if i in e["tiles"] and e["game_time"] <= a and b <= start + e["end"] + 1e-6
        ]
        e = meta["events"][idx]
        assert any(
            p["time"] == e["game_time"]
            and p["action"] == e["action"]
            and p["seat"] == e["seat"]
            and p["tiles"] == e["tiles"]
            and abs(p["end"] - start - e["end"]) < 1e-5
            for p in plan["events"]
        )
        if e["action"] not in ("SWAP", "BIRD"):
            assert seat == (e["seat"] - perf.seat) % 4
        track = perf.tracks[i]
        (j,) = [n for n, t in enumerate(track) if t[:2] == [a, b]]
        src, dst = track[j - 1], track[j]
        assert j and dst[5] > 0
        sample = {
            "index": idx,
            "op": e["action"],
            "actor_seat": seat,
            "side": side,
            "source_zone": src[3],
            "target_zone": dst[3],
            "source_seat": (src[2] - perf.seat) % 4 if src[2] >= 0 else None,
            "grab_frame": first,
            "release_frame": stop,
            "tile_id": i,
            "contact_frames": list(range(first, stop)),
            "wrist_cm": [
                wrist(perf, seat, side, start + f / fps) for f in range(first, stop)
            ],
        }
        for f in range(max(0, first - 1), stop + 1):
            checks[f].append(
                (sample, src[3] if f < first else dst[3] if f == stop else "flight")
            )
        result.append(sample)
    checked = 0
    for f, r in enumerate(frames(job)):
        assert r["frame"] == f and abs(r["game_time"] - start - f / fps) < 1e-5
        for sample, expected in checks.pop(f, ()):
            i = sample["tile_id"]
            t = r["tiles"][i]
            owner, zone, xyz = perf.state(i, start + f / fps)
            if not (
                t["id"] == i
                and t["zone"] == zone == expected
                and t["seat"] == owner
                and np.max(abs(xyz[:3] - t["xyz_cm"])) <= 0.001
            ):
                raise ValueError((job.name, f, i, expected, zone, t, xyz))
            checked += 1
    assert not checks and f + 1 == meta["video"]["frames"]
    return {
        "contacts": result,
        "checked_frames": checked,
        "frames": f + 1,
        "wall": wall(job),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    print(json.dumps(contacts(parser.parse_args().job)))

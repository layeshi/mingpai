"""V22.8, offline acquisition diagnostics. No inference imports from this file."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT / "brain/virtual"))
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "2")


def studio_shot():
    """Blender interpreter. The workbench is a new lighting condition."""
    sys.dont_write_bytecode = True
    import labels
    import scene

    s = scene.s
    s.render.resolution_x = labels.W = 2048
    s.render.resolution_y = labels.Hpx = 1152
    s.render.resolution_percentage = 100
    s.render.fps = 30
    s.render.engine = "BLENDER_WORKBENCH"
    s.display.render_aa = "OFF"
    s.display.shading.color_type = "TEXTURE"
    for material in scene.b.data.materials:
        if material.node_tree:
            nodes = material.node_tree.nodes
            if "Principled BSDF" in nodes:
                material.diffuse_color = nodes["Principled BSDF"].inputs[0].default_value
            if "Image Texture" in nodes:
                nodes.active = nodes["Image Texture"]
    for tile, _ in scene.tiles.values():
        mesh = tile.data
        if mesh.uv_layers:
            continue
        uv = mesh.uv_layers.new(name="Map")
        for loop in mesh.loops:
            v = mesh.vertices[loop.vertex_index].co
            uv.data[loop.index].uv = (0.5 + v.x / labels.D, 0.5 + v.z / labels.H)
    dest = Path(os.environ["TAKE"])
    first = int(os.environ["CAPTURE_FIRST"])
    with (dest / "frames.jsonl").open("w") as fp:
        for i in range(90):
            row = labels.sample(i, 30, first / 5)
            row["game_time"] = round(first / 5 + i / 30, 6)
            for tile in row["tiles"]:
                tile["quad_px"] = (labels.np.array(tile["quad_px"]) / 2).tolist()
            s.render.filepath = str(dest / f"{i:03}.jpg")
            scene.b.ops.render.render(write_still=True)
            print(json.dumps(row, separators=(",", ":")), file=fp)


if __name__ == "__main__" and "--studio-shot" in sys.argv:
    studio_shot()
    raise SystemExit(0)


import cv2
import numpy as np
from adaptive_sample import AdaptiveSampler
from dataset import wall_id
from dual_reader import layout
from evaluate import match
from moving import Moving
from observe import camera, thumbnail
from regions import region
from v19 import VisionReader
from v182 import Observer

BUILD = ROOT / "build"
LIMIT = 500_000_000
WINDOWS = (15, 30, 60)
STRATEGIES = ("motion", "sharp", "both")
RINGS = {f"ring_{n}_{method}": (n, method) for n in WINDOWS for method in STRATEGIES}
MODES = [f"5p{i}" for i in range(6)] + ["dynamic", "15", "30", *RINGS]
CLOCK = time.perf_counter


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ms(i):
    return i * 1000 / 30


def fixed(i, rate=5, phase=0):
    if rate not in (5, 15, 30) or not 0 <= phase < 30 // rate or i < 0:
        raise ValueError("invalid 30 Hz grid")
    return i % (30 // rate) == phase


def complete(previous, trigger, *durations):
    if not all(math.isfinite(x) and x >= 0 for x in (previous, trigger, *durations)):
        raise ValueError("invalid clock")
    return max(previous, trigger) + sum(durations)


def features(image, prev):
    zone = image[image.shape[0] // 2 :]
    gray = cv2.cvtColor(cv2.resize(zone, (320, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    motion = 255.0 if prev is None else cv2.mean(cv2.absdiff(gray, prev))[0]
    sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    return gray, motion, sharp


def best(rows, method):
    # Unitless equal-weight ranks, prefer newer on ties.
    motion = sorted(rows, key=lambda r: (r[1], -r[0]))
    sharp = sorted(rows, key=lambda r: (-r[2], -r[0]))
    if method == "motion":
        return motion[0]
    if method == "sharp":
        return sharp[0]
    if method != "both":
        raise ValueError(method)
    ranks = {r[0]: j for j, r in enumerate(motion)}
    return min(enumerate(sharp), key=lambda x: (x[0] + ranks[x[1][0]], -x[1][0]))[1]


class Ring:
    """Store only non-baseline samples. An event is a pixel motion burst, never a label."""

    def __init__(self, length, method):
        if length not in WINDOWS or method not in STRATEGIES:
            raise ValueError("invalid buffer")
        self.length, self.method = length, method
        self.rows = deque()
        self.previous = None
        self.last = -1
        self.active = False
        self.review_at = -1

    def push(self, i, image, burst):
        if i != self.last + 1:
            raise ValueError("expected consecutive native frames")
        self.last = i
        while self.rows and self.rows[0][0] <= i - self.length:
            self.rows.popleft()
        self.previous, motion, sharp = features(image, self.previous)
        if not fixed(i):
            self.rows.append((i, motion, sharp, image))
        if burst and not self.active:
            self.review_at = i + 5
        trigger = (self.active and not burst) or (burst and i == self.review_at)
        self.active = burst
        if not trigger:
            return None
        self.review_at = i + 6
        return self.take(i)

    def take(self, trigger):
        if trigger != self.last:
            raise ValueError("trigger must be current")
        candidates = [r for r in self.rows if trigger - self.length < r[0] < trigger]
        if candidates:
            row = best(candidates, self.method)
            self.rows.remove(row)
            return row[0], row[3]


class Pipeline:
    def __init__(self):
        self.reader, self.areas, self.grip = VisionReader(), layout(), Moving()

    def close(self):
        self.reader.worker.shutdown()

    def reset(self):
        self.prev, self.obs, self.count = None, Observer(), 0

    def read(self, i, image, old):
        # Supplemental reads are single-frame evidence. Never run the ledger backwards.
        raw = self.reader.read(image)
        tiles = [dict(t) for t in raw]
        size = list(image.shape[:2][::-1])
        direct = []
        for t, (p, xy) in zip(tiles, self.areas.describe(tiles, size)):
            t["prob"] = p.astype(float).round(6).tolist()
            t["xy"] = xy.astype(float).round(3).tolist()
            reg = region(p)
            if reg["zone"] == "hand" and reg["seat"] == 0 and t["code"]:
                direct.append(t["code"])
        result = {"src": i, "raw": raw, "direct": sorted(direct), "ready": None, "public": None}
        if old:
            return result
        thumb = thumbnail(image)
        h = camera(self.prev, thumb)
        self.prev = thumb
        if h is not None and self.grip is not None:
            tiles = self.grip.combine(tiles, self.grip.candidates(image), 0.38)
        row = {
            "frame": self.count,
            "t_ms": round(ms(i), 3),
            "size": size,
            "tiles": tiles,
            "motion": h.tolist() if h is not None else None,
        }
        self.count += 1
        memory = self.obs.step(row, image, self.reader)["memory"]
        items = memory["items"]
        if memory["turn"]["state"] == "ready":
            result["ready"] = sorted(t["code"] for t in items if t["zone"] == "hand" and t["code"])
        result["public"] = [
            (t["zone"], t["seat"], t["code"])
            for t in items
            if t["zone"] in ("river", "meld") and t["code"]
        ]
        return result


def infer(video, mode, model):
    """Sequential decoder, single FIFO service clock. No source annotations."""
    model.reset()
    ring = Ring(*RINGS[mode]) if mode in RINGS else None
    sampler = AdaptiveSampler() if ring or mode == "dynamic" else None
    rows = []
    elapsed = Counter()
    clock = 0.0
    start = CLOCK()
    cap = cv2.VideoCapture(str(video))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - 30) > 1e-5:
            raise ValueError("native 30 fps required")
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        before = start
        for i in range(n):
            ok, image = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - ms(i)) > 0.1:
                raise ValueError(f"missing or non-native PTS at {i}")
            decode = (CLOCK() - before) * 1000
            tic = CLOCK()
            decision = sampler.step(ms(i), image) if sampler else None
            extra = ring.push(i, image, decision.in_burst) if ring else None
            if mode == "dynamic":
                live = decision.emit
            elif mode.startswith("5p"):
                live = fixed(i, 5, int(mode[2:]))
            else:
                live = fixed(i, 5 if ring else int(mode))
            selection = (CLOCK() - tic) * 1000
            elapsed.update(decode=decode, select_retrieve=selection)
            clock = complete(clock, ms(i), decode, selection)
            for src, im in ([(i, image)] if live else []) + ([extra] if extra else []):
                tic = CLOCK()
                record = model.read(src, im, src != i)
                service = (CLOCK() - tic) * 1000
                clock = complete(clock, ms(i), service)
                elapsed["review" if src != i else "live"] += service
                rows.append(
                    dict(record, trigger=i, done=clock, service=service, fetch=selection, decode=decode)
                )
            before = CLOCK()
    finally:
        cap.release()
    elapsed["wall"] = (CLOCK() - start) * 1000
    if len({r["src"] for r in rows}) != len(rows) or any(r["src"] > r["trigger"] for r in rows):
        raise ValueError("reused or future frame")
    return n, rows, {k: round(v, 3) for k, v in elapsed.items()}


def stamp(row, stop):
    i, trigger = row["src"], row["trigger"]
    return {
        "frame": i,
        "trigger": trigger,
        "pts_ms": round(ms(i), 3),
        "trigger_ms": round(ms(trigger), 3),
        "done_ms": round(row["done"], 3),
        "margin_ms": round(stop * 1000 - row["done"], 3),
        "decode_ms": round(row["decode"], 3),
        "select_fetch_ms": round(row["fetch"], 3),
        "inference_confirm_ms": round(row["service"], 3),
    }


def score(run, truth, seat, start, stop, tid, settled):
    n, rows, timing = run
    if n != len(truth) or not n:
        raise ValueError("length mismatch")
    target = sorted(
        t["code"] for t in truth[math.ceil(stop * 30) - 1] if t["zone"] == "hand" and t["seat"] == seat
    )
    hits = {}
    counts = Counter()
    public_read, public_seen = set(), set()
    reviews = []
    for row in rows:
        i = row["src"]
        if row["trigger"] != i:
            reviews.append(stamp(row, stop))
        if not start <= i / 30 < stop:
            continue
        cards = truth[i]
        if row["public"] is not None:
            expected = Counter(
                (t["zone"], (t["seat"] - seat) % 4, t["code"])
                for t in cards
                if t["zone"] in ("river", "meld")
            )
            counts["excess"] += sum((Counter(row["public"]) - expected).values())
        if i / 30 >= settled:
            for field in ("ready", "direct"):
                if row[field] == target and target:
                    hits.setdefault(field, stamp(row, stop))
                elif field == "ready" and row[field] is not None:
                    counts["wrong_ready"] += 1
        pred = row["raw"]
        links = match([{"quad": t["quad_px"]} for t in cards], pred)
        for j, t in enumerate(cards):
            if t["surface"] != "face" or not t["visible"]:
                continue
            name = pred[links[j]]["code"] if j in links else None
            clear = t["visible"] >= 64 and cv2.contourArea(np.float32(t["quad_px"])) >= 320
            if t["id"] == tid:
                counts["seen"] += 1
                counts["clear"] += int(clear)
                if name == t["code"]:
                    hits.setdefault("any", stamp(row, stop))
                    if clear:
                        hits.setdefault("draw", stamp(row, stop))
                elif name:
                    counts["draw_wrong"] += 1
            if clear and t["zone"] in ("river", "meld"):
                counts["public_clear"] += 1
                public_seen.add(t["id"])
                if name == t["code"]:
                    counts["public_right"] += 1
                    public_read.add(t["id"])
                elif name:
                    counts["public_wrong"] += 1
    return {
        "frames": len(rows),
        "sampled": [r["src"] for r in rows],
        "reviews": reviews,
        "hit": hits,
        "counts": dict(counts),
        "public_ids": sorted(public_read),
        "public_missed": sorted(public_seen - public_read),
        "timing_ms": timing,
    }


def stats(values):
    if not values:
        return {}
    return {
        "mean": round(float(np.mean(values)), 3),
        "min": round(min(values), 3),
        "p50": round(float(np.median(values)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "max": round(max(values), 3),
    }


def summarize(clips, mode):
    runs = [c["modes"][mode] for c in clips]
    total = Counter()
    times = Counter()
    for r in runs:
        total.update(r["counts"])
        times.update(r["timing_ms"])
    summary = {
        "frames": sum(r["frames"] for r in runs),
        "reviews": sum(len(r["reviews"]) for r in runs),
        "timing_ms": {k: round(v, 3) for k, v in times.items()},
        "counts": dict(total),
        "lost_public": sum(len(r["lost_vs_30"]) for r in runs),
    }
    for name in ("draw", "any", "ready", "direct"):
        margins = [r["hit"][name]["margin_ms"] for r in runs if name in r["hit"]]
        summary[name] = {
            "clips": len(margins),
            "timely": sum(x > 0 for x in margins),
            "margin_ms": stats(margins),
        }
    return summary


def compare(runs, truth, seat, start, stop, tid, settled):
    results = {k: score(v, truth, seat, start, stop, tid, settled) for k, v in runs.items()}
    for m in results.values():
        m["lost_vs_30"] = sorted(set(results["30"]["public_ids"]) - set(m["public_ids"]))
    return results


def v19(model):
    clips = []
    for group in ("shots", "controls", "mid"):
        for video in sorted((BUILD / "v19" / group).glob("*/video.mp4")):
            job = video.parent
            runs = {mode: infer(video, mode, model) for mode in MODES}
            meta, record = load(job / "events.json"), load(job / "record.json")
            cfg = meta["config"]
            seat = cfg["seat"]
            own = [e for e in meta["events"] if e["seat"] == seat]
            draw = next(e for e in own if e["action"] == "DRAW")
            stop = next(e["time"] for e in own if e["action"] == "PLAY" and e["time"] > draw["time"])
            truth = [
                json.loads(line)["tiles"] for line in (job / "frames.jsonl").read_text().splitlines()
            ]
            modes = compare(runs, truth, seat, draw["time"], stop, draw["tiles"][0], draw["end"])
            clips.append(
                {
                    "clip": f"{group}/{job.name}",
                    "wall": wall_id(record["wall"]),
                    "profile": cfg.get("v19_condition", cfg.get("v19_profile", "reference")),
                    "sha256": sha(video),
                    "draw_id": draw["tiles"][0],
                    "play_s": stop,
                    "modes": modes,
                }
            )
            print(len(clips), job.name, modes["30"]["hit"], flush=True)
    if len(clips) != 15:
        raise ValueError("expected 15 clips")
    summary = {k: summarize(clips, k) for k in MODES}
    return {
        "clips": clips,
        "summary": summary,
        "phase_sd": {
            field: float(np.std([summary[f"5p{i}"][field]["clips"] for i in range(6)]))
            for field in ("draw", "ready", "direct")
        },
    }


# Only the renderer and post-hoc evaluator know about the studio, actions or tile IDs.
from copy import deepcopy

from motion import rot, rx
from trajectory import Performance

BLENDER = "/opt/homebrew/bin/blender"
D, H, B = (v * 38 / 42 for v in (3.03, 4.2, 2.22))
CORNERS = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * [D / 2, H / 2]
GRID = np.array(
    [(x, y) for x in np.linspace(-D * 0.43, D * 0.43, 8) for y in np.linspace(-H * 0.448, H * 0.448, 10)]
)
NATIVE = (2048, 1152)
GLOBAL = (1024, 576)
FRAMES = 90
ROI = ((0, 896), (1536, 896))


def camera_pose(perf, t):
    x, y, z, pitch, yaw, roll = perf.view(t)
    return np.array([x, y, z]), rot(-math.radians(yaw)) @ rx(math.radians(90 - pitch)) @ rot(
        math.radians(roll)
    )


def project(points, eye, axes):
    q = (points - eye) @ axes
    return q[..., :2] * (np.array([-1.0, 1.0]) * (1024 * float(np.float32(21.6)) / 36)) / np.minimum(
        -0.001, q[..., 2:3]
    ) + [512, 288]


def geometry(perf, t, ids=range(108)):
    eye, axes = camera_pose(perf, t)
    states = [perf.state(i, t) for i in ids]
    p = np.array([s[2] for s in states])
    R = np.array([rot(q[4]) @ rx(q[3]) for q in p])
    normals = R[:, :, 1]
    rel = ((eye - p[:, :3]) * normals).sum(1)
    offsets = np.where(rel < 0, -B / 2, 1.11)
    center = p[:, :3] + offsets[:, None] * normals
    basis = R[:, :, [0, 2]].transpose(0, 2, 1)
    quads = project(center[:, None] + CORNERS @ basis, eye, axes)
    surfaces = np.where(abs(rel) <= abs(offsets), "edge", np.where(rel < 0, "face", "back"))
    return eye, axes, states, quads, surfaces, center, basis, normals, offsets


def cases():
    base = BUILD / "v21/new"
    folder = BUILD / "v22/04-hand"
    keys = load(folder / "ablation.json")["unseen_keys"] + ["3540452/316"]
    turns = {(r["seed"], r["frame"]): r for r in load(folder / "draw_audit.json")["turns"]}
    plans = {}
    for ref in load(base / "selection.json"):
        if ref["group"] in ("rounds", "repeat"):
            job = base / ref["group"] / ref["clip"]
            plans[load(job / "plan.json")["config"]["seed"]] = (job, ref)
    for key in keys:
        seed, end = map(int, key.split("/"))
        job, ref = plans[seed]
        plan, spec = load(job / "plan.json"), load(job / "settings.json")
        if (
            sha(job / "plan.json") != ref["plan"]
            or sha(job / "settings.json") != ref["settings"]
            or wall_id(plan["record"]["wall"]) != ref["wall"]
            or spec["format"] != [*GLOBAL, 5]
            or spec["start"] != 0
        ):
            raise ValueError("frozen input changed")
        viewer = plan["config"]["seat"]
        event, play = [e for e in plan["events"] if e["seat"] == viewer and e["time"] < (end + 1) / 5][
            -2:
        ]
        audit = turns[seed, end]
        if (
            event["action"] != audit["action"]
            or play["action"] != "PLAY"
            or math.ceil(play["time"] * 5) - 1 != end
        ):
            raise ValueError("wrong target")
        first = end - 12  # 2.4 s before original final frame, 0.6 s after.
        if event["action"] == "DRAW" and event["time"] < first / 5:
            raise ValueError("draw outside window")
        yield {
            "key": key,
            "job": job,
            "ref": ref,
            "plan": plan,
            "event": event,
            "play": play,
            "original_source": audit["baseline_source"],
            "first": first,
            "viewer": viewer,
        }


def pause(plan, at):
    """Delay the next reach and discard by 300 ms, leaving the camera on its original clock."""
    p = deepcopy(plan)
    for segment in (s for track in p["tracks"] for s in track):
        if segment[0] >= at:
            segment[0] += 0.3
            segment[1] += 0.3
    for h in p["holds"]:
        if h[3] >= at:
            h[3] += 0.3
            h[4] += 0.3
    # Performance.view uses original event times. Keeps camera and head jitter identical.
    return p


def original_rows(c):
    with (c["job"] / "frames.jsonl").open() as f:
        for i, line in enumerate(f):
            if i >= c["first"] + FRAMES // 6:
                break
            if i >= c["first"]:
                yield json.loads(line)


def verify(c):
    old = list(original_rows(c))
    perf = Performance(c["plan"])
    err = 0.0
    cap = cv2.VideoCapture(str(c["job"] / "video.mp4"))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["first"] - 8)
        while cap.grab() and cap.get(cv2.CAP_PROP_POS_MSEC) < (c["first"] - 1) * 200 - 0.1:
            pass
        for k, row in enumerate(old):
            idx = c["first"] + k
            t = idx / 5
            ok, im = cap.read()
            eye, axes, states, quads, surfaces, *_ = geometry(perf, t)
            if (
                not ok
                or im.shape[:2] != GLOBAL[::-1]
                or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - 200 * idx) > 0.1
                or row["frame"] != idx
                or row["game_time"] != round(t, 6)
                or row["t_ms"] != idx * 200
                or row["eye_cm"] != eye.round(5).tolist()
                or row["camera_to_world"] != axes.round(7).tolist()
                or len(row["tiles"]) != 108
            ):
                raise ValueError(f"original clock or camera mismatch at {idx}")
            for j, r in enumerate(row["tiles"]):
                s, zone, p = states[j]
                if (
                    r["id"] != j
                    or r["surface"] != surfaces[j]
                    or r["seat"] != s
                    or r["zone"] != zone
                    or r["xyz_cm"] != p[:3].round(3).tolist()
                    or r["rx_rz_rad"] != p[3:].round(5).tolist()
                ):
                    raise ValueError(f"original pose mismatch at {idx}/{j}")
            err = max(err, float(abs(quads - [r["quad_px"] for r in row["tiles"]]).max()))
    finally:
        cap.release()
    if len(old) != FRAMES // 6 or err > 0.00501:
        raise ValueError("projection mismatch")
    return {
        "anchors": len(old),
        "poses": len(old) * 108,
        "max_error_px": err,
        "plan_sha256": c["ref"]["plan"],
        "wall": c["ref"]["wall"],
        "original": str(c["job"].relative_to(ROOT)),
    }


def bounds(c):
    # No visibility claim from projection alone when even one corner enters frame.
    perf = Performance(c["plan"])
    event, stop = c["event"], c["play"]["time"]
    tid = event["tiles"][0]
    start = event["time"]

    def face(t):
        _, _, _, q, surfaces, center, basis, *_ = geometry(perf, t, [tid])
        if surfaces[0] != "face":
            return None
        inset = project(center[0] + GRID @ basis[0], *camera_pose(perf, t))
        return float(q[0, :, 1].min()), float(inset[:, 1].min())

    out = {}
    for rate in (5, 30, 1000):
        samples = [
            (i / rate, v)
            for i in range(math.ceil(start * rate), math.ceil(stop * rate))
            if (v := face(i / rate)) is not None
        ]
        out[str(rate)] = {
            "face_samples": len(samples),
            "nearest_edge_px": round(min(v[0] for _, v in samples) - 576, 3),
            "nearest_grid_px": round(min(v[1] for _, v in samples) - 576, 3),
            "corner_inside_ms_before_play": [
                round((stop - t) * 1000, 3) for t, v in samples if v[0] < 576
            ],
        }
    return out


def proxy_hand(image, ids, perf, t, eye, axes):
    """CPU-only proxy for the studio grip. Occlusion is approximate in this arm."""
    for side in (-1, 1):
        grip = perf.grip(0, side, t)
        if not grip:
            continue
        pose, weight, closed, _ = grip
        center = pose[:3] * weight + np.array([-25 * side, -43, 2]) * (1 - weight)
        palm = center + [-0.8 * side, -3, 6.0]
        wrist = palm + [-side, -6.0, 1.5]
        points = [palm, wrist]
        for i in range(4):
            d = side * (1.35 - i * 1.7)
            points += [center + [d, 0, 5], center + [d, 1.8 + 1 - closed, 1 + i * 0.5]]
        points.extend([center + [side * 2.0, -3, 4], center + [side * 1.1, -2, 0.6]])
        uv = np.rint(project(np.array(points), eye, axes) * 2).astype(int)
        for j in range(0, len(uv), 2):
            a, b = tuple(uv[j]), tuple(uv[j + 1])
            for dst, color, w in (
                (image, (94, 130, 172), 163 if not j else 41),
                (image, (127, 167, 210), 154 if not j else 37),
                (ids, 0, 163 if not j else 41),
            ):
                cv2.line(dst, a, b, color, w)


def cpu_frame(perf, t, textures):
    """Perspective software rasterization at native resolution from physical poses."""
    eye, axes, states, q, sides, centers, basis, normals, offsets = geometry(perf, t)
    image = np.full((1152, 2048, 3), (112, 92, 21), np.uint8)
    ids = np.zeros((1152, 2048), np.uint8)
    samples = project(centers[:, None] + GRID @ basis, eye, axes) * 2
    inside = ((samples >= 0) & (samples < NATIVE)).all(2)
    other = project(
        centers[:, None]
        + CORNERS @ basis
        - np.sign(offsets)[:, None, None] * normals[:, None] * (B / 2 + 1.11),
        eye,
        axes,
    )
    bodies = np.rint(np.concatenate((q, other), axis=1) * 2).astype(np.int32)
    front = np.float32(q * 2)
    for k in np.argsort((centers - eye) @ axes[:, 2]):
        x, y, w, h = cv2.boundingRect(bodies[k])
        if x + w <= 0 or x >= 2048 or y + h <= 0 or y >= 1152:
            continue
        hull = cv2.convexHull(bodies[k])
        cv2.fillConvexPoly(image, hull, (193, 211, 223))
        cv2.polylines(image, [hull], True, (85, 85, 80), 2, cv2.LINE_AA)
        cv2.fillConvexPoly(ids, hull, 0)
        poly = bodies[k, :4]
        if sides[k] == "edge":
            continue
        cv2.fillConvexPoly(ids, poly, int(k + 1))
        if sides[k] == "back":
            cv2.fillConvexPoly(image, poly, (139, 77, 32))
        else:
            x, y, w, h = cv2.boundingRect(poly)
            a, b = max(x, 0), max(y, 0)
            patch = image[b : y + h, a : x + w] if x + w > 0 and y + h > 0 else None
            if patch is None or not patch.size:
                continue
            texture = textures[k]
            src = np.float32(
                [
                    [0, 0],
                    [texture.shape[1] - 1, 0],
                    [texture.shape[1] - 1, texture.shape[0] - 1],
                    [0, texture.shape[0] - 1],
                ]
            )
            matrix = cv2.getPerspectiveTransform(src, front[k] - np.float32([a, b]))
            cv2.warpPerspective(
                texture, matrix, patch.shape[1::-1], dst=patch, borderMode=cv2.BORDER_TRANSPARENT
            )
        cv2.polylines(image, [poly], True, (117, 115, 104), 2, cv2.LINE_AA)
    proxy_hand(image, ids, perf, t, eye, axes)
    x, y = np.clip(samples, 0, [2047, 1151]).astype(int).transpose(2, 0, 1)
    seen = ((ids[y, x] == np.arange(1, 109)[:, None]) & inside).sum(1)
    cards = [
        {
            "id": i,
            "zone": zone,
            "seat": s,
            "code": code(perf, i),
            "surface": str(sides[i]),
            "visible": int(seen[i]),
            "in_frame": int(inside[i].sum()),
            "quad_px": q[i].round(2).tolist(),
        }
        for i, (s, zone, _) in enumerate(states)
    ]
    return image, cards


def code(perf, i):
    k = perf.plan["record"]["wall"][i]
    return "WBT"[k // 9] + str(k % 9 + 1)


def render_cpu(folder, c, delay):
    p = pause(c["plan"], c["play"]["time"]) if delay else c["plan"]
    perf = Performance(p)
    textures = [cv2.imread(str(BUILD / "virtual/ocean" / (code(perf, i) + ".png"))) for i in range(108)]
    writer = cv2.VideoWriter(str(folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, NATIVE)
    if not writer.isOpened():
        raise RuntimeError("no native video encoder")
    try:
        with (folder / "frames.jsonl").open("w") as fp:
            for i in range(FRAMES):
                t = (6 * c["first"] + i) / 30
                image, cards = cpu_frame(perf, t, textures)
                writer.write(image)
                print(
                    json.dumps(
                        {"frame": i, "game_time": round(t, 6), "tiles": cards}, separators=(",", ":")
                    ),
                    file=fp,
                )
    finally:
        writer.release()


def check_clip(folder, c):
    cap = cv2.VideoCapture(str(folder / "video.mp4"))
    try:
        with (folder / "frames.jsonl").open() as f:
            for i in range(FRAMES):
                row = json.loads(next(f))
                ok, im = cap.read()
                if (
                    not ok
                    or im.shape[:2] != NATIVE[::-1]
                    or len(row["tiles"]) != 108
                    or row["frame"] != i
                    or row["game_time"] != round((6 * c["first"] + i) / 30, 6)
                    or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - ms(i)) > 0.1
                ):
                    raise ValueError("bad clip/annotation")
            if f.readline() or cap.grab():
                raise ValueError("extra frames")
    finally:
        cap.release()


def render_set(out, engine):
    if FRAMES != 90:
        raise ValueError("only 3 s allowed")
    jobs = list(cases())
    checks = [verify(c) for c in jobs]
    times = {}
    for c, check in zip(jobs, checks):
        for delay in (False, True):
            folder = clip_dir(out, c, delay)
            folder.mkdir(parents=True, exist_ok=True)
            tic = CLOCK()
            if engine == "blender":
                render_blender(folder, c, delay, max(1, 270 - sum(times.values())))
            else:
                render_cpu(folder, c, delay)
            times[folder.name] = round(CLOCK() - tic, 3)
            check_clip(folder, c)
            print(folder.name, times[folder.name], flush=True)
            save(
                folder / "receipt.json",
                {
                    "engine": engine,
                    "seconds": times[folder.name],
                    "delay_s": 0.3 if delay else 0,
                    "plan": check["plan_sha256"],
                    "video": sha(folder / "video.mp4"),
                    "labels": sha(folder / "frames.jsonl"),
                },
            )
    return times


def clip_dir(out, c, delay):
    return out / "clips" / (c["key"].replace("/", "-") + ("-hold" if delay else "-native"))


def render_blender(folder, c, delay, budget):
    path = folder / "plan.json"
    save(path, pause(c["plan"], c["play"]["time"]) if delay else c["plan"])
    env = dict(
        os.environ,
        TAKE=str(folder.resolve()),
        MINGJU_SHOT=str(path.resolve()),
        CAPTURE_FIRST=str(c["first"]),
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(
        [
            BLENDER,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            str(Path(__file__).resolve()),
            "--",
            "--studio-shot",
        ],
        cwd=ROOT,
        env=env,
        check=True,
        timeout=budget,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            "30",
            "-i",
            str(folder / "%03d.jpg"),
            "-frames:v",
            "90",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "15",
            str(folder / "video.mp4"),
        ],
        check=True,
    )
    for i in range(FRAMES):
        (folder / f"{i:03}.jpg").unlink()
    path.unlink()


def blender_ready():
    proc = subprocess.run(
        [BLENDER, "-b", "--factory-startup", "--python-expr", "import bpy;print('studio-ready')"],
        capture_output=True,
        timeout=15,
        check=False,
    )
    return proc.returncode == 0 and b"studio-ready" in proc.stdout


def hd_read(model, raw, image):
    """Use global boxes unchanged. Only substitute native pixels in fixed HD strips."""
    patches = [image[y : y + 256, x : x + 512] for x, y in ROI]
    return hd_patches(model, raw, patches)


def hd_patches(model, raw, patches):
    from features import CODES, rectify

    tiles = [dict(t) for t in raw]
    crops, targets = [], []
    for (x, y), patch in zip(ROI, patches, strict=True):
        for tile in tiles:
            if tile["surface"] != "face" or tile["state"] not in ("clear", "uncertain", "small"):
                continue
            q = np.float32(tile["quad"]) * 2 - np.float32([x, y])
            if (q >= 0).all() and (q < [512, 256]).all():
                crops.append(rectify(patch, q))
                targets.append(tile)
    if crops:
        for tile, p in zip(targets, model.reader.classify(crops)):
            k = int(p.argmax())
            threshold = max(0.96, model.reader.accept) if tile["border"] else model.reader.accept
            tile["code"] = CODES[k] if k < len(CODES) and p[k] >= threshold else None
    hand = sorted(
        t["code"]
        for t, (p, _) in zip(tiles, model.areas.describe(tiles, list(GLOBAL)))
        if t["code"] and region(p)["zone"] == "hand" and region(p)["seat"] == 0
    )
    return tiles, hand, len(crops)


def probe_frames(video, model, delay):
    """Measure stateless calls once per unique frame. Charge each dispatch in full."""
    model.reset()
    modes = ["30", "5p0", "ring_15_both"] + ([] if delay else ["roi"])
    runs = {m: [] for m in modes}
    clocks, costs = Counter(), {m: Counter() for m in modes}
    sampler, ring = AdaptiveSampler(), Ring(15, "both")
    raw = {}
    tic = CLOCK()
    cap = cv2.VideoCapture(str(video))
    try:
        for i in range(FRAMES):
            ok, image = cap.read()
            if (
                not ok
                or image.shape[:2] != NATIVE[::-1]
                or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - ms(i)) > 0.1
            ):
                raise ValueError("bad native timebase")
            small = cv2.resize(image, GLOBAL, interpolation=cv2.INTER_AREA)
            decode = (CLOCK() - tic) * 1e3
            tic = CLOCK()
            d = sampler.step(ms(i), small)
            extra = ring.push(i, small, d.in_burst)
            selection = (CLOCK() - tic) * 1e3
            tic = CLOCK()
            row = model.read(i, small, True)
            service = (CLOCK() - tic) * 1e3
            raw[i] = row, service
            if not delay:
                tic = CLOCK()
                high, hand, n = hd_read(model, row["raw"], image)
                hd_ms = (CLOCK() - tic) * 1e3
                costs["roi"]["patches"] += n
            for m in modes:
                duration = selection if m in RINGS else 0.0
                clocks[m] = complete(clocks[m], ms(i), decode, duration)
                costs[m].update(decode=decode, select_retrieve=duration)
                sources = [i] if fixed(i) or m in ("30", "roi") else []
                if m in RINGS and extra:
                    sources.append(extra[0])
                for j in sources:
                    rec, latency = raw[j]
                    if m == "roi":
                        rec = dict(rec, raw=high, direct=hand)
                        latency += hd_ms
                    costs[m]["reader"] += latency
                    clocks[m] = complete(clocks[m], ms(i), latency)
                    runs[m].append(
                        dict(
                            rec, trigger=i, done=clocks[m], service=latency, decode=decode, fetch=duration
                        )
                    )
            tic = CLOCK()
    finally:
        cap.release()
    return {m: (FRAMES, rows, dict(costs[m])) for m, rows in runs.items()}


def original_chi(c, model):
    cap = cv2.VideoCapture(str(c["job"] / "video.mp4"))
    model.reset()
    clock = 0.0
    records = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["first"] - 8)
        while cap.grab() and cap.get(cv2.CAP_PROP_POS_MSEC) < (c["first"] - 1) * 200 - 0.1:
            pass
        for i in range(FRAMES // 6):
            tic = CLOCK()
            ok, im = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - (c["first"] + i) * 200) > 0.1:
                raise ValueError("original PTS mismatch")
            rec = model.read(i * 6, im, False)
            clock = complete(clock, i * 200, (CLOCK() - tic) * 1000)
            records.append(dict(rec, done=clock))
    finally:
        cap.release()
    rows = list(original_rows(c))
    result = []
    for row, rec in zip(rows, records):
        if not c["event"]["end"] <= row["game_time"] < c["play"]["time"]:
            continue
        hand = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == c["viewer"]]
        target = sorted(t["code"] for t in hand)
        links = match([{"quad": t["quad_px"]} for t in hand], rec["raw"])
        result.append(
            {
                "frame": row["frame"],
                "minimum_visible": min(t["visible"] for t in hand),
                "count": len(hand),
                "matched_correct": sum(
                    rec["raw"][j]["code"] == hand[i]["code"] for i, j in links.items()
                ),
                "direct": rec["direct"] == target,
                "ready": rec["ready"] == target,
                "margin_ms": round(1000 * (c["play"]["time"] - c["first"] / 5) - rec["done"], 3),
            }
        )
    return result


def experiment_two(out, model):
    windows = []
    for c in cases():
        check = verify(c)
        draw = c["event"]["action"] == "DRAW"
        tid = c["event"]["tiles"][0] if draw else None
        offset = c["first"] / 5
        item = {
            "key": c["key"],
            "verification": check,
            "action": c["event"]["action"],
            "start_s": offset,
            "action_s": c["event"]["time"],
            "settled_s": c["event"]["end"],
            "play_s": c["play"]["time"],
            "source_5fps": c["original_source"],
            "condition": "new_simulation",
            "final_eligible": None,
        }
        if draw:
            item["projection"] = bounds(c)
            item["original_visible"] = sum(
                r["tiles"][tid]["surface"] == "face" and r["tiles"][tid]["visible"] > 0
                for r in original_rows(c)
                if c["event"]["time"] <= r["game_time"] < c["play"]["time"]
            )
        else:
            item["original_chi"] = original_chi(c, model)
        for delay in (False, True):
            folder = clip_dir(out, c, delay)
            receipt = load(folder / "receipt.json")
            if (
                receipt["plan"] != check["plan_sha256"]
                or receipt["video"] != sha(folder / "video.mp4")
                or receipt["labels"] != sha(folder / "frames.jsonl")
                or receipt["delay_s"] != delay * 0.3
            ):
                raise ValueError("stale or mismatched clip")
            runs = probe_frames(folder / "video.mp4", model, delay)
            rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
            stop = c["play"]["time"] + delay * 0.3 - offset
            result = compare(
                runs,
                [r["tiles"] for r in rows],
                c["viewer"],
                c["event"]["time"] - offset,
                stop,
                tid,
                c["event"]["end"] - offset,
            )
            detail = {"clip": folder.name, "receipt": receipt, "modes": result}
            if draw:
                detail["visible"] = [
                    (r["frame"], r["tiles"][tid]["visible"])
                    for r in rows
                    if c["event"]["time"] <= r["game_time"] < stop + offset
                    and r["tiles"][tid]["surface"] == "face"
                    and r["tiles"][tid]["visible"]
                ]
            else:
                detail["all_clear"] = [
                    r["frame"]
                    for r in rows
                    if c["event"]["end"] <= r["game_time"] < stop + offset
                    and min(
                        t["visible"]
                        for t in r["tiles"]
                        if t["zone"] == "hand" and t["seat"] == c["viewer"]
                    )
                    >= 64
                ]
            item["hold" if delay else "base"] = detail
        if draw:
            m = item["base"]["modes"]
            if item["projection"]["30"]["nearest_edge_px"] > 0 and not item["base"]["visible"]:
                category = "C-out-of-frame"
            elif "draw" in m["30"]["hit"] and "draw" not in m["5p0"]["hit"]:
                category = "A"
            elif "draw" in m["roi"]["hit"] and "draw" not in m["30"]["hit"]:
                category = "B"
            else:
                category = "unresolved"
        else:
            category = "CHI-late"
        item["class"] = category
        windows.append(item)
        print(item["key"], category, item["hold"]["modes"]["30"]["hit"], flush=True)
    return windows


def budget(peak):
    if not math.isfinite(peak) or peak < 0:
        raise ValueError("invalid peak")
    return {
        "bytes": peak,
        "MB": round(peak / 1e6, 3),
        "accept": peak <= LIMIT,
        "verdict": "PASS" if peak <= LIMIT else "RED_REJECT",
    }


def yuv420(w, h, n):
    if w % 2 or h % 2 or min(w, h, n) <= 0:
        raise ValueError("invalid 8-bit planar YUV420 dimensions")
    return w * h * 3 // 2 * n


def peak(child=False):
    raw = resource.getrusage(resource.RUSAGE_CHILDREN if child else resource.RUSAGE_SELF).ru_maxrss
    return raw if sys.platform == "darwin" else raw * 1024


def h264(video):
    def ff(*args, data=None):
        return subprocess.run(
            ["ffmpeg", "-v", "error", "-threads", "1", *args],
            input=data,
            capture_output=True,
            timeout=90,
            check=False,
        )

    command = ["-i", str(video), "-frames:v", "60", "-an", "-pix_fmt", "yuv420p", "-g", "15", "-bf", "0"]
    t = CLOCK()
    hw = ff(*command, "-c:v", "h264_videotoolbox", "-allow_sw", "0", "-b:v", "8M", "-f", "h264", "-")
    if hw.returncode:
        t = CLOCK()
        enc = ff(
            *command,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-keyint_min",
            "15",
            "-sc_threshold",
            "0",
            "-crf",
            "20",
            "-f",
            "h264",
            "-",
        )
        enc.check_returncode()
    else:
        enc = hw
    encode = (CLOCK() - t) * 1e3
    t = CLOCK()
    decode = ff("-f", "h264", "-i", "-", "-f", "null", "-", data=enc.stdout)
    decode.check_returncode()
    full = (CLOCK() - t) * 1e3
    import re

    starts = [m.start() for m in re.finditer(b"\x00\x00\x00\x01\x67", enc.stdout)]
    if len(starts) != 4:
        starts = [0]

    def retrieve(idx):
        g = idx // 15 if len(starts) == 4 else 0
        data = memoryview(enc.stdout)[starts[g] : starts[g + 1] if g + 1 < len(starts) else None]
        image = ff(
            "-f",
            "h264",
            "-i",
            "-",
            "-vf",
            f"select=eq(n\\,{idx - g * 15})",
            "-frames:v",
            "1",
            "-pix_fmt",
            "bgr24",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-",
            data=data,
        )
        image.check_returncode()
        return np.frombuffer(image.stdout, np.uint8).reshape(1152, 2048, 3)

    return (
        {
            "encoder": "libx264" if hw.returncode else "videotoolbox",
            "decoder": "ffmpeg CPU",
            "hw_error": hw.stderr.decode(errors="replace").splitlines()[:2],
            "input_plus_encode_ms": encode,
            "decode_all_ms": full,
            "sps": len(starts),
        },
        len(enc.stdout),
        retrieve,
    )


def measure(video, kind):
    """Fresh process per scheme. Account for actual retained arrays, reader and high water."""
    cv2.setNumThreads(2)
    light = kind.startswith("light")
    capacity = 15 if kind.endswith("_15") else 60
    held = deque(maxlen=capacity)
    ranks = deque(maxlen=capacity)
    runtime = {"prepare": [], "store": [], "select": [], "retrieve": [], "reader": [], "snapshot": []}
    details = {}
    payload = 0
    if kind == "h264":
        details, payload, retrieve = h264(video)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    prev = None
    sampler = AdaptiveSampler()
    for i in range(60):
        ok, image = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - ms(i)) > 0.1:
            raise ValueError("missing input frame")
        t = CLOCK()
        small = cv2.resize(image, GLOBAL, interpolation=cv2.INTER_AREA)
        sampler.step(ms(i), small)
        prev, motion, sharp = features(small, prev)
        ranks.append((i, motion, sharp))
        runtime["prepare"].append((CLOCK() - t) * 1e3)
        t = CLOCK()
        if kind.startswith("roi") or light:
            patches = tuple(
                cv2.cvtColor(image[y : y + 256, x : x + 512], cv2.COLOR_BGR2YUV_I420) for x, y in ROI
            )
            if light:
                ok, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise ValueError("preview encode failed")
                patches = (jpeg, *patches)
            held.append(patches)
        elif kind == "global":
            held.append((cv2.cvtColor(small, cv2.COLOR_BGR2YUV_I420),))
        elif kind == "jpeg":
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError("JPEG encoding failed")
            held.append((data,))
        elif kind != "h264":
            raise ValueError(kind)
        runtime["store"].append((CLOCK() - t) * 1e3)
    cap.release()
    if held:
        payload = sum(buf.nbytes for row in held for buf in row)

        def retrieve(idx):
            row = held[idx - (60 - capacity)]
            if kind == "jpeg":
                return cv2.imdecode(row[0], cv2.IMREAD_COLOR)
            if light:
                return (
                    cv2.imdecode(row[0], cv2.IMREAD_COLOR),
                    [cv2.cvtColor(a, cv2.COLOR_YUV2BGR_I420) for a in row[1:]],
                )
            return [cv2.cvtColor(a, cv2.COLOR_YUV2BGR_I420) for a in row]

    for _ in range(5):
        t = CLOCK()
        chosen = best([r for r in ranks if r[0] < 59 and not fixed(r[0])], "both")[0]
        runtime["select"].append((CLOCK() - t) * 1e3)
        t = CLOCK()
        result = retrieve(chosen)
        if result is None:
            raise ValueError("cache miss")
        runtime["retrieve"].append((CLOCK() - t) * 1e3)
        del result
    # Retain the real cache while measuring first the pixel reader and then the
    # additional motion/observer networks. Distinct 5 Hz samples in each benchmark.
    base = peak()
    model = Pipeline()
    if light:
        model.grip = None
        details["roi_bytes"] = sum(buf.nbytes for row in held for buf in row[1:])
        details["global_jpeg_bytes"] = payload - details["roi_bytes"]
    model.reset()
    try:
        for lane in ("snapshot", "reader"):
            cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            for i in range(60):
                if not cap.grab():
                    raise ValueError("missing benchmark frame")
                if fixed(i):
                    ok, image = cap.retrieve()
                    if not ok:
                        raise ValueError("missing thumbnail")
                    small = cv2.resize(image, GLOBAL, interpolation=cv2.INTER_AREA)
                    t = CLOCK()
                    model.read(i, small, lane == "snapshot")
                    runtime[lane].append((CLOCK() - t) * 1e3)
            if lane == "snapshot":
                snapshot = peak()
            cap.release()
        if light:
            t = CLOCK()
            chosen = best([r for r in ranks if r[0] < 59 and not fixed(r[0])], "both")[0]
            thumb, patches = retrieve(chosen)
            record = model.read(chosen, thumb, True)
            _, _, count = hd_patches(model, record["raw"], patches)
            details.update(review_ms=(CLOCK() - t) * 1e3, review_patches=count)
    finally:
        model.close()
        cap.release()
    resident = peak()
    child = peak(True)
    # Separate ffmpeg peak is an upper bound if deployed concurrently.
    times = {key: stats(vals) for key, vals in runtime.items()}
    encode = details.get("input_plus_encode_ms", 0) / 60
    demand = (
        30 * (times["prepare"]["mean"] + times["store"]["mean"] + encode) + 5 * times["reader"]["mean"]
    )
    return {
        "kind": kind,
        "frames": capacity,
        "cache": budget(payload),
        "before_reader": budget(base),
        "reader_only": budget(snapshot + child),
        "desktop_peak": budget(resident),
        "ffmpeg_peak_bytes": child,
        "conservative": budget(resident + child),
        "times_ms": times,
        "codec": details,
        "selected": chosen,
        "serial_ms_per_second": round(demand, 3),
    }


def resources(out):
    video = clip_dir(out, next(cases()), False) / "video.mp4"
    arms = {}
    for kind in ("global", "jpeg", "h264", "roi_60", "roi_15", "light_60", "light_15"):
        proc = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--measure", kind, "--out", str(out)],
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        )
        arms[kind] = json.loads(proc.stdout)
        print("memory", kind, arms[kind]["conservative"], flush=True)
    return {
        "source": video.parent.name,
        "source_sha256": sha(video),
        "native": NATIVE,
        "limit_bytes": LIMIT,
        "v19_codec_control": codec_control(),
        "uncompressed_4k": budget(yuv420(3840, 2160, 60)),
        "arms": arms,
        "android": None,
        "thermal": None,
        "power": None,
    }


def codec_control():
    """A textured V19 scene as sensitivity check for codec costs on the flat proxy."""
    video = next(
        p
        for p in sorted((BUILD / "v19/mid").glob("*/video.mp4"))
        if "v19_profile" not in load(p.parent / "events.json")["config"]
    )
    cap = cv2.VideoCapture(str(video))
    sizes, encode, decode = [], [], []
    try:
        for i in range(60):
            ok, im = cap.read()
            if (
                not ok
                or im.shape[:2] != GLOBAL[::-1]
                or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - ms(i)) > 0.1
            ):
                raise ValueError("control frame")
            tic = CLOCK()
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            encode.append((CLOCK() - tic) * 1000)
            tic = CLOCK()
            if not ok or cv2.imdecode(buf, cv2.IMREAD_COLOR) is None:
                raise ValueError("JPEG control")
            decode.append((CLOCK() - tic) * 1000)
            sizes.append(buf.nbytes)
    finally:
        cap.release()
    info, nbytes, _ = h264(video)
    return {
        "clip": video.parent.name,
        "size": GLOBAL,
        "frames": 60,
        "jpeg_bytes": sum(sizes),
        "jpeg_encode_ms": stats(encode),
        "jpeg_decode_ms": stats(decode),
        "h264_bytes": nbytes,
        "h264": info,
    }


def alignment(c, folder):
    """Check decoded anchor pixels separately from the camera/pose agreement."""
    cap = cv2.VideoCapture(str(c["job"] / "video.mp4"))
    trial = cv2.VideoCapture(str(folder / "video.mp4"))
    mae = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, c["first"] - 8)
        while cap.grab() and cap.get(cv2.CAP_PROP_POS_MSEC) < (c["first"] - 1) * 200 - 0.1:
            pass
        for i in range(FRAMES):
            if not trial.grab():
                raise ValueError("missing anchor")
            if fixed(i):
                ok, im = cap.read()
                got, high = trial.retrieve()
                if (
                    not ok
                    or not got
                    or abs(cap.get(cv2.CAP_PROP_POS_MSEC) - (c["first"] + i // 6) * 200) > 0.1
                    or abs(trial.get(cv2.CAP_PROP_POS_MSEC) - ms(i)) > 0.1
                ):
                    raise ValueError("anchor PTS")
                small = cv2.resize(high, GLOBAL, interpolation=cv2.INTER_AREA)
                mae.append(float(cv2.absdiff(im, small).mean()))
    finally:
        cap.release()
        trial.release()
    return {"exact": sum(x == 0 for x in mae), "n": len(mae), "mae_8bit": stats(mae)}


def angle_probe(c):
    """Geometry only. Never pass this pose or entity information to inference."""
    perf = Performance(c["plan"])
    result = {}
    for lead in (100, 200):
        t = c["play"]["time"] - lead / 1000
        eye, axes, _, _, sides, center, basis, *_ = geometry(perf, t, [c["event"]["tiles"][0]])
        xyz = center[0] + CORNERS @ basis[0]
        for step in range(161):
            angle = step * 0.25
            q = project(xyz, eye, axes @ rx(-math.radians(angle)))
            if sides[0] == "face" and (q >= 0).all() and (q < GLOBAL).all():
                result[str(lead)] = angle
                break
    return result


def enrich(out, windows):
    for c, w in zip(cases(), windows, strict=True):
        if w["key"] != c["key"] or w["verification"] != verify(c):
            raise ValueError("case changed")
        for delay in (False, True):
            folder = clip_dir(out, c, delay)
            check_clip(folder, c)
            part = w["hold" if delay else "base"]
            rec = load(folder / "receipt.json")
            if (
                part["receipt"] != rec
                or rec["video"] != sha(folder / "video.mp4")
                or rec["labels"] != sha(folder / "frames.jsonl")
                or rec["plan"] != c["ref"]["plan"]
            ):
                raise ValueError("clip receipt mismatch")
        pixels = alignment(c, clip_dir(out, c, False))
        w["verification"]["decoded_anchors"] = pixels
        w["condition"] = "same" if pixels["exact"] == pixels["n"] else "new_simulation"
        if w["action"] == "DRAW":
            w["downward_angle_degrees"] = angle_probe(c)
    return windows


def validate_native(data):
    jobs = [
        p for g in ("shots", "controls", "mid") for p in sorted((BUILD / "v19" / g).glob("*/video.mp4"))
    ]
    if len(jobs) != 15 or len(data["clips"]) != 15:
        raise ValueError("incomplete native replay")
    for clip, path in zip(data["clips"], jobs, strict=True):
        n = load(path.parent / "settings.json")["frames"]
        if (
            clip["sha256"] != sha(path)
            or clip["clip"] != str(path.parent.relative_to(BUILD / "v19"))
            or wall_id(load(path.parent / "record.json")["wall"]) != clip["wall"]
        ):
            raise ValueError("input changed")
        modes = clip["modes"]
        if sorted(j for i in range(6) for j in modes[f"5p{i}"]["sampled"]) != list(range(n)):
            raise ValueError("5 Hz phases are not a partition")
        if (
            not set(modes["5p0"]["sampled"])
            <= set(modes["dynamic"]["sampled"])
            <= set(modes["15"]["sampled"])
        ):
            raise ValueError("off-grid adaptive sampling")
        for key in MODES:
            run = modes[key]
            ids = run["sampled"]
            if len(set(ids)) != run["frames"] or not set(ids) <= set(range(n)):
                raise ValueError("duplicated/fictional observations")
            if key in RINGS:
                if sorted(ids) != sorted(modes["5p0"]["sampled"] + [r["frame"] for r in run["reviews"]]):
                    raise ValueError("lost baseline")
                for r in run["reviews"]:
                    if not 0 < r["trigger"] - r["frame"] < RINGS[key][0]:
                        raise ValueError("expired or future")
            for r in [*run["reviews"], *run["hit"].values()]:
                lower = (
                    r["trigger_ms"] + r["decode_ms"] + r["select_fetch_ms"] + r["inference_confirm_ms"]
                )
                if r["done_ms"] + 0.003 < lower or r["pts_ms"] > r["trigger_ms"]:
                    raise ValueError("backdated confirmation")
    for key in MODES:
        if summarize(data["clips"], key) != data["summary"][key]:
            raise ValueError("summary mismatch")


def crosscheck(native):
    # Historical counts are read after inference, solely to detect evaluation drift.
    fields = {
        "draw_hit": "draw_correct",
        "clear": "draw_clear",
        "public_wrong": "public_wrong",
        "public_clear": "public_clear",
        "public_right": "public_correct",
    }
    errors = []
    for c in native["clips"]:
        group = c["clip"].split("/")[0]
        ref = load(ROOT / "brain/evidence/vision-joint" / f"v19-{group}.json")["v19"][c["profile"]][
            "rates"
        ]
        for rate in ("5", "15", "30"):
            actual = c["modes"]["5p0" if rate == "5" else rate]
            for field, historical in fields.items():
                expected = ref[rate]["counts"].get(historical, 0)
                measured = actual["counts"].get(field, 0)
                if field == "draw_hit":
                    expected = expected > 0
                    measured = "draw" in actual["hit"]
                if measured != expected:
                    errors.append([group, c["profile"], rate, field, expected, measured])
    return {"clip_rates": 45, "counts_checked": 45 * len(fields), "fields": fields, "differences": errors}


def timing_limits(native):
    # A bound on mean uniform reader service, assuming free decode, triggers and I/O.
    ceilings = {}
    for key in native["summary"]:
        limits = []
        for c in native["clips"]:
            run = c["modes"][key]
            review = {r["frame"]: r["trigger"] for r in run["reviews"]}
            if "draw" not in run["hit"]:
                continue
            hit = run["hit"]["draw"]
            ids = run["sampled"][: run["sampled"].index(hit["frame"]) + 1]
            limits.append(
                min(
                    (1000 * c["play_s"] - ms(review.get(i, i))) / (len(ids) - pos)
                    for pos, i in enumerate(ids)
                )
            )
        ceilings[key] = stats(limits)
    return ceilings


def breakdown(windows):
    by_wall = {}
    for w in windows:
        if w["action"] != "DRAW":
            continue
        group = by_wall.setdefault(w["verification"]["wall"], {"keys": [], "arms": {}})
        group["keys"].append(w["key"])
        for arm in ("base", "hold"):
            for mode, run in w[arm]["modes"].items():
                key = arm + "_" + mode
                row = group["arms"].setdefault(
                    key,
                    {
                        "visible": 0,
                        "read": 0,
                        "timely": 0,
                        "hand": 0,
                        "hand_timely": 0,
                        "qualified": None,
                        "public_wrong": 0,
                        "public_lost": 0,
                        "frames": 0,
                    },
                )
                row["visible"] += int(bool(run["counts"].get("seen")))
                row["read"] += int("draw" in run["hit"])
                row["timely"] += int(run["hit"].get("draw", {}).get("margin_ms", 0) > 0)
                row["hand"] += int("direct" in run["hit"])
                row["hand_timely"] += int(run["hit"].get("direct", {}).get("margin_ms", 0) > 0)
                row["public_wrong"] += run["counts"].get("public_wrong", 0)
                row["public_lost"] += len(run["lost_vs_30"])
                row["frames"] += run["frames"]
    return by_wall


def summary_table(result):
    text = [
        "|策略|推理帧（补读）|摸牌读对 / 及时|整手 ready 正确 / 及时|单帧整手|公开错 / 清晰张次|漏掉实体|端到端 s|摸牌完成余量中位 ms|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in result["summary"].items():
        counts = r["counts"]
        draw, ready = r["draw"], r["ready"]
        text.append(
            f"|{key}|{r['frames']}（{r['reviews']}）|{draw['clips']} / {draw['timely']}"
            f"|{ready['clips']} / {ready['timely']}|{r['direct']['clips']}"
            f"|{counts.get('public_wrong', 0)} / {counts.get('public_clear', 0)}|{r['lost_public']}"
            f"|{r['timing_ms']['wall'] / 1000:.2f}|{draw['margin_ms'].get('p50', '—')}|"
        )
    return text


def resource_table(resources):
    lines = [
        "|方案|净缓存 MB|选帧 P50 ms|写入均值 ms/帧|取回 P50 / P95 ms|单帧读牌峰值 MB¹|含跟踪峰值上界 MB¹|串行 ms/s|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in resources["arms"].items():
        t = r["times_ms"]
        write = t["store"]["mean"] + r["codec"].get("input_plus_encode_ms", 0) / 60

        def flag(q):
            return str(q["MB"]) if q["accept"] else f"🔴 {q['MB']} 拒绝"

        lines.append(
            f"|{name}|{r['cache']['MB']}|{t['select']['p50']}|{write:.3f}"
            f"|{t['retrieve']['p50']} / {t['retrieve']['p95']}"
            f"|{flag(r['reader_only'])}|{flag(r['conservative'])}|{r['serial_ms_per_second']}|"
        )
    return lines


def report(data):
    native = data["v19"]
    summary = native["summary"]
    windows = data["windows"]
    draws = [x for x in windows if x["action"] == "DRAW"]
    chi = next(x for x in windows if x["action"] == "CHI")
    arms = data["resources"]["arms"]
    limits = [summary[f"5p{i}"]["draw"]["clips"] for i in range(6)]
    rank = min(
        RINGS,
        key=lambda m: (
            -summary[m]["draw"]["clips"],
            -summary[m]["ready"]["clips"],
            summary[m]["frames"],
            summary[m]["counts"].get("public_wrong", 0),
        ),
    )
    result = summary[rank]
    rate = result["frames"] / summary["30"]["frames"]
    newly_read = [
        f"{c['clip'].split('/')[0]}/{c['profile']}"
        for c in native["clips"]
        if "draw" in c["modes"][rank]["hit"] and "draw" not in c["modes"]["5p0"]["hit"]
    ]
    rescue_rows = []
    for c in native["clips"]:
        run = c["modes"][rank]
        if "draw" not in run["hit"] or "draw" in c["modes"]["5p0"]["hit"]:
            continue
        hit = run["hit"]["draw"]
        rescue_rows.append(
            f"- {c['clip'].split('/')[0]}/{c['profile']} 在第 {hit['trigger']} 帧触发，补读第 {hit['frame']} 帧。"
            f"自片头 {hit['done_ms']:.1f} ms 处理完成，余量 {hit['margin_ms']:.1f} ms。"
        )
    ceiling = data["ideal_uniform_service_ceiling_ms"][rank]["min"]
    hold = [w["hold"]["modes"]["30"] for w in draws]
    n = sum("draw" in r["hit"] for r in hold)
    timely = sum(r["hit"].get("draw", {}).get("margin_ms", 0) > 0 for r in hold)
    exact = sum("direct" in r["hit"] for r in hold)
    aligned = sum(w["verification"]["decoded_anchors"]["exact"] for w in windows)
    engine = windows[0]["base"]["receipt"]["engine"]
    secs = sum(w[a]["receipt"]["seconds"] for w in windows for a in ("base", "hold"))
    cpu = engine == "cpu"
    scope = (
        "本机 Blender 5.2 在 Metal 初始化崩溃，沙箱外启动申请失败。短片由 CPU 透视栅格化产生，沿用 Performance 的三维轨迹和相机、原字模，以简化手部几何近似遮挡。未完成 Blender 原场景渲染。"
        if cpu
        else "本机 Blender Workbench 纹理预览与原 Cycles 光照不同。"
    )
    lines = [
        "# 明局 V22.8 采集研究",
        "",
        "**独立开发诊断，不计入 5 fps 自动合格率。** 仅用已开分合成素材。没有新盲测，没有发布决策。短窗缺少完整牌谱、前序公开状态和 B10，最终合格数未评估，JSON 保留 null。",
        "",
        "## 1　原生短片同片对照",
        "",
        (
            f"15 条短片只有一副墙、两次摸牌。固定 5 fps 从不同相位出发，读对 {min(limits)}–{max(limits)} 条，六相位总体标准差 {native['phase_sd']['draw']:.2f} 条，方差 {native['phase_sd']['draw'] ** 2:.2f} 条²。"
            f"按读对条数、ready 正确条数、帧数、公开误读依次排序，环形方案中 {rank} 读对 {result['draw']['clips']} 条，处理量为全读的 {rate:.1%}。此排序只衡量覆盖与成本，不代表实时通过。"
        ),
        "",
        *summary_table(native),
        "",
        f"相对 5p0，{rank} 新增 {result['frames'] - summary['5p0']['frames']} 帧，新增读对 {len(newly_read)} 条（{'、'.join(newly_read) or '无'}）。按相同调度顺序，即便解码和触发耗时均为零，若要让该方案所有已读对画面都及时，等时串行处理每帧须低于 {ceiling:.1f} ms。这里取每条首个命中以前各段排队可用时长除以待处理帧数的最小值。",
        "",
        *rescue_rows,
        "",
        "三个组合窗口的读对数相同，均没有超过六个固定相位中表现最好的相位。延长缓存没有额外找回摸牌。逐臂串行测试时负载有变化，不能把完成时点的差异单独归因于窗口大小。",
        "",
        f"事后对照历史 V19 报告，45 个短片与固定帧率组合共核对 225 项（摸牌是否读对过、摸牌清晰帧数、公开清晰/正确/错认张次），差异 {len(data['crosscheck']['differences'])} 项。逐片、逐臂时间戳和相对 30 fps 丢失的公开实体 ID 均保留在 capture_report.json。",
        "",
        "5p0–5p5 是原始 30 Hz 时间轴上每六帧取一帧的六个余数，dynamic 沿用 AdaptiveSampler。环形方案保留 5p0 全部帧。15、30、60 表示缓存帧数，对应 0.5、1、2 秒。motion 取下半幅缩略灰度前后帧平均绝对差最小，sharp 取拉普拉斯方差最大，both 等权相加两个名次，同分优先近帧。视觉突发开始含当帧累计六帧触发一次，此后每六帧及退出时各选一帧。只选缓存内早于触发、未读、非基线的帧。静音且无视觉触发时不补读。未用麦克风、IMU 或提示。",
        "",
        "每臂独立解码和推理。V19 VisionReader 加 V18.2 Observer，模型只见画面和本地时间。补读只提供单帧读数，禁止倒序改写 Observer。整手正确要求动作结束后至少一次 ready 且手牌多重集完全一致，计首次满足时间，另列按单帧分区完整读对的条数。整手统计不充当全局放行。公开错认指摸入至出牌前配对清晰正面报错牌名，分母含拒读。“漏掉实体”是相对同片 30 fps 至少读对过一次的公开实体丢失数，分片去重后求和。实体编号和错误 ready 次数见 JSON。",
        "",
        "摸牌读对按实际出牌开始前的源画面，实体四边形 IoU≥0.5、正面可见≥64/80、面积≥320 px² 且牌名一致。及时另要求处理完成早于 PLAY。端到端为整批实际解码、选帧、读取和跟踪耗时总和，不含模型加载、事后匹配。完成时刻按单队列、无丢帧、逐帧服务计时，从片头开始累积。每次取 max(前项完成, 到达时间) 再加实测解码、触发选帧及取回、排队在先的实时读牌、重读与确认。余量为出牌时刻减完成时刻，负数表示逾期。准确度只按图像取证，绝不将源时刻当作确认时刻。桌面有并行负载，延迟含竞争，不能推算手机性能。",
        "",
        "## 2　旧墙六个窗口",
        "",
        f"{scope} 12 段均为 3 秒 × 30 fps，逐时刻独立求姿态，渲染及编码累计 {secs:.1f} 秒。原计划、设置、牌墙校验通过，90 个原始 PTS 和 9,720 个姿态投影的最大偏差 {max(w['verification']['max_error_px'] for w in windows):.6f} px。解码锚点完全相同 {aligned}/90，短片按新模拟条件列示。每个窗口自最后 5 Hz 截止帧前 2.4 秒开始，吃牌窗口覆盖吃的后段至出牌。",
        "",
        "|窗口|归因|30 Hz 最小出画距离 px|原时序 30 / 环形 / HD 读对|停顿后可见 / 清晰帧|停顿 30 读对 / 整手|停顿读对余量 ms|",
        "|---|---|---:|---|---|---|---:|",
    ]
    for w in draws:
        h = w["hold"]["modes"]["30"]
        m = w["base"]["modes"]
        reads = " / ".join(str(int("draw" in m[k]["hit"])) for k in ("30", "ring_15_both", "roi"))
        lines.append(
            f"|{w['key']}|{w['class']}|{w['projection']['30']['nearest_edge_px']}"
            f"|{reads}|{len(w['hold']['visible'])} / {h['counts'].get('clear', 0)}"
            f"|{int('draw' in h['hit'])} / {int('direct' in h['hit'])}"
            f"|{h['hit'].get('draw', {}).get('margin_ms', '—')}|"
        )
    lines += [
        "",
        "C 表示 30 Hz 前端没有可供辨认的正面。五手主因为转向正面后落在画面下方，不能称为手掌全程遮挡。对原计划按 1 ms 步长做投影检查，仅 3570908/628 在出牌前最后约 3 ms 出现不足 3 px 的边缘。这项几何检查不构造新图像。仅改变镜头向下角度做几何估算，出牌前 100 ms 要让四角都入画需再向下 10.25°–11.75°，前 200 ms 需 15.75°–17.5°。尚未扣除手挡，也没有证明调整后能保住公开牌。",
        "",
        f"停顿仅把下一次伸手、出牌和后续牌体动作推后 0.3 秒，持牌在手牌区静置，头部继续原轨迹。没有冻结或重复图像，截止也后移 0.3 秒。停顿后 30 fps 读对 {n}/5，单帧完整手牌 {exact}/5，按时完成摸牌读数 {timely}/5。仅延缓松指而不推迟出牌不会改变上述画外投影。未测真人提示、响应和干扰。",
        "",
        "原时序以 2048×1152 原生流缩至 1024×576。高清臂仅替换两个固定底角 512×256 区域内完整预测框的分类像素，不移动相机或使用真值找框。环形用 0.5 秒 both。各臂共享同一时点的无状态读数，以各自触发顺序逐次计入完整服务成本。此处整手只检查单帧，不与第一节 ready 相加。分墙的公开误读、漏读和帧数见 JSON 的 by_wall。",
        "",
        f"**吃后迟到 {chi['key']}** 属于时序问题，排除在摸牌 A/B/C 分母之外。原 5 fps 在 "
        + "、".join(
            f"第 {r['frame']} 帧读对 {r['matched_correct']}/{r['count']}" for r in chi["original_chi"]
        )
        + f"。原候选第 {chi['source_5fps']} 帧才出现，比截止第 316 帧迟 1.2 秒。新模拟吃后余牌全部清晰的画面由 {len(chi['base']['all_clear'])} 帧增至 {len(chi['hold']['all_clear'])} 帧，未验证能提前放行。",
        "",
        "### 已用墙的 SHA-256",
        "",
        *[f"- {c} · `{d}`" for c, d in data["walls"].items()],
        "",
        "## 3　双流与应用预算",
        "",
        "十进制 MB。3840×2160×1.5×60 = 746,496,000 B，仅未压缩 4K YUV420 就超 500 MB，拒绝。实测输入为首个新模拟窗口前 60 个不同原生帧，2048×1152，不外推 4K 压缩率。全部方案有 1024×576 全局流和 30 Hz 触发分析。",
        "",
        *resource_table(data["resources"]),
        "",
        "¹ 独立进程 ru_maxrss，缓存含实际编码字节或 YUV 数组，不含容器开销，容器等已反映在进程峰值中。先保留缓存实测 10 张全局图的 V19 读牌，再加 10 张带跟踪读牌。FFmpeg 单列子进程，峰值求和给保守上界。超限标红拒绝。串行开销为每秒 30 次缩略分析与写入、5 次带跟踪读牌的毫秒数，未含偶发补读。超过 1000 即无法按单队列持续处理。每种缓存选同一历史画面做 5 次独立访问计时，不向模型重复喂入观测。",
        "",
        "global 为 60 张 1024×576 YUV420，jpeg 为整幅 Q90。roi 只留两块高清 YUV420，不支持完整旧画面重读。light 另留 Q90 全局缩略 JPEG，可回看全图，保留 Observer，省去辅助 Moving 检测，仅做资源试验，识别精度没有迁移验证。15/60 为保留的原生帧数。",
        "",
    ]
    codec = arms["h264"]["codec"]
    lines.append(
        f"H.264 实际编码器 {codec['encoder']}，GOP 15，无 B 帧。输入解码加编码 {codec['input_plus_encode_ms']:.1f} ms，整段软件解码 {codec['decode_all_ms']:.1f} ms。随机取回含启动 FFmpeg 以及从关键帧向前解码到目标帧。"
        + ("硬件会话未建立，错误见 JSON，不计为硬编实测。" if codec["hw_error"] else "")
    )
    for key in ("light_15", "light_60"):
        arm = arms[key]
        codec = arm["codec"]
        lines.append(
            f"\n{key} 全图 JPEG {codec['global_jpeg_bytes'] / 1e6:.3f} MB，两个 ROI {codec['roi_bytes'] / 1e6:.3f} MB。一次选帧到读牌完成 {codec['review_ms']:.1f} ms，框内高清复读 {codec['review_patches']} 张。"
        )
    ref = data["resources"]["v19_codec_control"]
    lines.append(
        f"\n压缩率受画面内容影响。另测原生 V19 中盘 1024×576 前 60 帧，JPEG Q90 共 {ref['jpeg_bytes'] / 1e6:.3f} MB，H.264 共 {ref['h264_bytes'] / 1e6:.3f} MB。两者与上表输入分辨率和画面细节不同。"
    )
    lines += [
        "",
        "**建议** 优先解决取景和吃后状态更新。缓存优先验证 0.5 秒小窗，只有需要完整回看才加全局压缩副本。此处仅给出 Mac 进程预算筛查，6 GB 安卓整应用、硬件双流接口、持续温升、耗电和镜片显示时延均待真机验证。",
        "",
        "## 复算",
        "",
        "运行 `.venv/bin/python -B brain/vision/tiles/capture_probe.py --out build/v22/08-capture`。已匹配的实验记录复用，资源重新实测。追加 `--fresh` 重做视觉推理。可用 Metal 时追加 `--renderer blender` 强制使用 Blender 新渲染。",
    ]
    return "\n".join(lines) + "\n"


def fingerprint():
    files = [
        Path(__file__).resolve(),
        BUILD / "v22/04-hand/ablation.json",
        BUILD / "v22/04-hand/draw_audit.json",
        BUILD / "v21/new/selection.json",
        ROOT / "brain/virtual/trajectory.py",
        ROOT / "brain/virtual/motion.py",
    ]
    files.extend(
        HERE / (name + ".py")
        for name in (
            "v19",
            "v182",
            "v18",
            "adaptive_sample",
            "features",
            "predict",
            "regions",
            "moving",
            "observe",
            "dual_reader",
            "evaluate",
        )
    )
    files.extend(
        (HERE / "weights" / filename)
        for filename in (
            "finder.onnx",
            "faces.onnx",
            "v19/faces.onnx",
            "v07/finder.onnx",
            "motion.onnx",
            "v07/regions.npz",
        )
    )
    for group in ("shots", "controls", "mid"):
        for path in sorted((BUILD / "v19" / group).glob("*/video.mp4")):
            files.extend(
                path.parent / name
                for name in ("video.mp4", "events.json", "record.json", "frames.jsonl", "settings.json")
            )
    for job in sorted({c["job"] for c in cases()}):
        files.extend(job / f for f in ("plan.json", "settings.json", "video.mp4", "frames.jsonl"))
    return hashlib.sha256("".join(sha(f) for f in files).encode()).hexdigest()


def run(args):
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if args.measure:
        print(json.dumps(measure(clip_dir(out, next(cases()), False) / "video.mp4", args.measure)))
        return
    cv2.setNumThreads(2)
    dest = out / "capture_report.json"
    inputs = fingerprint()
    cache = load(dest) if dest.exists() and not args.fresh else {}
    if cache.get("fingerprint") != inputs:
        cache = {}
    jobs = list(cases())
    for c in jobs:
        verify(c)
    cached = all((clip_dir(out, c, d) / "receipt.json").is_file() for c in jobs for d in (False, True))
    if not cached or args.renderer != "auto":
        engine = args.renderer
        if engine == "auto":
            engine = "blender" if Path(BLENDER).is_file() and blender_ready() else "cpu"
        render_set(out, engine)
        cache.pop("windows", None)
    model = Pipeline()
    try:
        native = cache.get("v19") or v19(model)
        validate_native(native)
        windows = cache.get("windows") or experiment_two(out, model)
        for w in windows:
            w["verification"].pop("decoded_anchors", None)
        enrich(out, windows)
    finally:
        model.close()
    walls = {"V19": native["clips"][0]["wall"]}
    walls.update({w["key"].split("/")[0]: w["verification"]["wall"] for w in windows})
    benchmark = resources(out)
    data = {
        "fingerprint": inputs,
        "scope": "development only; no ledger changes or eligibility claims",
        "opencv": cv2.__version__,
        "v19": native,
        "windows": windows,
        "walls": walls,
        "crosscheck": crosscheck(native),
        "ideal_uniform_service_ceiling_ms": timing_limits(native),
        "by_wall": breakdown(windows),
        "resources": benchmark,
        "notes": {
            "angles": "geometric only, no occlusion, keys are lead ms",
            "ring": "baseline 5p0 plus past-only diagnostic reads; no observer rewind",
            "time": "single FIFO by completion; negative margins are late",
            "final_eligible": "not evaluated",
            "mobile": "not measured",
        },
    }
    doc = report(data)
    save(dest, data)
    (out / "report.md").write_text(doc)
    print("\n".join(summary_table(native)))
    print(out / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--renderer", choices=("auto", "cpu", "blender"), default="auto")
    parser.add_argument("--measure", help=argparse.SUPPRESS)
    run(parser.parse_args())

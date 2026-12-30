"""V23.2 causal meld strips and common offline training utilities.

Run with python -m brain.vision.tiles.train_v23_strip [--build-data | --smoke].
Cache unaugmented uint8 crops per wall. Only the training iterator oversamples
and perturbs them. Validation measures reading given a proposal, not detection.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from brain.virtual import action_labels as labels
from brain.vision.tiles import action_spotter
from brain.vision.tiles import table_witness as table
from brain.vision.tiles.features import CODES

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = nn = None

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "brain/evidence/vision-public"
V07 = ROOT / "build/v07/main"
SPLIT = ROOT / "build/v22/07-perception/trained_walls.json"
PARTS = ("train_walls", "calibration", "validation")
LAYOUTS = ("empty_or_invalid", "partial_1_2", "triple_3", "quad_4", "split_two_groups")
EMPTY, PARTIAL, TRIPLE, QUAD, SPLIT_ROW = range(5)
REJECT = len(CODES)
HEIGHT, WIDTH = 48, 144
SHAPE = (6, HEIGHT, WIDTH)
HEADS = ("layout_logits", "slot_logits")


def protected(path):
    with gzip.open(path) as stream:
        return [g["wall"] for g in json.load(stream)]


def unique_walls(keys, count, name):
    if (
        len(keys) != count
        or len(set(keys)) != count
        or any(
            len(k) != 64 or any(c not in "0123456789abcdef" for c in k) for k in keys
        )
    ):
        raise ValueError(f"{name}: expected {count} unique SHA256 walls")
    return set(keys)


def check_split(split, a, b, extra=()):
    a, b = unique_walls(a, 20, "A"), unique_walls(b, 20, "B")
    train, cal, val = [
        unique_walls(split[p], n, p) for p, n in zip(PARTS, (92, 14, 24))
    ]
    extra = unique_walls(extra, len(extra), "v07")
    train_cal = train | cal | extra
    overlap = train_cal & (a | b)
    if overlap:
        raise ValueError(f"training/calibration overlaps A/B: {sorted(overlap)}")
    if a & b or val & (a | b | train_cal) or train & cal or extra & (train | cal):
        raise ValueError("wall overlap between cohorts")
    if (
        set(split["training_and_calibration"]) != train | cal
        or set(split["group_a_walls"]) != a
    ):
        raise ValueError("inconsistent frozen wall manifest")


def verified_jobs(include_v07=False):
    """Run even on a warm cache and with python -O. Never infer B from A."""
    split = labels.read(SPLIT)
    a = protected(ARCHIVE / "holdout/games.json.gz")
    b = protected(ARCHIVE / "recent.json.gz")
    check_split(split, a, b)
    try:
        frozen, pool = action_spotter.split_jobs()
    except AssertionError as exc:
        raise ValueError("C plan wall or frozen split mismatch") from exc
    if frozen != split or set(pool) != set(split["clips"]):
        raise ValueError("V22 manifest differs from the recovered C jobs")
    for key, (job, _) in pool.items():
        if labels.wall(job) != key or job.name != split["clips"][key]:
            raise ValueError(f"{job}: SHA256(bytes(plan.record.wall)) mismatch")

    extra = []
    if include_v07:
        from brain.virtual.plan import build_legacy
        from brain.vision.tiles.dataset import wall_id

        for item in labels.read(V07 / "manifest.json")["walls"]:
            if item["split"] == "train":
                actual = wall_id(build_legacy(item["config"])["record"]["wall"])
                if actual != item["wall"]:
                    raise ValueError("v07 plan wall mismatch")
                extra.append(actual)
        check_split(split, a, b, extra)
    print(
        f"Verified C 92/14/24, v07 train {len(extra)}, A/B 20/20, overlap 0", flush=True
    )
    return split, pool, extra


def video_rows(job, tracks):
    """Lockstep decoding. No future observations, no seeking across a reset."""
    meta = labels.read(job / "events.json")
    if meta["video"]["format"] != [1024, 576, 5] or meta["source_start"] != 0:
        raise ValueError(f"{job}: unexpected C video format")
    cap = cv2.VideoCapture(str(job / "video.mp4"))
    try:
        with gzip.open(tracks) as src:
            for f, (line, truth) in enumerate(
                zip(src, labels.frames(job), strict=True)
            ):
                row = json.loads(line)
                ok, image = cap.read()
                if not ok or f != truth["frame"] or row["frame"] != f:
                    raise ValueError(f"{job}: frame mismatch at {f}")
                yield f, image, row, truth["tiles"]
        if f + 1 != meta["video"]["frames"] or cap.grab():
            raise ValueError(f"{job}: video length mismatch")
    finally:
        cap.release()


def anchors(row):
    """Static detector centres only, never recognised codes or studio positions."""
    return {
        t["id"]: np.float32(t["quad"]).mean(0)
        for t in row["tiles"]
        if t.get("zone") in ("wall", "river", "meld")
        and t.get("state") != "moving"
        and t.get("score", 0) >= 0.55
        and t.get("status") not in ("predicted", "lost", "deleted", "missing")
        and not t.get("border")
        and t.get("id") is not None
    }


def register(old, now):
    ids = sorted(old.keys() & now.keys())
    return table.TablePlaneTracker().fit(
        [old[i] for i in ids], [now[i] for i in ids], 16
    )


def strip_quad(quads, shape):
    """Ordered upright face corners -> a single perspective crop, including gaps."""
    q = np.asarray(quads, np.float32)
    if q.ndim != 3 or q.shape[1:] != (4, 2) or len(q) not in (1, 2, 3, 4, 6, 7, 8):
        raise ValueError("invalid strip length or corners")
    if not np.isfinite(q).all() or (q < 0).any() or (q >= shape[1::-1]).any():
        raise ValueError("strip outside image")
    if any(not cv2.isContourConvex(t) or cv2.contourArea(t) < 30 for t in q):
        raise ValueError("degenerate face")
    outer = np.float32([q[0, 0], q[-1, 1], q[-1, 2], q[0, 3]])
    if not cv2.isContourConvex(outer) or cv2.contourArea(outer) < 30:
        raise ValueError("degenerate strip")
    # Reject turns onto the next ledge and incorrectly ordered candidates.
    target = np.float32([[0, 0], [len(q), 0], [len(q), 1], [0, 1]])
    h = cv2.getPerspectiveTransform(outer, target)
    xy = table.project(h, q.mean(1))
    if (
        not np.isfinite(xy).all()
        or np.max(
            abs(xy - np.column_stack((np.arange(len(q)) + 0.5, np.full(len(q), 0.5))))
        )
        > 0.32
    ):
        raise ValueError("non-contiguous slot geometry")
    return outer


def warp_strip(image, outer, count):
    w = min(count, 4) * (WIDTH // 4)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, HEIGHT - 1], [0, HEIGHT - 1]])
    h = cv2.getPerspectiveTransform(np.float32(outer), dst)
    return cv2.warpPerspective(image, h, (w, HEIGHT), borderMode=cv2.BORDER_REPLICATE)


def river_negative(image, quad):
    """Keep adjacent river tiles and felt in their original spatial arrangement."""
    q = strip_quad([quad], image.shape)
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    chart = cv2.getPerspectiveTransform(unit, q)
    around = np.float32([[-1.5, -0.1], [2.5, -0.1], [2.5, 1.1], [-1.5, 1.1]])
    outer = table.project(chart, around).astype(np.float32)
    crop = warp_strip(image, strip_quad([outer], image.shape), 4)
    return np.tile(crop.transpose(2, 0, 1), (2, 1, 1))


def strip_tensor(image, quads, registered=()):
    """CHW uint8 BGR plus sharp/median BGR, with at most two older frames."""
    outer = strip_quad(quads, image.shape)
    current = warp_strip(image, outer, len(quads))
    samples = [current]
    scale = math.sqrt(cv2.contourArea(outer) / len(quads))
    for previous, reg in registered:
        if len(samples) == 3:
            break
        if not reg.registration_valid:
            continue
        old = table.project(np.linalg.inv(reg.H), outer)
        if (
            (old < 0).any()
            or (old >= previous.shape[1::-1]).any()
            or not reg.local(old.mean(0), scale)
        ):
            continue
        patch = warp_strip(previous, old, len(quads))
        response = cv2.matchTemplate(patch, current[2:-2, 2:-2], cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(response)
        if score < 0.64:
            continue
        patch = cv2.warpAffine(
            patch,
            np.float32([[1, 0, 2 - x], [0, 1, 2 - y]]),
            current.shape[1::-1],
            borderMode=cv2.BORDER_REPLICATE,
        )
        # Never restore a missing face from an older frame.
        if all(
            part.mean() < 24
            for part in np.split(cv2.absdiff(patch, current), min(len(quads), 4), 1)
        ):
            samples.append(patch)
    fused = current
    if len(samples) > 1:
        best = max(samples, key=lambda p: cv2.Laplacian(p, cv2.CV_32F).var())
        fused = cv2.addWeighted(
            np.median(samples, 0).astype(np.uint8), 0.65, best, 0.35, 0
        )
    result = np.full(SHAPE, 112, np.uint8)
    result[:, :, : current.shape[1]] = np.concatenate([current, fused], 2).transpose(
        2, 0, 1
    )
    return result


def missing_slots(x, slots, missing=(1,), fill=112):
    """Erase across BOTH branches. Keep original slot positions."""
    y = list(slots)
    if len(y) != 4 or not missing or not all(0 <= i < 4 for i in missing):
        raise ValueError("expected four slot labels and valid erasure indices")
    out = x.copy()
    for i in missing:
        out[:, :, i * (WIDTH // 4) : (i + 1) * (WIDTH // 4)] = fill
        y[i] = REJECT
    if sum(t != REJECT for t in y) not in (1, 2):
        raise ValueError("a partial must have one or two visible faces")
    return out, [PARTIAL, *y]


def augment(x, rng):
    """Apply the same camera perturbation to both aligned branches."""
    h, w = HEIGHT, WIDTH
    m = cv2.getRotationMatrix2D(
        (w / 2, h / 2), rng.uniform(-3, 3), rng.uniform(0.97, 1.03)
    )
    m[0, 1] += rng.uniform(-0.045, 0.045)
    m[:, 2] += rng.uniform(-2, 2, 2)
    blur, glare, jpeg, cover = rng.random(4) < (0.24, 0.24, 0.4, 0.16)
    kernel = np.zeros((5, 5), np.float32)
    angle = rng.uniform(0, math.pi)
    dx, dy = np.rint(2 * np.array([math.cos(angle), math.sin(angle)])).astype(int)
    cv2.line(kernel, (2 - dx, 2 - dy), (2 + dx, 2 + dy), 1)
    quality = int(rng.integers(48, 94))
    spot = tuple(map(int, rng.integers([0, 0], [w, h])))
    edge = int(rng.choice([0, h - 6]))
    result = []
    for branch in np.split(x, 2):
        im = cv2.warpAffine(
            branch.transpose(1, 2, 0), m, (w, h), borderMode=cv2.BORDER_REPLICATE
        )
        if blur:
            im = cv2.filter2D(im, -1, kernel / kernel.sum())
        if glare:
            light = im.copy()
            cv2.ellipse(light, spot, (20, 6), 30, 0, 360, (255, 255, 255), -1)
            im = cv2.addWeighted(im, 0.56, light, 0.44, 0)
        if cover:
            im[edge : edge + 6, spot[0] : spot[0] + 32] = (61, 96, 58)
        if jpeg:
            ok, packet = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise ValueError("JPEG augmentation failed")
            im = cv2.imdecode(packet, cv2.IMREAD_COLOR)
        result.append(im.transpose(2, 0, 1))
    return np.concatenate(result)


def strip_events(meta):
    from public_audit import event_windows
    from replay_score import decisions

    events, viewer = meta["events"], meta["config"]["seat"]
    turns = [t["frame"] for t in decisions(events, viewer, 5)]
    calls = {w["index"]: w for w in event_windows(events, viewer, turns)}
    groups = []
    for i, e in enumerate(events):
        if e["action"] not in ("PENG", "CHI", "GANG", "BU", "UPGRADE"):
            continue
        seat = (e["seat"] - viewer) % 4
        ids = e["tiles"]
        if e["action"] == "UPGRADE":
            prev = next(
                g
                for g in groups
                if g["seat"] == seat and g["op"] == "PENG" and g["code"] == e["code"]
            )
            prev["until"] = math.ceil(e["end"] * 5)
            ids = prev["ids"] + ids
        groups.append(
            {
                "index": i,
                "seat": seat,
                "ids": ids,
                "code": e["code"],
                "op": e["action"],
                "start": math.ceil(e["time"] * 5),
                "end": math.ceil(e["end"] * 5),
                "until": meta["video"]["frames"],
            }
        )
    return groups, calls


def strip_samples(job, tracks, part, smoke):
    meta = labels.read(job / "events.json")
    groups, calls = strip_events(meta)
    small_calls = set()
    past = deque(maxlen=2)
    pixels, records = [], []
    counts = Counter()
    train = part == PARTS[0]

    def add(x, y, kind, seat=-1, small=False, event=-1, timely=False):
        pixels.append(x)
        records.append(
            {
                "y": y,
                "kind": kind,
                "seat": seat,
                "small": small,
                "event": event,
                "frame": f,
                "timely": timely,
            }
        )
        counts[kind] += 1

    for f, im, row, tiles in video_rows(job, tracks):
        if row.get("reset"):
            past.clear()
        active = [
            g
            for g in groups
            if g["start"] <= f < g["until"]
            and (
                f <= g["end"] + 12
                or f % (3 if train else 5) == 0
                or (g["index"] in calls and f <= calls[g["index"]]["stop"])
            )
        ]
        if f % 23 == 0:
            # Accept only plain, low-texture felt as an empty proposal.
            for x in (345, 500, 660):
                patch = im[258:282, x : x + 72]
                if (
                    patch.std((0, 1)).max() < 9
                    and patch[:, :, 1].mean() > patch[:, :, 2].mean()
                ):
                    crop = cv2.resize(patch, (WIDTH, HEIGHT))
                    add(
                        np.tile(crop.transpose(2, 0, 1), (2, 1, 1)),
                        [EMPTY] + [REJECT] * 4,
                        "felt",
                    )
                    break
            for t in tiles:
                if t["zone"] == "river" and t["visible"] >= 64:
                    try:
                        crop = river_negative(im, t["quad_px"])
                    except ValueError:
                        continue
                    add(crop, [EMPTY] + [REJECT] * 4, "river")
                    break
        if not groups or f < groups[0]["start"] - 2:
            continue
        now = anchors(row)
        if active:
            registered = [(old, register(points, now)) for old, points in past]
            complete = []
            for g in active:
                ts = [tiles[i] for i in g["ids"]]
                n = sum(t["zone"] == "meld" for t in ts)
                if (
                    not n
                    or (n == 3 and n < len(ts))
                    or any(
                        t["zone"] != "meld" or t["surface"] != "face" for t in ts[:n]
                    )
                ):
                    continue
                ts = ts[:n]
                quads = np.float32([t["quad_px"] for t in ts])
                idx, seat = g["index"], g["seat"]
                small = (
                    seat == 3
                    and 150 <= np.median([cv2.contourArea(q) for q in quads]) <= 300
                )
                timely = idx in calls and calls[idx]["start"] <= f <= calls[idx]["stop"]
                if small and timely:
                    small_calls.add(idx)
                if min(t["visible"] for t in ts) < 52:
                    continue
                try:
                    x = strip_tensor(im, quads, registered)
                except ValueError:
                    continue
                slots = [CODES.index(t["code"]) for t in ts] + [REJECT] * (4 - n)
                layout = PARTIAL if n < 3 else TRIPLE if n == 3 else QUAD
                add(
                    x,
                    [layout, *slots],
                    g["op"] if n >= 3 else "placing",
                    seat,
                    bool(small),
                    idx,
                    timely,
                )
                if n >= 3:
                    complete.append((seat, quads))
                if n == 3 and (f % 6 == 0 or f == g["end"]):
                    erased, y = missing_slots(
                        x, slots, fill=(55, 112, 177)[(f // 6) % 3]
                    )
                    add(erased, y, "missing_middle", seat, bool(small))
                    if f % 12 == 0:
                        erased, y = missing_slots(x, slots, (0, 2))
                        add(erased, y, "one_face", seat)
            for j, (seat, qs) in enumerate(complete):
                for other, more in complete[j + 1 :]:
                    if seat == other:
                        try:
                            pair = strip_tensor(
                                im, np.concatenate([qs, more]), registered
                            )
                        except ValueError:
                            continue
                        add(pair, [SPLIT_ROW] + [REJECT] * 4, "adjacent", seat)
        past.append((im, now))
        if smoke and counts["missing_middle"] >= 2 and len(records) >= 32:
            break
    left = [i for i, w in calls.items() if w["seat"] == 3]
    return pixels, records, {"left": left, "small_left": sorted(small_calls)}


def auxiliary_samples(extra):
    """Use only v07 train clear single faces as partial proposals, never as melds."""
    from brain.vision.tiles.dataset import pixels, rows

    images, records = [], []
    for row in rows(V07, "train"):
        if row["wall"] not in extra:
            raise ValueError("unverified v07 wall")
        image = pixels(V07, row)
        valid = [t for t in row["objects"] if t["clear"] and t["code"] in CODES]
        if valid:
            t = valid[len(records) % len(valid)]
            try:
                x = strip_tensor(image, [t["quad"]])
            except ValueError:
                continue
            images.append(x)
            records.append(
                {
                    "y": [PARTIAL, CODES.index(t["code"]), REJECT, REJECT, REJECT],
                    "kind": "v07",
                    "small": False,
                    "wall": row["wall"],
                }
            )
    return images, records, {}


def block(a, b, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, groups=groups, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(),
    )


def backbone(channels, last_stride):
    return nn.Sequential(
        block(channels, 32, 2),
        block(32, 48),
        block(48, 64, 2),
        block(64, 96),
        block(96, 128, last_stride),
        block(128, 160),
        block(160, 160, groups=160),
        nn.Conv2d(160, 192, 1, bias=False),
        nn.BatchNorm2d(192),
        nn.ReLU(),
        block(192, 192, groups=192),
        nn.Conv2d(192, 192, 1, bias=False),
        nn.BatchNorm2d(192),
        nn.ReLU(),
    )


Module = nn.Module if nn is not None else object


class StripNetV23(Module):
    def __init__(self):
        super().__init__()
        self.features = backbone(6, (2, 1))  # 6 x 36
        self.layout = nn.Sequential(
            nn.AvgPool2d((3, 9)), nn.Flatten(), nn.Linear(192 * 8, 5)
        )
        # Shared classifier, a distinct 3x3 feature patch per physical slot.
        self.slots = nn.Sequential(nn.AvgPool2d((2, 3)), nn.Conv2d(192, 28, 3, 3))

    def forward(self, x):
        z = self.features(x)
        return self.layout(z), self.slots(z).reshape(-1, 28, 4).transpose(1, 2)


def write_json(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    os.replace(stream.name, path)


def cache_wall(task):
    builder, folder, key, job, tracks, part, smoke, extra = task
    cv2.setNumThreads(1)
    path = folder / (key + ".npy")
    receipt = path.with_suffix(".json")
    sources = [
        Path(__file__),
        Path(sys.modules[builder.__module__].__file__),
        Path(action_spotter.__file__),
        Path(labels.__file__),
        Path(table.__file__),
    ]
    if job is not None:
        truth = job / "frames.jsonl"
        sources += [
            job / "plan.json",
            job / "events.json",
            job / "video.mp4",
            tracks,
            truth if truth.exists() else job / "frames.jsonl.gz",
        ]
    else:
        sources += [V07 / "train.jsonl", V07 / "manifest.json"]
    signature = [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sources]
    stamp = {
        "wall": key,
        "part": part,
        "smoke": smoke,
        "sources": signature,
        "extra": extra,
    }
    if path.exists() and receipt.exists():
        prior = labels.read(receipt)
        if prior["stamp"] == stamp:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == prior["sha256"]:
                    return receipt
    if job is None:
        xs, rows, audit = auxiliary_samples(extra)
    else:
        xs, rows, audit = builder(job, tracks, part, smoke)
    if not rows or len(xs) != len(rows):
        raise ValueError(f"{key}: missing samples")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
        np.save(stream, np.stack(xs), allow_pickle=False)
    os.replace(stream.name, path)
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(
        receipt, {"stamp": stamp, "records": rows, "audit": audit, "sha256": sha}
    )
    return receipt


class Samples:
    """Keep per-wall tensors memory mapped. Only batches become float32."""

    def __init__(self, receipts, part, shape, expand, rng, limit=None):
        self.images, self.audit, self.rows = {}, {}, []
        for path in receipts:
            receipt = labels.read(path)
            stamp = receipt["stamp"]
            if stamp["part"] != part:
                continue
            key = stamp["wall"]
            if key != path.stem:
                raise ValueError("cache wall mismatch")
            images = np.load(
                path.with_suffix(".npy"), mmap_mode="r", allow_pickle=False
            )
            if (
                images.shape != (len(receipt["records"]), *shape)
                or images.dtype != np.uint8
            ):
                raise ValueError(f"{path}: invalid cache shape")
            self.images[key], self.audit[key] = images, receipt["audit"]
            for i, row in enumerate(receipt["records"]):
                if row["kind"] == "counterfactual":
                    continue
                self.rows.extend([dict(row, key=key, index=i)] * expand(row, part))
        if limit and part == PARTS[0] and limit < len(self.rows):
            self.rows = [
                self.rows[i] for i in rng.choice(len(self.rows), limit, replace=False)
            ]
        self.y = np.array([row["y"] for row in self.rows], dtype=np.int64)
        if not len(self.y):
            raise ValueError(f"{part}: no samples")

    def batch(self, indices, transform, rng=None):
        return (
            np.stack(
                [
                    transform(self.images[r["key"]][r["index"]], rng)
                    for r in (self.rows[i] for i in indices)
                ]
            ).astype(np.float32)
            / 255
        )

    def summary(self):
        return {
            "samples": len(self.rows),
            "kinds": dict(Counter(r["kind"] for r in self.rows)),
            "walls": sorted({r.get("wall", r["key"]) for r in self.rows}),
        }


def softmax(x, t):
    z = np.asarray(x, np.float64) / t
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def temperature(logits, targets):
    """Minimise convex categorical NLL in inverse temperature on [0.1, 10]."""
    z = np.asarray(logits, np.float64).reshape(-1, logits.shape[-1])
    y = targets.ravel()
    truth = z[np.arange(len(y)), y]
    lo, hi = 0.1, 10.0
    for _ in range(28):
        mid = (lo + hi) / 2
        if ((softmax(z, 1 / mid) * z).sum(1) - truth).mean() > 0:
            hi = mid
        else:
            lo = mid
    return 2 / (lo + hi)


def balance(y, classes, device):
    freq = np.bincount(y.ravel(), minlength=classes).clip(1)
    weights = (freq.max() / freq) ** 0.4
    return torch.tensor(weights.clip(1, 6), device=device, dtype=torch.float32)


def ratio(hit, mask):
    n = int(mask.sum())
    correct = int((hit & mask).sum())
    return {"count": correct, "total": n, "rate": correct / n if n else None}


def strip_metrics(logits, data):
    layout, slots = [v.argmax(-1) for v in logits]
    y = data.y
    visible = y[:, 1:] != REJECT
    right = slots == y[:, 1:]
    exact = (layout == y[:, 0]) & right.all(1)
    complete = np.isin(y[:, 0], [TRIPLE, QUAD])
    proposed = (
        (layout == TRIPLE) & (slots[:, 3] == REJECT)
        | (layout == QUAD) & (slots[:, 3] != REJECT)
    ) & (slots[:, :3] != REJECT).all(1)
    middle = np.array([r["kind"] == "missing_middle" for r in data.rows])
    left = {(k, i) for k, m in data.audit.items() for i in m["left"]}
    small = {(k, i) for k, m in data.audit.items() for i in m["small_left"]}
    timely = {
        (r["key"], r["event"])
        for r, ok in zip(data.rows, exact & complete)
        if ok and r["timely"]
    }
    timely_small = {
        (r["key"], r["event"])
        for r, ok in zip(data.rows, exact & complete)
        if ok and r["small"] and r["timely"]
    }
    return {
        "layout_accuracy": float((layout == y[:, 0]).mean()),
        "slot_accuracy": ratio(right, visible),
        "all_slots_accuracy": float(right.mean()),
        "group_precision": ratio(exact, proposed),
        "group_recall": ratio(exact, complete),
        "missing_middle_reject": ratio(
            (layout == PARTIAL) & (slots[:, 1] == REJECT), middle
        ),
        "left_timely": [len(left & timely), len(left)],
        "left_small_timely": [len(small & timely_small), len(small)],
        "t7_as_b7": ratio(slots == CODES.index("B7"), y[:, 1:] == CODES.index("T7")),
    }


class StripTask:
    name, shape, cache_shape, heads = "strip", SHAPE, SHAPE, HEADS
    builder, model = staticmethod(strip_samples), StripNetV23
    description: ClassVar = {
        "channels": "BGR current, BGR median/sharp; up to 3 aligned frames",
        "layout": list(LAYOUTS),
        "slots": CODES + ["reject"],
        "slot_shape": [4, 28],
        "geometry": "upright quads, left aligned, 36px pitch, pad 112",
    }

    @staticmethod
    def expand(row, part):
        return 4 if part == PARTS[0] and row["small"] else 1

    @staticmethod
    def transform(x, rng):
        return augment(x, rng) if rng is not None else x

    @staticmethod
    def criterion(data, device):
        layout = balance(data.y[:, 0], 5, device)
        slot = balance(data.y[:, 1:], 28, device)
        hard = torch.tensor(
            [1.7 if r["kind"] == "missing_middle" else 1.0 for r in data.rows],
            device=device,
        )
        ce = nn.functional.cross_entropy

        def loss(pred, y, indices):
            a = ce(pred[0], y[:, 0], weight=layout, reduction="none")
            b = ce(
                pred[1].reshape(-1, 28),
                y[:, 1:].reshape(-1),
                weight=slot,
                reduction="none",
            ).reshape(-1, 4)
            return ((a + b.mean(1)) * hard[indices]).mean()

        return loss

    @staticmethod
    def calibrate(logits, data):
        return {
            "T_layout": temperature(logits[0], data.y[:, 0]),
            "T_slot": temperature(logits[1], data.y[:, 1:]),
        }

    @staticmethod
    def evaluate(logits, data, calibration):
        return strip_metrics(logits, data)

    @staticmethod
    def score(metrics):
        p = metrics["group_precision"]["rate"] or 0.0
        r = metrics["group_recall"]["rate"] or 0.0
        return (
            2 * p * r / max(p + r, 1e-9)
            + 0.25 * (metrics["missing_middle_reject"]["rate"] or 0.0)
            + 0.2 * (metrics["slot_accuracy"]["rate"] or 0.0)
        )


def export_onnx(model, path, heads, examples):
    """Atomic promotion only after real OpenCV readback of every output."""
    import onnx

    model = model.eval().cpu()
    example = torch.from_numpy(examples)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder, torch.no_grad():
        tmp = Path(folder) / path.name
        torch.onnx.export(
            model,
            example,
            str(tmp),
            input_names=["pixels"],
            output_names=list(heads),
            opset_version=17,
            dynamo=False,
            dynamic_axes={name: {0: "batch"} for name in ("pixels", *heads)},
        )
        graph = onnx.load(tmp)
        # Legacy export may alias initial BN biases via Identity(initializer).
        # Some OpenCV importers require these to be plain constants.
        constants = {v.name: v for v in graph.graph.initializer}
        for node in list(graph.graph.node):
            if node.op_type == "Identity" and node.input[0] in constants:
                alias = graph.graph.initializer.add()
                alias.CopyFrom(constants[node.input[0]])
                alias.name = node.output[0]
                constants[alias.name] = alias
                graph.graph.node.remove(node)
        ops = {n.op_type for n in graph.graph.node}
        # Constant/Reshape/Transpose only format the four slot scores.
        extra = ops - {
            "Conv",
            "BatchNormalization",
            "Relu",
            "AveragePool",
            "Flatten",
            "Gemm",
            "Constant",
            "Reshape",
            "Transpose",
        }
        if extra:
            raise ValueError(f"unexpected ONNX ops: {extra}")
        onnx.checker.check_model(graph)
        onnx.save(graph, tmp)
        size = tmp.stat().st_size
        if size > 5_000_000:
            raise ValueError(f"ONNX exceeds 5 MB: {size}")
        runtime = cv2.dnn.readNetFromONNX(str(tmp))
        errors = {}
        for batch in (example[:1], example):
            runtime.setInput(batch.numpy())
            for name, ref, actual in zip(
                heads, model(batch), runtime.forward(list(heads)), strict=True
            ):
                if tuple(ref.shape) != actual.shape:
                    raise ValueError(
                        f"{name}: output shape {actual.shape} != {ref.shape}"
                    )
                err = float(np.abs(actual - ref.numpy()).max())
                if not np.isfinite(err) or err >= 5e-4:
                    raise ValueError(f"{name}: OpenCV DNN error {err}")
                errors[name] = max(err, errors.get(name, 0))
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        os.replace(tmp, path)
    return {
        "bytes": size,
        "sha256": digest,
        "opset": 17,
        "operators": sorted(ops),
        "max_error": max(errors.values()),
        "errors": errors,
        "opencv": cv2.__version__,
    }


def predict(model, data, task, device, batch_size):
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(data.y), batch_size):
            x = data.batch(
                range(start, min(len(data.y), start + batch_size)), task.transform
            )
            result.append(
                [t.cpu().numpy() for t in model(torch.from_numpy(x).to(device))]
            )
    return [np.concatenate(v) for v in zip(*result)]


def build_data(task, args, rng):
    strip = task.name == "strip"
    split, pool, extra = verified_jobs(strip and not args.smoke)
    folder = args.output / "data" / task.name
    folder.mkdir(parents=True, exist_ok=True)
    work = []
    for part in PARTS:
        keys = split[part]
        if args.smoke:
            keys = [keys[1 if part == PARTS[0] else 0]]
        for key in keys:
            work.append((task.builder, folder, key, *pool[key], part, args.smoke, []))
    if extra:
        work.append((task.builder, folder, "v07", None, None, PARTS[0], False, extra))
    receipts = []
    if args.workers == 1:
        receipts = list(map(cache_wall, work))
    else:
        with ProcessPoolExecutor(args.workers) as executor:
            for path in executor.map(cache_wall, work):
                receipts.append(path)
                if len(receipts) % 10 == 0:
                    print(
                        f"{task.name}: {len(receipts)}/{len(work)} walls ready",
                        flush=True,
                    )
    data = [
        Samples(receipts, p, task.cache_shape, task.expand, rng, args.max_samples)
        for p in PARTS
    ]
    summary = {p: d.summary() for p, d in zip(PARTS, data)}
    for p, d in zip(PARTS, data):
        print(p, len(d.y), summary[p]["kinds"], flush=True)
    audit = {
        "partitions": summary,
        "train_walls": sorted(set(summary["train_walls"]["walls"]) - set(extra)),
        "calibration_walls": summary["calibration"]["walls"],
        "validation_walls": summary["validation"]["walls"],
        "hash": "SHA256(bytes(plan.record.wall))",
        "group_a": protected(ARCHIVE / "holdout/games.json.gz"),
        "group_b": protected(ARCHIVE / "recent.json.gz"),
        "overlap": [],
        "v07_train": extra,
        "smoke": args.smoke,
        "seed": args.seed,
    }
    if task.name == "action":
        audit["contacts"] = {
            p: sum(m["contacts"] for m in d.audit.values()) for p, d in zip(PARTS, data)
        }
        if not args.smoke and sum(audit["contacts"].values()) < 8027:
            raise ValueError("missing verified contacts")
        audit["validation_pairs"] = sum(len(m["pairs"]) for m in data[2].audit.values())
        if not args.smoke and (
            audit["validation_pairs"] != 94
            or summary["validation"]["kinds"].get("none") != 696
        ):
            raise ValueError("V22 validation denominators changed")
    write_json(folder / "manifest.json", audit)
    return data, audit


def train(task, args, data, audit, rng):
    train_set, cal, val = data
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(
        ("mps" if torch.backends.mps.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    model = task.model().to(device)
    parameters = sum(p.numel() for p in model.parameters())
    print(task.name, device, parameters, "parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, eta_min=args.lr * 0.04
    )
    loss_fn = task.criterion(train_set, device)
    best, state, history = -math.inf, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, total = rng.permutation(len(train_set.y)), torch.zeros((), device=device)
        for i in range(0, len(order), args.batch_size):
            indices = order[i : i + args.batch_size]
            x = train_set.batch(indices, task.transform, rng)
            y = torch.from_numpy(train_set.y[indices]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(
                model(torch.from_numpy(x).to(device)),
                y,
                torch.from_numpy(indices).to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.detach() * len(indices)
        schedule.step()
        cal_logits = predict(model, cal, task, device, args.batch_size)
        calibration = task.calibrate(cal_logits, cal)
        metrics = task.evaluate(
            predict(model, val, task, device, args.batch_size), val, calibration
        )
        score = task.score(metrics)
        mean_loss = total.item() / len(order)
        if not np.isfinite([score, mean_loss]).all():
            raise ValueError("non-finite training loss or score")
        history.append({"epoch": epoch, "loss": mean_loss, "score": score})
        print(history[-1], metrics, flush=True)
        if score > best:
            best = score
            state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            selected = {
                "epoch": epoch,
                "calibration": calibration,
                "validation": metrics,
                "calibration_metrics": task.evaluate(cal_logits, cal, calibration),
            }
    model.cpu().load_state_dict(state)
    folder = args.output / "weights"
    folder.mkdir(parents=True, exist_ok=True)
    name = task.name + "_v23"
    examples = val.batch(np.linspace(0, len(val.y) - 1, 8, dtype=int), task.transform)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / (name + ".onnx")
        export = export_onnx(model, path, task.heads, examples)
        if hasattr(task, "counterfactuals"):
            selected["counterfactuals"] = task.counterfactuals(
                path, val, selected["calibration"]
            )
        meta = dict(
            **audit,
            **selected,
            model=name,
            parameters=parameters,
            device=str(device),
            epochs=history,
            batch_size=args.batch_size,
            lr=args.lr,
            export=export,
            input_shape=task.shape,
            normalization="NCHW float32 / 255",
            outputs=task.heads,
            **task.description,
        )
        write_json(path.with_suffix(".meta.json"), meta)
        os.replace(path, folder / path.name)
        os.replace(path.with_suffix(".meta.json"), folder / (name + ".meta.json"))
    print(folder / (name + ".onnx"), export, flush=True)


def run(task):
    parser = argparse.ArgumentParser(description=f"Build and train {task.name}_v23")
    parser.add_argument("--output", type=Path, default=ROOT / "build/v23")
    parser.add_argument(
        "--build-data", action="store_true", help="build or verify cache only"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="one C wall per split, separate output"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help="limit effective training rows, never validation",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--seed", type=int, default=2302)
    args = parser.parse_args()
    if min(args.workers, args.epochs, args.batch_size, args.lr) <= 0 or (
        args.max_samples is not None and args.max_samples < 1
    ):
        parser.error("expected positive limits")
    if args.smoke:
        args.output = args.output / "smoke"
        args.epochs, args.max_samples = 1, min(args.max_samples or 64, 64)
    if not args.build_data and torch is None:
        parser.error(
            "source build/v123/env.sh for PyTorch training or pass --build-data"
        )
    cv2.setNumThreads(1)
    rng = np.random.default_rng(args.seed)
    data, audit = build_data(task, args, rng)
    if not args.build_data:
        train(task, args, data, audit, rng)


if __name__ == "__main__":
    run(StripTask)

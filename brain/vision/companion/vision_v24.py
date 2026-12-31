"""Companion C3. Pixel-only OpenCV DNN frontend.

Both networks use float32 NCHW BGR (x - 127.5) / 127.5. The legacy
features.normalize does patch white balancing and is deliberately not used.
The deployment receipt pins the exact training sets without needing access
to any datasets, label files or the locked directory on the inference host.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from brain.vision.tiles import regions
from brain.vision.tiles.features import CODES

SIDE = 48
CORNERS = np.float32([[0, 0], [47, 0], [47, 47], [0, 47]])
REJECT = len(CODES)
# SHA256 of newline-joined sorted wall IDs (no trailing newline), from
# V22 trained_walls.json and the train subset of v07/main/manifest.json.
PARTITIONS = {
    "train_walls": (92, "6d623e60381dcb751d445c4802a98217d932c17731cc830c3f8edd7707a4a43e"),
    "calibration_walls": (14, "1e87454b404ff4c980fd5b69f03ddf2e755a39c77ea500e4a0c22949884789a9"),
    "v07_train": (20, "0c711455ad5bcf4e88f3c64fdb7f0b7560bdffdb92ad68127d3981a5e6e71c45"),
}


def validate_partitions(meta, protected=()):
    seen = set(protected)
    for key, (size, digest) in PARTITIONS.items():
        walls = meta.get(key)
        if (not isinstance(walls, list) or len(walls) != size
                or not all(isinstance(w, str) and len(w) == 64 for w in walls)
                or len(set(walls)) != size or seen.intersection(walls)
                or hashlib.sha256("\n".join(sorted(walls)).encode()).hexdigest() != digest):
            raise ValueError(f"overlap or incorrect frozen partition: {key}")
        seen.update(walls)


def verify_weight_receipt(onnx_path, expected_model):
    path = Path(onnx_path)
    meta = json.loads(path.with_suffix(".meta.json").read_bytes())
    if (expected_model not in ("faces_v24", "finder_v24") or not isinstance(meta, dict)
            or meta.get("model") != expected_model or meta.get("smoke") is not False):
        raise ValueError("wrong model or non-production receipt")
    validate_partitions(meta)
    if "sampled_train_walls" in meta and meta["sampled_train_walls"] != sorted(meta["train_walls"]):
        raise ValueError("incomplete production training set")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta.get("sha256"):
            raise ValueError("weight SHA-256 mismatch")
    face = expected_model == "faces_v24"
    value = meta.get("temperature" if face else "threshold")
    if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            or (not face and value >= 1) or (face and meta.get("input_size") != SIDE)):
        raise ValueError("bad input or calibration receipt")
    return meta


def rectify_48(im, quad):
    matrix = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), CORNERS)
    return cv2.warpPerspective(im, matrix, (SIDE, SIDE), borderMode=cv2.BORDER_REPLICATE)


def normalize_bgr(images):
    x = np.asarray(images)
    if x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError("expected NHWC BGR")
    if len(x) == 1 and x.dtype == np.uint8:
        # Finder's full image: deinterleave directly into the destination.
        # Keep the original float32 division (a reciprocal can round differently).
        blob = cv2.dnn.blobFromImage(x[0])
        blob -= 127.5
        blob /= 127.5
        return blob
    x = np.asarray(x, np.float32)
    return np.ascontiguousarray(((x - 127.5) / 127.5).transpose(0, 3, 1, 2))


def rotation_batch(crops):
    x = normalize_bgr(crops)
    if x.shape[2:] != (SIDE, SIDE):
        raise ValueError("expected 48x48 patches")
    return np.concatenate([np.rot90(x, k, (2, 3)) for k in range(4)])


def average_logits(output, count):
    z = np.asarray(output)
    if z.shape != (4 * count, REJECT + 1) or not np.isfinite(z).all():
        raise ValueError("invalid face logits")
    return z.reshape(4, count, REJECT + 1).mean(0)


def probabilities(logits, temperature):
    z = np.asarray(logits, np.float64) / temperature
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


class FacesV24Net:
    """classify returns an N x 28 array. last_stats describes just that call."""

    def __init__(self, weights_path, *, chunk=16, load_net=None):
        self.meta = verify_weight_receipt(weights_path, "faces_v24")
        self.temperature = self.meta["temperature"]
        self.net = (load_net or cv2.dnn.readNetFromONNX)(str(weights_path))
        if chunk < 1:
            raise ValueError("empty face batch")
        self.chunk = chunk
        self.last_stats = {}

    def classify(self, crops):
        start = time.perf_counter()
        out = np.empty((len(crops), REJECT + 1), np.float64)
        batches = 0
        for i in range(0, len(crops), self.chunk):
            part = crops[i:i + self.chunk]
            self.net.setInput(rotation_batch(part))
            z = average_logits(self.net.forward(), len(part))
            out[i:i + len(part)] = probabilities(z, self.temperature)
            batches += 1
        self.last_stats = dict(crops=len(out), batches=batches,
                               ms=1000 * (time.perf_counter() - start))
        return out


def _classify(image, tiles, faces_net):
    faces = [t for t in tiles if t["surface"] == "face" and t.get("quad") is not None]
    crops = [rectify_48(image, t["quad"]) for t in faces]
    for t, p, crop in zip(faces, faces_net.classify(crops), crops, strict=True):
        k = int(np.argmax(p))
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        area = cv2.contourArea(np.float32(t["quad"]))
        quality = min(1.0, math.sqrt(area / 640)) * math.sqrt(sharp / (sharp + 90))
        t.update(probs=p.tolist(), confidence=float(p[k]), code=None, quality=quality,
                 patch=cv2.resize(gray, (12, 12), interpolation=cv2.INTER_AREA))
        # Retain geometric state and the entire posterior independently of
        # the hard public label used by Tracker. Never promote private tiles.
        if t["state"] in ("clear", "uncertain"):
            if k != REJECT and p[k] >= (.96 if t.get("border") else .88):
                t.update(state="clear", code=CODES[k])
            else:
                t["state"] = "uncertain"


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def suppress(candidates):
    """Greedy overlap-over-smaller-area NMS, also across scales and rotations."""
    if not candidates:
        return []
    items = sorted(candidates, key=lambda c: -c[1])
    quads = np.stack([r[0] for r in items])
    lo, hi = quads.min(1), quads.max(1)
    areas = np.array([cv2.contourArea(q) for q in quads])
    removed = np.zeros(len(items), bool)
    keep = []
    for i, item in enumerate(items):
        if removed[i]:
            continue
        keep.append(item)
        overlaps = np.minimum(hi[i], hi[i+1:]) - np.maximum(lo[i], lo[i+1:])
        for j in np.flatnonzero((overlaps > 0).all(1) & ~removed[i+1:]) + i + 1:
            area = cv2.intersectConvexConvex(item[0], items[j][0])[0]
            if area > .55 * min(areas[i], areas[j]):
                removed[j] = True
    return keep


def decode_proposals(output, threshold, size):
    """Decode a single CHW prediction in unpadded network pixel coordinates."""
    w, h = size
    if output.shape != (11, ((h+15)//16)*4, ((w+15)//16)*4):
        raise ValueError("unexpected finder output shape")
    heat = _sigmoid(output[0])
    peaks = (heat >= threshold) & (heat == cv2.dilate(heat, np.ones((3, 3), np.uint8)))
    ys, xs = np.nonzero(peaks)
    result = []
    for i in np.argsort(-heat[ys, xs])[:240]:
        x, y = xs[i], ys[i]
        row = output[:, y, x]
        q = row[1:9].reshape(4, 2) * 24 + np.float32([4*x + 2, 4*y + 2])
        if not np.isfinite(row).all() or not cv2.isContourConvex(q) or cv2.contourArea(q) < 75:
            continue
        cx, cy = q.mean(0)
        if 0 <= cx < w and 0 <= cy < h:
            back, clear = _sigmoid(row[9:11])
            result.append((q, float(heat[y, x]), float(back), float(clear)))
    return suppress(result)


class FinderV24Net:
    """Use read(image, faces_net) or bind faces_net once at construction."""

    def __init__(self, weights_path, faces_net=None, *, fast_single_pass=True,
                 hand_zoom=False, min_hand=10, load_net=None):
        self.meta = verify_weight_receipt(weights_path, "finder_v24")
        self.threshold = self.meta["threshold"]
        self.net = (load_net or cv2.dnn.readNetFromONNX)(str(weights_path))
        self.faces_net = faces_net
        self.fast_single_pass = fast_single_pass
        self.hand_zoom = hand_zoom
        self.min_hand = min_hand
        self.last_stats = {}

    def _detect(self, im, width):
        # Also implements V23 strip proposal's small-ROI reader interface.
        h, w = im.shape[:2]
        height = max(1, round(h * width / w))
        small = im if w == width else cv2.resize(
            im, (width, height), interpolation=cv2.INTER_AREA if width < w else cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(small, 0, -height % 16, 0, -width % 16, cv2.BORDER_REPLICATE)
        self.net.setInput(normalize_bgr(padded[None]))
        raw = self.net.forward()[0]
        scale = np.float32([w / width, h / height])
        return [(q * scale, s, b, c) for q, s, b, c in
                decode_proposals(raw, self.threshold, (width, height))]

    def detect(self, im):
        start = time.perf_counter()
        h, w = im.shape[:2]
        items = list(self._detect(im, 1024))
        if not self.fast_single_pass:
            edge = np.float32([w-1, h-1])
            items.extend((edge-q, s, b, c) for q, s, b, c in
                         self._detect(cv2.rotate(im, cv2.ROTATE_180), 1024))
            items = suppress(items)
        zoomed = False
        if self.hand_zoom:
            lower = [q for q, _, b, _ in items if b < .5 and q[:, 1].mean() > h * .68]
            if len(lower) < self.min_hand or any(
                    (q < 0).any() or (q >= [w, h]).any() for q in lower):
                top = int(h * .56)
                offset = np.float32([0, top])
                items.extend((q + offset, s, b, c)
                             for q, s, b, c in self._detect(im[top:], 1536)
                             if q[:, 1].min() > 0 and q[:, 1].mean() + top > h * .65)
                items = suppress(items)
                zoomed = True
        self.last_stats = dict(ms=1000 * (time.perf_counter()-start), zoomed=zoomed,
                               passes=1 + int(not self.fast_single_pass) + int(zoomed))
        return items

    def read(self, im, faces_net=None):
        classifier = faces_net if faces_net is not None else self.faces_net
        if classifier is None:
            raise ValueError("read requires a FacesV24Net")
        bounds = im.shape[1::-1]
        tiles = []
        for q, score, back, clear in self.detect(im):
            core = q * .90 + q.mean(0) * .10
            border = bool((q < 0).any() or (q >= bounds).any())
            state = "occluded" if clear < .55 else "clear"
            if (core < 0).any() or (core >= bounds).any():
                state = "truncated"
            elif back < .5 and state == "clear" and cv2.contourArea(q) < 200:
                state = "small"
            tiles.append(dict(quad=q.astype(float).round(2).tolist(), score=score,
                              surface="back" if back >= .5 else "face", border=border,
                              state=state, code=None, confidence=None))
        _classify(im, tiles, classifier)
        return tiles


def rescore_frame(frame, image, row, faces_net):
    """Also usable as eval_runner's frontend with faces_net bound by partial."""
    if row["frame"] != frame or tuple(row.get("size", image.shape[1::-1])) != image.shape[1::-1]:
        raise ValueError("unaligned track row")
    # Discard stale legacy votes, memory and events. C2 consumes anonymous tiles only.
    tiles = [dict(t) for t in row["tiles"]]
    _classify(image, tiles, faces_net)
    return dict(frame=frame, t_ms=row["t_ms"], size=list(image.shape[1::-1]), tiles=tiles)


def _frames(path, stop):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("missing frame rate")
        # The studio concatenates 5 Hz clips. Container averages can be
        # 4.97-4.99 Hz at segment boundaries; prefer actual presentation time.
        i, previous = 0, -1.
        while stop is None or i <= stop:
            ok, image = cap.read()
            if not ok:
                if i == 0 or i < total:
                    raise ValueError(f"short video at {i}")
                break
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not math.isfinite(ms) or ms <= previous:
                ms = 0. if i == 0 else previous + 1000 / fps
            yield i, image, ms
            previous = ms
            i += 1
    finally:
        cap.release()


def rescore_tracks_stream(video_path, tracks_path, faces_net, *, stop=None):
    """Strict lockstep, including frame zero through stop (inclusive)."""
    opener = gzip.open if str(tracks_path).endswith(".gz") else open
    with opener(tracks_path, "rb") as rows:
        for i, image, _ in _frames(video_path, stop):
            line = rows.readline()
            if not line:
                raise ValueError(f"missing tracks at {i}")
            yield i, image, rescore_frame(i, image, json.loads(line), faces_net)
        if stop is None and rows.readline():
            raise ValueError("tracks extend past video")


def raw_video_stream(video_path, finder_net, faces_net, *, stop=None, engine=None):
    """No tracks, answers or lookahead. Pass engine=engine to bind V24 to
    C2's optional strip re-detection path before the first engine.step.
    """
    # Legacy tiles modules use sibling absolute imports.
    directory = str(Path(regions.__file__).parent)
    sys.path.insert(0, directory)
    try:
        from brain.vision.tiles.observe import camera, thumbnail
        from brain.vision.tiles.tracking import Tracker
    finally:
        sys.path.remove(directory)
    if engine is not None:
        engine.vision.reader = finder_net
        engine.vision.v24 = True
    layout, tracker, prev = regions.Regions(), Tracker(), None
    for i, image, ms in _frames(video_path, stop):
        thumb = thumbnail(image)
        motion = camera(prev, thumb)
        prev = thumb
        size = list(image.shape[1::-1])
        tiles = finder_net.read(image, faces_net)
        for t, (p, xy) in zip(tiles, layout.describe(tiles, size), strict=True):
            t.update(prob=p.tolist(), xy=xy.tolist())
        row = dict(frame=i, t_ms=ms, size=size, tiles=tiles,
                   motion=None if motion is None else motion.tolist())
        yield i, image, tracker.step(row)

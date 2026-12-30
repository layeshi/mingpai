"""Frozen V19 face scores and short, single-object evidence pools (V22.4).

No wall, action or answer inputs. Probabilities are in features.CODES order
followed by the classifier's existing reject class. Entropy is in bits.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import CODES, SIDE, rectify
from v19 import VisionReader


def temperature_scale(probabilities, temperature=1.0):
    """Equivalent to softmax(logits/T), including the reject logit."""
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.ndim == 0
        or p.shape[-1] != len(CODES) + 1
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p.sum(axis=-1) <= 0).any()
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("expected nonnegative 28-way probabilities and positive T")
    with np.errstate(divide="ignore"):
        logits = np.log(p)
    w = np.exp((logits - logits.max(axis=-1, keepdims=True)) / temperature)
    return w / w.sum(axis=-1, keepdims=True)


def entropy(p):
    positive = p[p > 0]
    return float(-positive @ np.log2(positive))


def _patch(crop):
    crop = np.asarray(crop)
    if not crop.size:
        raise ValueError("empty face")
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    if crop.shape[2] == 4:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
    return cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class SoftFace:
    raw: np.ndarray
    probabilities: np.ndarray
    top_k: tuple
    entropy: float
    quality: float
    area: float
    sharpness: float
    patch: np.ndarray

    @property
    def reject(self):
        return float(self.probabilities[-1])

    @property
    def faces(self):
        return dict(zip(CODES, self.probabilities[:-1].tolist(), strict=True))


class SoftFaces:
    """Classify BGR crops or rectify quadrilaterals from an unscaled frame."""

    def __init__(self, temperature=1.0, top_k=5, reader=None):
        if not 1 <= top_k <= len(CODES):
            raise ValueError("invalid top_k")
        self.reader = reader if reader is not None else VisionReader()
        self.owned = reader is None
        self.temperature = temperature
        self.top_k = top_k

    def close(self):
        if self.owned:
            self.reader.worker.shutdown()

    def read(self, crop, area=None):
        return self.classify([crop], None if area is None else [area])[0]

    def from_frame(self, image, tiles):
        quads = [np.float32(t["quad"]) for t in tiles]
        return self.classify(
            [rectify(image, q) for q in quads], [cv2.contourArea(q) for q in quads]
        )

    def classify(self, crops, areas=None):
        patches = [_patch(c) for c in crops]
        if not patches:
            return []
        if areas is None:
            areas = [c.shape[0] * c.shape[1] for c in crops]
        raw = temperature_scale(self.reader.classify(patches))
        calibrated = temperature_scale(raw, self.temperature)
        result = []
        for patch, area, r, p in zip(patches, areas, raw, calibrated, strict=True):
            if not math.isfinite(area) or area <= 0:
                raise ValueError("invalid area")
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
            sharp = float(cv2.Laplacian(gray, cv2.CV_32F)[2:-2, 2:-2].var())
            quality = min(1.0, math.sqrt(area / 640)) * math.sqrt(sharp / (sharp + 90))
            top = tuple((CODES[i], float(p[i])) for i in np.argsort(-p[:-1])[: self.top_k])
            result.append(SoftFace(r, p, top, entropy(p), quality, float(area), sharp, patch))
        return result


@dataclass(frozen=True)
class Vote:
    probabilities: np.ndarray
    code: str | None
    confidence: float
    distinct: int
    weight: float
    conflict: bool


class SoftEvidencePool:
    """One pool per continuous track. Supply raw scores and actual pixels.

    A time stamp or a changed box alone is never a new view. Compare against
    *all* admitted views, including cyclic corner changes. Limit both memory
    and total log evidence. Significant contradictory votes veto acceptance
    even if an earlier view was very confident.
    """

    def __init__(self, temperature=1.0, threshold=0.95):
        self.temperature = temperature
        self.threshold = threshold
        self.views = []
        self.log_sum = np.zeros(len(CODES) + 1)
        self.weight = 0.0
        self.largest = 0.0
        self.support = 0
        self.leaders = set()
        self.last = None

    def add(self, probabilities, crop, *, quality=1.0, frame=None):
        p = temperature_scale(probabilities, self.temperature)
        if p.ndim != 1 or not 0 <= quality <= 1:
            raise ValueError("expected a single view with quality in [0,1]")
        if frame is not None:
            if self.last is not None and frame <= self.last:
                return self.vote()
            self.last = frame
        # Downsampling suppresses codec noise. Keep absolute brightness.
        sig = cv2.resize(_patch(crop), (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32)
        if quality >= 0.1 and p.max() >= 0.5:
            self.leaders.add(int(p.argmax()))
        if not quality or len(self.views) >= 16:
            return self.vote()
        novelty = 1.0
        if self.views:
            rotations = np.stack([np.rot90(sig, i) for i in range(4)])
            distance = np.abs(rotations[:, None] - np.asarray(self.views)).mean((2, 3, 4)).min()
            if distance < 3.0:
                return self.vote()
            novelty = min(0.90, (float(distance) - 3.0) / 12.0)
        weight = min(5.5 - self.weight, quality * novelty)
        if weight > 0:
            self.views.append(sig)
            self.weight += weight
            self.largest = max(self.largest, weight)
            self.support += int(p.max() >= 0.5 and quality >= 0.1)
            self.log_sum += weight * np.log(np.maximum(p, 1e-12))
        return self.vote()

    def vote(self):
        # One calibrated view is the starting point, even for a tiny face.
        # Only the *other* views add discounted evidence. Otherwise a single
        # small patch gets both temperature scaling and severe flattening.
        extra = self.weight - self.largest
        strength = min(5.5, 1 + extra)
        scale = strength / self.weight if self.weight else 1.0
        p = np.exp((self.log_sum - self.log_sum.max()) * scale)
        p /= p.sum()
        k = int(p.argmax())
        conflict = len(self.leaders) > 1
        accepted = (
            k < len(CODES)
            and self.leaders == {k}
            and self.support >= 2
            and extra >= 0.4
            and p[k] >= self.threshold
        )
        return Vote(
            p, CODES[k] if accepted else None, float(p[k]), len(self.views), self.weight, conflict
        )


def _shape(tile):
    # Centred and scale-normalised corners retain slant and perspective.
    q = np.asarray(tile["quad"])
    centered = q - q.mean(0)
    return centered / max(1.0, np.linalg.norm(centered))


def _compatible(previous, shape):
    return min(np.linalg.norm(previous - np.roll(shape, k, axis=0)) for k in range(4)) < 0.32


class TrackFaces:
    """Causal frame-by-frame readout for the hand edge and left melds only."""

    def __init__(self, model):
        self.model = model
        self.active = {}
        self.last = None

    def step(self, row, image):
        f, ms, seg = row["frame"], row["t_ms"], row["segment"]
        if (
            row.get("reset")
            or row.get("duplicate")
            or not self.last
            or seg != self.last[2]
            or f != self.last[0] + 1
            or not 0 < ms - self.last[1] <= 450
            or any(
                e["kind"] in ("discard", "transfer") and e.get("seat") == 0 for e in row["changes"]
            )
        ):
            self.active.clear()
        self.last = f, ms, seg
        if row.get("duplicate"):
            return {}
        hand = [t for t in row["tiles"] if (t["zone"], t["seat"]) == ("hand", 0)]
        tiles = [t for t in row["tiles"] if (t["zone"], t["seat"]) == ("meld", 3)]
        if hand:
            tiles.append(max(hand, key=lambda t: sum(x for x, y in t["quad"])))
        tiles = [
            t
            for t in tiles
            if t["surface"] == "face" and not t["border"] and t["state"] != "truncated"
        ]
        prev, self.active = self.active, {}
        results = {}
        for t, face in zip(tiles, self.model.from_frame(image, tiles), strict=True):
            key = (t["zone"], t["seat"], t["id"])
            point = np.mean(t["quad"], axis=0)
            shape = _shape(t)
            old = prev.get(key)
            # A left-hand meld can have adjacent, interchangeable-looking
            # tracks. Break the history on a jump into a neighbour's slot.
            distance = math.dist(point, old[1]) if old else 0.0
            ambiguous = t["zone"] == "meld" and any(
                k != key and k[:2] == key[:2] and math.dist(point, other[1]) <= distance
                for k, other in prev.items()
            )
            if (
                not old
                or t.get("inferred_link")
                or t.get("region_conflict")
                or t.get("event_uncertain")
                or ms - old[0] > 2200
                or ambiguous
                or not _compatible(old[3], shape)
                or distance > 1.75 * math.sqrt(face.area)
                or not 0.55 <= face.area / old[2] <= 1.8
            ):
                start, pool, total, count = ms, SoftEvidencePool(self.model.temperature), 0.0, 0
            else:
                start, _, _, _, pool, total, count = old
            total = total + face.raw
            count += 1
            vote = pool.add(face.raw, face.patch, quality=face.quality, frame=f)
            if not (t.get("inferred_link") or t.get("event_uncertain") or t.get("region_conflict")):
                self.active[key] = start, point, face.area, shape, pool, total, count
            results[t["id"]] = (face, vote, total / count)
        return results

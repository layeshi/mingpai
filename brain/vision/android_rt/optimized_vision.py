"""Composable zero-weight-change vision optimizations for Android real-time play.

Every optimization is strictly causal (uses only current and past pixels) and
individually toggleable for controlled one-factor-at-a-time ablation:
  1. finder_width:     Full-frame FinderV24 input width (1024 baseline; e.g. 768/832).
  2. adaptive_rot:     1-rotation FacesV24 fast path with 4-rotation fallback when
                       confidence < rot_thresh, reject, border, or non-clear state.
  3. face_cache:       Homography-guided reuse of stably classified stationary tiles
                       with rotation-invariant 12x12 patch verification + TTL refresh.
  4. roi_mode:         Motion-guided ROI FinderV24 + homography tile propagation +
                       periodic/pan full-frame keyframe refresh.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from brain.vision.companion import vision_v24 as v
from brain.vision.tiles import regions
from brain.vision.tiles.features import CODES

SIDE = v.SIDE
REJECT = v.REJECT


@dataclass
class OptConfig:
    name: str = "baseline"
    finder_width: int = 1024
    adaptive_rot: bool = False
    rot_thresh: float = 0.992
    face_cache: bool = False
    cache_patch_l1: float = 5.5
    cache_min_ncc: float = 0.96
    cache_max_dist: float = 0.14
    cache_min_conf: float = 0.98
    cache_min_hits: int = 2
    cache_ttl: int = 10
    roi_mode: bool = False
    full_interval: int = 5
    pan_thresh_640: float = 22.0
    diff_thresh: int = 20
    roi_pad_640: int = 28
    roi_max_frac: float = 0.50
    roi_min_side: int = 160
    roi_buckets: tuple = ((224, 224), (256, 384), (384, 256), (320, 512))
    roi_scale: float = 1.0  # optional scale factor inside ROI (1.0 = native 1024 coords)
    # Adaptive keyframe skip: skip Finder on quiet frames (pan < skip_pan and no solid table/hand change)
    adaptive_skip: bool = False
    skip_max_gap: int = 1        # max consecutive Finder skips (1 => at least 2.5 Hz guaranteed)
    skip_pan_640: float = 16.0   # force Finder if head pan > 16px on 640x360
    skip_table_diff_frac: float = 0.012  # force Finder if >1.2% of table/hand has solid pixel diff
    skip_tile_diff: float = 18.0         # force Finder if any tracked tile patch changed >18
    # Optional fast full-frame finder scale on non-keyframe/all frames
    strip_reuse: bool = False


def canonicalize_quad(quad: np.ndarray) -> np.ndarray:
    """Cyclically roll quad corners so the top-left-most corner comes first.

    Preserves winding order (so front vs back stays intact) while making
    rectify_48 orientation consistent across frames for patch comparison and
    single-rotation classification.
    """
    q = np.asarray(quad, np.float32)
    # Corner with smallest (x + y) is deterministically top-left in image coords
    idx = int(np.argmin(q[:, 0] + q[:, 1]))
    return np.roll(q, -idx, axis=0)


def _rot_invariant_patch_match(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return (min_l1, max_ncc) across the four 90-degree rotations of 24x24 BGR patches."""
    af = a.astype(np.float32)
    af0 = af - af.mean()
    anorm = float(np.linalg.norm(af0))
    best_l1 = 255.0
    best_ncc = -1.0
    for k in range(4):
        rk = b if k == 0 else np.rot90(b, k, axes=(0, 1))
        l1 = float(np.abs(af - rk.astype(np.float32)).mean())
        if l1 < best_l1:
            best_l1 = l1
            rf = rk.astype(np.float32)
            rf0 = rf - rf.mean()
            rnorm = float(np.linalg.norm(rf0))
            if anorm > 1e-3 and rnorm > 1e-3:
                best_ncc = float(np.dot(af0.ravel(), rf0.ravel()) / (anorm * rnorm))
            else:
                best_ncc = 1.0 if l1 < 3.0 else 0.0
    return best_l1, best_ncc


class InstrumentedFacesNet:
    """Wraps FacesV24Net with exact call logging and optional 1-rot/4-rot gating."""

    def __init__(self, weights_path, cfg: OptConfig, *, chunk=16, load_net=None):
        self.inner = v.FacesV24Net(weights_path, chunk=chunk)
        if load_net is not None:
            self.inner.net = load_net(str(weights_path))
        self.cfg = cfg
        self.temperature = self.inner.temperature
        self.frame_batches: list[int] = []
        self.frame_crops_1rot = 0
        self.frame_crops_4rot = 0

    def reset_frame_stats(self):
        self.frame_batches = []
        self.frame_crops_1rot = 0
        self.frame_crops_4rot = 0

    def _run_batch(self, x: np.ndarray) -> np.ndarray:
        self.frame_batches.append(int(x.shape[0]))
        self.inner.net.setInput(x)
        return self.inner.net.forward()

    def classify_standard(self, crops: list[np.ndarray]) -> np.ndarray:
        """Exact baseline 4-rotation averaging."""
        if not crops:
            return np.empty((0, REJECT + 1), np.float64)
        out = np.empty((len(crops), REJECT + 1), np.float64)
        chunk = self.inner.chunk
        for i in range(0, len(crops), chunk):
            part = crops[i : i + chunk]
            x = v.rotation_batch(part)
            raw = self._run_batch(x)
            z = v.average_logits(raw, len(part))
            out[i : i + len(part)] = v.probabilities(z, self.temperature)
        self.frame_crops_4rot += len(crops)
        return out

    def classify_adaptive(self, crops: list[np.ndarray], force_4rot: list[bool]) -> np.ndarray:
        """Confidence-gated 1-rotation fast path with 4-rotation fallback."""
        if not crops:
            return np.empty((0, REJECT + 1), np.float64)
        n = len(crops)
        out = np.empty((n, REJECT + 1), np.float64)

        # Split into immediate 4-rot (non-clear/border) and 1-rot candidates
        idx_fast = [i for i, f4 in enumerate(force_4rot) if not f4]
        idx_full = [i for i, f4 in enumerate(force_4rot) if f4]

        # 1. Run 1-rotation pass on fast candidates (up to 64 per chunk)
        x_norm = v.normalize_bgr(crops)
        z0_map = {}
        fallback_from_fast = []
        if idx_fast:
            for s in range(0, len(idx_fast), 64):
                sub = idx_fast[s : s + 64]
                x1 = np.ascontiguousarray(x_norm[sub])
                z1 = self._run_batch(x1)
                p1 = v.probabilities(z1, self.temperature)
                for j, orig_i in enumerate(sub):
                    k = int(p1[j].argmax())
                    conf = float(p1[j, k])
                    if k != REJECT and conf >= self.cfg.rot_thresh:
                        out[orig_i] = p1[j]
                        self.frame_crops_1rot += 1
                    else:
                        z0_map[orig_i] = z1[j]
                        fallback_from_fast.append(orig_i)

        # 2. For fallback tiles that already have rot-0 logits, only run rot 1,2,3!
        if fallback_from_fast:
            for s in range(0, len(fallback_from_fast), 16):
                sub = fallback_from_fast[s : s + 16]
                x_sub = x_norm[sub]
                x_rest = np.concatenate([np.rot90(x_sub, r, (2, 3)) for r in (1, 2, 3)])
                z_rest = self._run_batch(np.ascontiguousarray(x_rest)).reshape(3, len(sub), REJECT + 1)
                z0 = np.stack([z0_map[i] for i in sub], axis=0)
                z_avg = (z0 + z_rest.sum(axis=0)) / 4.0
                p4 = v.probabilities(z_avg, self.temperature)
                for j, orig_i in enumerate(sub):
                    out[orig_i] = p4[j]
                self.frame_crops_4rot += len(sub)

        # 3. Tiles forced to 4-rot from the start
        if idx_full:
            for s in range(0, len(idx_full), 16):
                sub = idx_full[s : s + 16]
                x_sub = x_norm[sub]
                x_all = np.concatenate([np.rot90(x_sub, r, (2, 3)) for r in range(4)])
                z_all = self._run_batch(np.ascontiguousarray(x_all))
                z_avg = v.average_logits(z_all, len(sub))
                p4 = v.probabilities(z_avg, self.temperature)
                for j, orig_i in enumerate(sub):
                    out[orig_i] = p4[j]
                self.frame_crops_4rot += len(sub)

        return out


class InstrumentedFinderNet:
    """Wraps FinderV24Net to log exact input shapes and support ROI / width scaling."""

    def __init__(self, weights_path, faces_net: InstrumentedFacesNet, cfg: OptConfig, *, load_net=None):
        self.inner = v.FinderV24Net(
            weights_path, faces_net=faces_net, fast_single_pass=True, hand_zoom=False
        )
        if load_net is not None:
            self.inner.net = load_net(str(weights_path))
        self.faces_net = faces_net
        self.cfg = cfg
        self.threshold = self.inner.threshold
        self.frame_shapes: list[tuple[int, int]] = []

    def reset_frame_stats(self):
        self.frame_shapes = []

    def _detect(self, im: np.ndarray, width: int):
        """Also called by V23 strip proposal re-detection (160x160 ROI)."""
        h, w = im.shape[:2]
        height = max(1, round(h * width / w))
        small = (
            im
            if w == width
            else cv2.resize(
                im, (width, height), interpolation=cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
            )
        )
        pad_h = -height % 16
        pad_w = -width % 16
        padded = cv2.copyMakeBorder(small, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        self.frame_shapes.append((int(padded.shape[0]), int(padded.shape[1])))
        self.inner.net.setInput(v.normalize_bgr(padded[None]))
        raw = self.inner.net.forward()[0]
        scale = np.float32([w / width, h / height])
        return [
            (q * scale, s, b, c)
            for q, s, b, c in v.decode_proposals(raw, self.threshold, (width, height))
        ]

    def detect_full(self, im: np.ndarray):
        return list(self._detect(im, self.cfg.finder_width))

    def detect_roi(self, im: np.ndarray, box: tuple[int, int, int, int]):
        """Run FinderV24 on a cropped ROI box (x0, y0, x1, y1) in full-image coords."""
        x0, y0, x1, y1 = box
        crop = im[y0:y1, x0:x1]
        roi_w = x1 - x0
        target_w = max(16, round(roi_w * self.cfg.roi_scale / 16) * 16)
        offset = np.float32([x0, y0])
        return [(q + offset, s, b, c) for q, s, b, c in self._detect(crop, target_w)]


def _items_to_tiles(items, bounds) -> list[dict]:
    tiles = []
    for q, score, back, clear in items:
        q = canonicalize_quad(q)
        core = q * 0.90 + q.mean(0) * 0.10
        border = bool((q < 0).any() or (q >= bounds).any())
        state = "occluded" if clear < 0.55 else "clear"
        if (core < 0).any() or (core >= bounds).any():
            state = "truncated"
        elif back < 0.5 and state == "clear" and cv2.contourArea(q) < 200:
            state = "small"
        tiles.append(
            dict(
                quad=q.astype(float).round(2).tolist(),
                score=score,
                surface="back" if back >= 0.5 else "face",
                border=border,
                state=state,
                code=None,
                confidence=None,
                _raw=(q, score, back, clear),
            )
        )
    return tiles


def _scale_homography(H_640: np.ndarray, w_full: int, h_full: int, w_th: int, h_th: int) -> np.ndarray:
    sx = w_full / w_th
    sy = h_full / h_th
    S = np.diag([sx, sy, 1.0])
    S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
    return S @ H_640 @ S_inv


def _align_box(
    x0, y0, x1, y1, w_full, h_full, min_side=160, buckets=()
) -> tuple[int, int, int, int] | None:
    """Snap ROI box to the smallest fixed hardware bucket (H, W) that covers it.

    Using 3-4 fixed canonical shapes lets Android XNNPACK and NNAPI pre-compile
    static graphs once at startup with zero dynamic-shape bugs or runtime
    session creation! Returns None if box exceeds all buckets (caller falls back
    to full-frame detection).
    """
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    req_w = max(min_side, x1 - x0)
    req_h = max(min_side, y1 - y0)
    if buckets:
        chosen = None
        for bh, bw in sorted(buckets, key=lambda hw: hw[0] * hw[1]):
            if bw >= req_w and bh >= req_h and bw <= w_full and bh <= h_full:
                chosen = (bh, bw)
                break
        if chosen is None:
            return None
        bh, bw = chosen
    else:
        bw = min(w_full, int(math.ceil(req_w / 16.0)) * 16)
        bh = min(h_full, int(math.ceil(req_h / 16.0)) * 16)
    nx0 = int(round(cx - bw / 2.0))
    ny0 = int(round(cy - bh / 2.0))
    nx0 = max(0, min(w_full - bw, (nx0 // 16) * 16))
    ny0 = max(0, min(h_full - bh, (ny0 // 16) * 16))
    return (nx0, ny0, nx0 + bw, ny0 + bh)


def _compute_motion_rois(
    prev_th: np.ndarray,
    curr_th: np.ndarray,
    H_640: np.ndarray,
    prev_items: list,
    H_full: np.ndarray,
    full_shape: tuple[int, int],
    cfg: OptConfig,
) -> tuple[bool, list[tuple[int, int, int, int]], float]:
    """Return (need_full, roi_boxes, pan_shift_640)."""
    th_h, th_w = curr_th.shape[:2]
    full_h, full_w = full_shape

    # 1. Check camera pan magnitude on 640x360
    probe_pts = np.float32([[[th_w * 0.5, th_h * 0.5], [80, 60], [th_w - 80, 60], [th_w - 80, th_h - 60], [80, th_h - 60]]])
    warped_pts = cv2.perspectiveTransform(probe_pts, H_640)[0]
    pan_shift = float(np.linalg.norm(warped_pts - probe_pts[0], axis=1).max())
    if pan_shift > cfg.pan_thresh_640:
        return True, [], pan_shift

    # 2. Warp previous thumbnail and compute cleaned pixel diff
    warped = cv2.warpPerspective(prev_th, H_640, (th_w, th_h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full((th_h, th_w), 255, np.uint8), H_640, (th_w, th_h), flags=cv2.INTER_NEAREST) > 250
    diff = np.abs(curr_th.astype(np.int16) - warped.astype(np.int16)).max(axis=2)
    mask = ((diff > cfg.diff_thresh) & valid).astype(np.uint8) * 255

    # Remove 1-2px subpixel / parallax edge halos, keep real hand/tile bodies
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    # Mark newly uncovered border regions (>6 px wide) if any
    invalid = (~valid).astype(np.uint8) * 255
    invalid_core = cv2.erode(invalid, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    mask = cv2.bitwise_or(mask, invalid_core)

    # Also check previously known tile footprints for subtle disappearances/changes
    sx_inv = th_w / full_w
    sy_inv = th_h / full_h
    for q_prev, _s, _b, _c in prev_items:
        qw = cv2.perspectiveTransform(q_prev[None], H_full)[0]
        cx, cy = qw.mean(0)
        if not (0 <= cx < full_w and 0 <= cy < full_h):
            continue
        x0 = max(0, int(qw[:, 0].min() * sx_inv))
        y0 = max(0, int(qw[:, 1].min() * sy_inv))
        x1 = min(th_w, int(math.ceil(qw[:, 0].max() * sx_inv)))
        y1 = min(th_h, int(math.ceil(qw[:, 1].max() * sy_inv)))
        if x1 > x0 + 2 and y1 > y0 + 2:
            sub_valid = valid[y0:y1, x0:x1]
            if sub_valid.mean() > 0.5:
                sub_diff = diff[y0:y1, x0:x1][sub_valid]
                if float(sub_diff.mean()) > 16.0:
                    mask[y0:y1, x0:x1] = 255

    if not np.any(mask):
        return False, [], pan_shift

    # Dilate to merge adjacent components & include FPN context margin
    pad = cfg.roi_pad_640
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * pad + 1, 2 * pad + 1))
    merged = cv2.dilate(mask, k_dil)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)

    raw_boxes = []
    sx = full_w / th_w
    sy = full_h / th_h
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        if area < 40:
            continue
        bx0 = int(x * sx)
        by0 = int(y * sy)
        bx1 = int(math.ceil((x + bw) * sx))
        by1 = int(math.ceil((y + bh) * sy))
        snapped = _align_box(bx0, by0, bx1, by1, full_w, full_h, cfg.roi_min_side, cfg.roi_buckets)
        if snapped is None:
            return True, [], pan_shift
        raw_boxes.append(snapped)

    if not raw_boxes:
        return False, [], pan_shift

    # Iteratively merge overlapping or nearly touching boxes if merged still fits a bucket
    boxes = list(raw_boxes)
    changed = True
    while changed and len(boxes) > 1:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
                ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
                overlap = (ix1 > ix0 - 24) and (iy1 > iy0 - 24)
                ux0, uy0 = min(a[0], b[0]), min(a[1], b[1])
                ux1, uy1 = max(a[2], b[2]), max(a[3], b[3])
                cand = _align_box(ux0, uy0, ux1, uy1, full_w, full_h, cfg.roi_min_side, cfg.roi_buckets)
                if cand is not None:
                    union_area = (cand[2] - cand[0]) * (cand[3] - cand[1])
                    sum_area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
                    if overlap or union_area <= sum_area * 1.10:
                        boxes[i] = cand
                        boxes.pop(j)
                        changed = True
                        break
            if changed:
                break

    total_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
    if total_area > cfg.roi_max_frac * full_w * full_h or len(boxes) > 2:
        return True, [], pan_shift
    return False, boxes, pan_shift


class AdaptiveFaceCache:
    """Homography-warped stationary face probability cache."""

    def __init__(self, cfg: OptConfig):
        self.cfg = cfg
        self.entries: list[dict] = []  # each: quad, center, scale, patch, probs, code, conf, hits, age

    def reset(self):
        self.entries = []

    def warp(self, H_full: np.ndarray | None):
        if H_full is None:
            self.entries = []
            return
        warped = []
        for e in self.entries:
            q = cv2.perspectiveTransform(e["quad"][None], H_full)[0]
            if not np.isfinite(q).all():
                continue
            area = cv2.contourArea(q)
            if area < 60:
                continue
            warped.append({
                **e,
                "quad": q,
                "center": q.mean(0),
                "scale": math.sqrt(area),
                "age": e["age"] + 1,
            })
        self.entries = warped

    def classify_with_cache(
        self,
        image: np.ndarray,
        tiles: list[dict],
        faces_net: InstrumentedFacesNet,
    ) -> tuple[int, int]:
        """Classify face tiles, reusing cache where verified. Returns (cached_count, infer_count)."""
        faces = [t for t in tiles if t["surface"] == "face" and t.get("quad") is not None]
        if not faces:
            self.entries = []
            return 0, 0

        crops = [v.rectify_48(image, t["quad"]) for t in faces]
        grays = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in crops]
        patches = [cv2.resize(g, (12, 12), interpolation=cv2.INTER_AREA) for g in grays]
        color_patches = [cv2.resize(c, (24, 24), interpolation=cv2.INTER_AREA) for c in crops]
        quads = [np.asarray(t["quad"], np.float32) for t in faces]
        centers = [q.mean(0) for q in quads]
        scales = [math.sqrt(max(1.0, cv2.contourArea(q))) for q in quads]

        cached_hits = {}
        used_entries = set()
        if self.cfg.face_cache and self.entries:
            for idx, t in enumerate(faces):
                if t["state"] != "clear" or t.get("border") or t["score"] < 0.60:
                    continue
                c, sc, cpatch = centers[idx], scales[idx], color_patches[idx]
                best_j, best_dist = None, self.cfg.cache_max_dist
                for j, e in enumerate(self.entries):
                    if j in used_entries:
                        continue
                    if e["age"] >= self.cfg.cache_ttl or e["hits"] < self.cfg.cache_min_hits:
                        continue
                    if e["conf"] < self.cfg.cache_min_conf or e["code"] is None:
                        continue
                    sr = sc / max(1.0, e["scale"])
                    if not (0.88 <= sr <= 1.14):
                        continue
                    d = float(np.linalg.norm(c - e["center"])) / max(sc, e["scale"], 1.0)
                    if d < best_dist:
                        best_dist, best_j = d, j
                if best_j is not None:
                    e = self.entries[best_j]
                    l1, ncc = _rot_invariant_patch_match(cpatch, e["cpatch"])
                    if l1 <= self.cfg.cache_patch_l1 and ncc >= self.cfg.cache_min_ncc:
                        cached_hits[idx] = e
                        used_entries.add(best_j)

        to_infer = [i for i in range(len(faces)) if i not in cached_hits]
        inferred_probs = {}
        if to_infer:
            infer_crops = [crops[i] for i in to_infer]
            if self.cfg.adaptive_rot:
                force_4rot = [
                    (faces[i]["state"] != "clear" or bool(faces[i].get("border")))
                    for i in to_infer
                ]
                probs_arr = faces_net.classify_adaptive(infer_crops, force_4rot)
            else:
                probs_arr = faces_net.classify_standard(infer_crops)
            for j, orig_i in enumerate(to_infer):
                inferred_probs[orig_i] = probs_arr[j]

        new_entries = []
        for idx, t in enumerate(faces):
            crop, gray, patch = crops[idx], grays[idx], patches[idx]
            if idx in cached_hits:
                e = cached_hits[idx]
                p = e["probs"]
                hits = e["hits"] + 1
                age = e["age"]
            else:
                p = inferred_probs[idx]
                # Check if matches previous entry's code to increment stable hits
                hits = 1
                age = 0
                if self.entries:
                    c, sc = centers[idx], scales[idx]
                    k_now = int(np.argmax(p))
                    code_now = CODES[k_now] if k_now != REJECT else None
                    for e in self.entries:
                        d = float(np.linalg.norm(c - e["center"])) / max(sc, e["scale"], 1.0)
                        if d < 0.35 and e["code"] == code_now and code_now is not None:
                            hits = e["hits"] + 1
                            break

            k = int(np.argmax(p))
            sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            area = cv2.contourArea(quads[idx])
            quality = min(1.0, math.sqrt(area / 640)) * math.sqrt(sharp / (sharp + 90))
            t.update(
                probs=p.tolist(),
                confidence=float(p[k]),
                code=None,
                quality=quality,
                patch=patch,
            )
            if t["state"] in ("clear", "uncertain"):
                if k != REJECT and p[k] >= (0.96 if t.get("border") else 0.88):
                    t.update(state="clear", code=CODES[k])
                else:
                    t["state"] = "uncertain"

            if t["state"] == "clear" and not t.get("border") and t["code"] is not None:
                new_entries.append({
                    "quad": quads[idx],
                    "center": centers[idx],
                    "scale": scales[idx],
                    "patch": patch,
                    "cpatch": color_patches[idx],
                    "probs": p,
                    "code": t["code"],
                    "conf": float(p[k]),
                    "hits": hits,
                    "age": age,
                })

        self.entries = new_entries
        return len(cached_hits), len(to_infer)


def run_optimized_stream(
    video_path: Path,
    weights_dir: Path,
    engine,
    cfg: OptConfig,
    *,
    stop: int | None = None,
    finder_backend=None,
    faces_backend=None,
):
    """Yield (row, call_stats, image) strictly causally, matching source.observations()."""
    directory = str(Path(regions.__file__).parent)
    sys.path.insert(0, directory)
    try:
        from brain.vision.tiles.observe import camera, thumbnail
        from brain.vision.tiles.tracking import Tracker
    finally:
        sys.path.remove(directory)

    faces_net = InstrumentedFacesNet(weights_dir / "faces_v24.onnx", cfg, load_net=faces_backend)
    finder_net = InstrumentedFinderNet(weights_dir / "finder_v24.onnx", faces_net, cfg, load_net=finder_backend)
    engine.vision.reader = finder_net
    engine.vision.v24 = True

    layout = regions.Regions()
    tracker = Tracker()
    face_cache = AdaptiveFaceCache(cfg)

    prev_thumb = None
    prev_items = []
    frames_since_full = 999
    prev_action_calls = 0
    prev_strip_calls = 0

    for i, image, ms in v._frames(video_path, stop):
        t0 = time.perf_counter()
        finder_net.reset_frame_stats()
        faces_net.reset_frame_stats()

        thumb = thumbnail(image)
        H_640 = camera(prev_thumb, thumb)
        full_h, full_w = image.shape[:2]
        bounds = (full_w, full_h)
        H_full = (
            _scale_homography(H_640, full_w, full_h, thumb.shape[1], thumb.shape[0])
            if H_640 is not None
            else None
        )

        # Decide full vs ROI vs adaptive skip for FinderV24
        mode = "full"
        rois = []
        if prev_thumb is None or H_full is None or not prev_items:
            items = finder_net.detect_full(image)
            frames_since_full = 0
        elif cfg.adaptive_skip and frames_since_full < cfg.skip_max_gap:
            # Check if scene is quiet enough to propagate quads via H_full for 1 frame
            th_h, th_w = thumb.shape[:2]
            probe = np.float32([[[th_w*0.5, th_h*0.5], [80, 60], [th_w-80, 60], [th_w-80, th_h-60], [80, th_h-60]]])
            pan = float(np.linalg.norm(cv2.perspectiveTransform(probe, H_640)[0] - probe[0], axis=1).max())
            can_skip = pan <= cfg.skip_pan_640
            if can_skip:
                warped = cv2.warpPerspective(prev_thumb, H_640, (th_w, th_h), flags=cv2.INTER_LINEAR)
                valid = cv2.warpPerspective(np.full((th_h, th_w), 255, np.uint8), H_640, (th_w, th_h), flags=cv2.INTER_NEAREST) > 250
                diff = np.abs(thumb.astype(np.int16) - warped.astype(np.int16)).max(axis=2)
                # Check upper 68% (table/river/melds — minimal 3D parallax!) for any solid motion/new tile
                k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                solid = cv2.morphologyEx(((diff > 22) & valid).astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
                table_frac = float((solid[: int(th_h * 0.68)] > 0).mean())
                hand_frac = float((solid[int(th_h * 0.68) :] > 0).mean())
                if table_frac > cfg.skip_table_diff_frac or hand_frac > cfg.skip_table_diff_frac * 2.5:
                    can_skip = False
                else:
                    # Also check every tracked tile footprint for disappearance/occlusion
                    sx_inv, sy_inv = th_w / full_w, th_h / full_h
                    for q_prev, _s, _b, _c in prev_items:
                        qw = cv2.perspectiveTransform(q_prev[None], H_full)[0]
                        cx, cy = qw.mean(0)
                        if not (0 <= cx < full_w and 0 <= cy < full_h):
                            continue
                        x0 = max(0, int(qw[:, 0].min() * sx_inv))
                        y0 = max(0, int(qw[:, 1].min() * sy_inv))
                        x1 = min(th_w, int(math.ceil(qw[:, 0].max() * sx_inv)))
                        y1 = min(th_h, int(math.ceil(qw[:, 1].max() * sy_inv)))
                        if x1 > x0 + 2 and y1 > y0 + 2:
                            sv = valid[y0:y1, x0:x1]
                            if sv.mean() > 0.5 and float(diff[y0:y1, x0:x1][sv].mean()) > cfg.skip_tile_diff:
                                can_skip = False
                                break
            if can_skip:
                mode = "skip"
                frames_since_full += 1
                items = []
                for q_prev, score, back, clear in prev_items:
                    qw = cv2.perspectiveTransform(q_prev[None], H_full)[0]
                    if np.isfinite(qw).all() and cv2.isContourConvex(qw) and cv2.contourArea(qw) >= 75:
                        cx, cy = qw.mean(0)
                        if 0 <= cx < full_w and 0 <= cy < full_h:
                            items.append((qw, score, back, clear))
            else:
                items = finder_net.detect_full(image)
                frames_since_full = 0
        elif not cfg.roi_mode or frames_since_full >= cfg.full_interval:
            items = finder_net.detect_full(image)
            frames_since_full = 0
        else:
            need_full, rois, _pan = _compute_motion_rois(
                prev_thumb, thumb, H_640, prev_items, H_full, (full_h, full_w), cfg
            )
            if need_full:
                items = finder_net.detect_full(image)
                frames_since_full = 0
            else:
                frames_since_full += 1
                # Propagate previous detections via homography
                prop_items = []
                for q_prev, score, back, clear in prev_items:
                    qw = cv2.perspectiveTransform(q_prev[None], H_full)[0]
                    if not np.isfinite(qw).all() or not cv2.isContourConvex(qw) or cv2.contourArea(qw) < 75:
                        continue
                    cx, cy = qw.mean(0)
                    if not (0 <= cx < full_w and 0 <= cy < full_h):
                        continue
                    # Drop propagated tiles whose center lies inside any ROI's inner region
                    in_roi = False
                    for x0, y0, x1, y1 in rois:
                        ix0 = x0 if x0 == 0 else x0 + 16
                        iy0 = y0 if y0 == 0 else y0 + 16
                        ix1 = x1 if x1 == full_w else x1 - 16
                        iy1 = y1 if y1 == full_h else y1 - 16
                        if ix0 <= cx <= ix1 and iy0 <= cy <= iy1:
                            in_roi = True
                            break
                    if not in_roi:
                        prop_items.append((qw, score, back, clear))

                if rois:
                    mode = "roi"
                    roi_items = []
                    for box in rois:
                        roi_items.extend(finder_net.detect_roi(image, box))
                    items = v.suppress(roi_items + prop_items)
                else:
                    mode = "skip"
                    items = prop_items

        prev_thumb = thumb
        prev_items = items

        tiles = _items_to_tiles(items, bounds)
        for t in tiles:
            t.pop("_raw", None)

        face_cache.warp(H_full)
        cached_cnt, infer_cnt = face_cache.classify_with_cache(image, tiles, faces_net)

        size = [full_w, full_h]
        for t, (p, xy) in zip(tiles, layout.describe(tiles, size), strict=True):
            t.update(prob=p.tolist(), xy=xy.tolist())
        obs_row = dict(
            frame=i,
            t_ms=ms,
            size=size,
            tiles=tiles,
            motion=None if H_640 is None else H_640.tolist(),
        )
        obs = tracker.step(obs_row)
        record = engine.step(i, image, obs)

        # Count action & strip calls executed during engine.step
        cur_action_calls = len(engine.vision.action.ms) if engine.vision.action is not None else 0
        cur_strip_calls = len(engine.vision.strip.ms) if engine.vision.strip is not None else 0
        d_action = cur_action_calls - prev_action_calls
        d_strip = cur_strip_calls - prev_strip_calls
        prev_action_calls, prev_strip_calls = cur_action_calls, cur_strip_calls

        elapsed = round((time.perf_counter() - t0) * 1000, 1)
        trace = engine.trace[i]
        actions = engine.vision.actions
        last = engine.table.plays[-1] if engine.table.plays else None
        result = {
            "i": i,
            "generatedAt": time.time_ns() // 1_000_000,
            "ms": elapsed,
            "board": record["view"],
            "best": record["discard"],
            "visible": trace["visible"],
            "detected": trace["detections"],
            "seen": engine.hand.opening_complete,
            "expected": engine.expected,
            "active": bool(engine.active_hand),
            "locked": engine.locked,
            "action": actions[-1] if actions and actions[-1]["frame"] == i else None,
            "call": engine.live_calls[-1]
            if engine.live_calls and engine.live_calls[-1]["frame"] == i
            else None,
            "last": [last.seat, last.code, last.confirmed, last.taken] if last else None,
            "healed": i in engine.hand.heals,
            "corrected": [p.seat for p in engine.packs if p.corrected == i],
        }
        call_stats = {
            "frame": i,
            "mode": mode,
            "rois": rois,
            "finder_shapes": list(finder_net.frame_shapes),
            "faces_batches": list(faces_net.frame_batches),
            "faces_cached": cached_cnt,
            "faces_inferred": infer_cnt,
            "faces_1rot": faces_net.frame_crops_1rot,
            "faces_4rot": faces_net.frame_crops_4rot,
            "action_calls": d_action,
            "strip_calls": d_strip,
            "mac_ms": elapsed,
        }
        yield result, call_stats, image

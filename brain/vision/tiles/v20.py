"""V20: Causal Probabilistic Multi-Hypothesis Tile State Estimator & Offline Smoother.

Desktop implementation. NumPy solves the small symmetric DLT system.
Consumes per-frame tracked observations (v182 observation.jsonl format), performs:
  1. Robust table-plane registration from trusted flat river/meld anchors
     (normalized DLT homography with RANSAC outlier rejection, collinearity &
     conditioning degeneracy checks, affine/similarity/translation fallback,
     and ID-less relocalization after sudden head turns).
  2. Bounded probabilistic multi-hypothesis beam search (default beam_width <= 8)
     handling occlusion, same-spot re-entry, tracker ID switches & ID-jump conflicts,
     temporary unread codes, code conflicts, mutual exclusion, finite-deck max-4
     tile conservation, and preservation of distinct same-code tiles.
  3. Consensus marginal-support item extraction so multi-candidate uncertainty is
     preserved rather than forced into premature reliable decisions.
  4. Independent offline bidirectional smoothing (`smooth(snapshots)`) that performs
     lineage backward smoothing and entity-level retrospective code resolution with
     explicit posterior evidence annotations without ever mutating causal snapshots.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import itertools
import json
import math
import random
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Domain Constants
# ---------------------------------------------------------------------------

VALID_CODES: tuple[str, ...] = tuple(
    f"{suit}{rank}" for suit in ("W", "B", "T") for rank in range(1, 10)
)
VALID_CODE_SET: frozenset[str] = frozenset(VALID_CODES)
CODE_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(VALID_CODES)}
NUM_CODES: int = len(VALID_CODES)

PLANAR_ZONES: frozenset[str] = frozenset(("river", "meld"))
PUBLIC_ZONES: frozenset[str] = frozenset(("river", "meld"))
VALID_SEATS: frozenset[int] = frozenset((0, 1, 2, 3))
MAX_COPIES_PER_CODE: int = 4
TOTAL_DECK_TILES: int = NUM_CODES * MAX_COPIES_PER_CODE  # 108

DEFAULT_BEAM_WIDTH: int = 8
DEFAULT_COMMIT_SUPPORT: float = 0.62
DEFAULT_COMMIT_CODE_PROB: float = 0.56
DEFAULT_TILE_SCALE: float = 24.0


# ---------------------------------------------------------------------------
# Basic Numeric & Parsing Helpers
# ---------------------------------------------------------------------------


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (min(val, hi))


def _parse_valid_code(code: Any) -> str | None:
    if isinstance(code, str) and code in VALID_CODE_SET:
        return code
    return None


def _parse_valid_seat(seat: Any) -> int | None:
    if isinstance(seat, int) and not isinstance(seat, bool) and seat in VALID_SEATS:
        return int(seat)
    return None


def _parse_obs_id(obs_id: Any) -> int | None:
    if isinstance(obs_id, int) and not isinstance(obs_id, bool):
        return int(obs_id)
    return None


def _parse_zone(zone: Any) -> str | None:
    if isinstance(zone, str) and zone:
        return zone
    return None


def _parse_quad(quad: Any) -> dict[str, Any] | None:
    """Validate and extract geometric summary of a 4-corner tile polygon."""
    if not isinstance(quad, (list, tuple)) or len(quad) != 4:
        return None
    pts: list[tuple[float, float]] = []
    for pt in quad:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        x, y = pt[0], pt[1]
        if not (_is_finite_number(x) and _is_finite_number(y)):
            return None
        pts.append((float(x), float(y)))

    # Shoelace area
    area2 = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        area2 += x1 * y2 - x2 * y1
    area = 0.5 * abs(area2)
    if area < 12.0:
        return None

    # Side lengths and convexity check
    sides: list[float] = []
    cross_signs: list[int] = []
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        x2, y2 = pts[(i + 2) % 4]
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x1, y2 - y1
        seg_len = math.hypot(dx1, dy1)
        if seg_len < 1.5:
            return None
        sides.append(seg_len)
        cross = dx1 * dy2 - dy1 * dx2
        if abs(cross) > 1e-6:
            cross_signs.append(1 if cross > 0 else -1)

    min_side = min(sides)
    max_side = max(sides)
    if max_side / max(min_side, 1e-6) > 5.0:
        return None

    convex = len(cross_signs) == 4 and (
        all(s > 0 for s in cross_signs) or all(s < 0 for s in cross_signs)
    )
    cx = 0.25 * sum(p[0] for p in pts)
    cy = 0.25 * sum(p[1] for p in pts)
    scale = math.sqrt(area)
    return {
        "cx": cx,
        "cy": cy,
        "area": area,
        "scale": scale,
        "convex": convex,
        "pts": pts,
    }


def _median(values: Sequence[float], default: float = 0.0) -> float:
    if not values:
        return default
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def _log_sum_exp(values: Sequence[float]) -> float:
    if not values:
        return float("-inf")
    m = max(values)
    if not math.isfinite(m):
        return m
    total = sum(math.exp(v - m) for v in values)
    return m + math.log(max(total, 1e-300))


def _softmax_log_scores(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    lse = _log_sum_exp(values)
    if not math.isfinite(lse):
        n = len(values)
        return [1.0 / n] * n
    probs = [math.exp(v - lse) for v in values]
    s = sum(probs)
    if s <= 0.0 or not math.isfinite(s):
        n = len(values)
        return [1.0 / n] * n
    return [p / s for p in probs]


def _calibrate_code_reliability(tile: dict[str, Any]) -> float:
    """Calibrate per-frame tile OCR reliability r in [0.0, 0.93].

    Face-down / back tiles yield 0.0 (never treated as readable face evidence).
    """
    surface = tile.get("surface")
    if isinstance(surface, str) and surface.lower() in ("back", "side", "dark"):
        return 0.0

    conf_raw = tile.get("confidence")
    if _is_finite_number(conf_raw):
        r = _clamp(float(conf_raw), 0.05, 0.99)
    else:
        r = 0.48

    state = tile.get("state")
    if isinstance(state, str):
        st = state.lower()
        if st in (
            "blur",
            "blurred",
            "occluded",
            "partial",
            "dark",
            "glare",
            "motion_blur",
        ):
            r *= 0.56
        elif st in ("weak", "uncertain", "low"):
            r *= 0.68

    if (
        tile.get("surface") in ("back", "dark", "side")
        or tile.get("inferred_link")
        or tile.get("event_uncertain")
        or tile.get("region_conflict")
        or tile.get("seat_pending")
        or tile.get("border")
    ):
        r *= 0.68

    score_raw = tile.get("score")
    if _is_finite_number(score_raw):
        sc = float(score_raw)
        if sc < 0.65:
            r *= _clamp(sc / 0.65, 0.42, 1.0)

    if bool(tile.get("inferred_link", False)):
        r *= 0.88

    return _clamp(r, 0.04, 0.93)


def _code_obs_log_likelihood_vec(
    code: str, reliability: float, weight: float = 1.0
) -> tuple[int, float, float]:
    """Return (code_idx, match_delta, mismatch_delta) for calibrated observation."""
    r = _clamp(reliability, 0.04, 0.95)
    w = _clamp(weight, 0.12, 1.0)
    idx = CODE_TO_IDX[code]
    match_ll = w * math.log(r)
    mismatch_ll = w * math.log((1.0 - r) / float(NUM_CODES - 1))
    return idx, match_ll, mismatch_ll


# ---------------------------------------------------------------------------
# Pure-Python 2D/3x3 Geometry, Linear Algebra & Robust Plane Estimation
# ---------------------------------------------------------------------------


def _mat3_identity() -> list[list[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _mat3_mul(
    A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]
) -> list[list[float]]:
    out = [[0.0, 0.0, 0.0] for _ in range(3)]
    for i in range(3):
        ai0, ai1, ai2 = A[i][0], A[i][1], A[i][2]
        for j in range(3):
            out[i][j] = ai0 * B[0][j] + ai1 * B[1][j] + ai2 * B[2][j]
    return out


def _mat3_det(H: Sequence[Sequence[float]]) -> float:
    return (
        H[0][0] * (H[1][1] * H[2][2] - H[1][2] * H[2][1])
        - H[0][1] * (H[1][0] * H[2][2] - H[1][2] * H[2][0])
        + H[0][2] * (H[1][0] * H[2][1] - H[1][1] * H[2][0])
    )


def _mat3_inv(H: Sequence[Sequence[float]]) -> list[list[float]] | None:
    det = _mat3_det(H)
    if not math.isfinite(det) or abs(det) < 1e-12:
        return None
    inv_d = 1.0 / det
    c00 = H[1][1] * H[2][2] - H[1][2] * H[2][1]
    c01 = H[0][2] * H[2][1] - H[0][1] * H[2][2]
    c02 = H[0][1] * H[1][2] - H[0][2] * H[1][1]
    c10 = H[1][2] * H[2][0] - H[1][0] * H[2][2]
    c11 = H[0][0] * H[2][2] - H[0][2] * H[2][0]
    c12 = H[0][2] * H[1][0] - H[0][0] * H[1][2]
    c20 = H[1][0] * H[2][1] - H[1][1] * H[2][0]
    c21 = H[0][1] * H[2][0] - H[0][0] * H[2][1]
    c22 = H[0][0] * H[1][1] - H[0][1] * H[1][0]
    return [
        [c00 * inv_d, c01 * inv_d, c02 * inv_d],
        [c10 * inv_d, c11 * inv_d, c12 * inv_d],
        [c20 * inv_d, c21 * inv_d, c22 * inv_d],
    ]


def _apply_h(
    H: Sequence[Sequence[float]], x: float, y: float
) -> tuple[float, float] | None:
    w = H[2][0] * x + H[2][1] * y + H[2][2]
    if not math.isfinite(w) or abs(w) < 1e-9:
        return None
    u = (H[0][0] * x + H[0][1] * y + H[0][2]) / w
    v = (H[1][0] * x + H[1][1] * y + H[1][2]) / w
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return (u, v)


def _solve_linear(
    A_in: Sequence[Sequence[float]], b_in: Sequence[float]
) -> list[float] | None:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b_in)
    A = [list(map(float, row)) for row in A_in]
    b = [float(v) for v in b_in]
    for col in range(n):
        pivot_row = col
        pivot_val = abs(A[col][col])
        for r in range(col + 1, n):
            v = abs(A[r][col])
            if v > pivot_val:
                pivot_val = v
                pivot_row = r
        if pivot_val < 1e-11 or not math.isfinite(pivot_val):
            return None
        if pivot_row != col:
            A[col], A[pivot_row] = A[pivot_row], A[col]
            b[col], b[pivot_row] = b[pivot_row], b[col]
        diag = A[col][col]
        for r in range(col + 1, n):
            factor = A[r][col] / diag
            if factor == 0.0:
                continue
            A[r][col] = 0.0
            for c in range(col + 1, n):
                A[r][c] -= factor * A[col][c]
            b[r] -= factor * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = b[r]
        for c in range(r + 1, n):
            s -= A[r][c] * x[c]
        diag = A[r][r]
        if abs(diag) < 1e-11:
            return None
        x[r] = s / diag
    return x


def _cov2d_spread(pts: Sequence[tuple[float, float]]) -> tuple[float, float, float]:
    """Return (sqrt_lambda1, sqrt_lambda2, aspect_ratio) of 2D point cloud."""
    n = len(pts)
    if n < 2:
        return 0.0, 0.0, 0.0
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    cxx = 0.0
    cyy = 0.0
    cxy = 0.0
    for x, y in pts:
        dx = x - mx
        dy = y - my
        cxx += dx * dx
        cyy += dy * dy
        cxy += dx * dy
    cxx /= n
    cyy /= n
    cxy /= n
    tr = cxx + cyy
    disc = math.sqrt(max(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy))
    l1 = max(0.0, 0.5 * (tr + disc))
    l2 = max(0.0, 0.5 * (tr - disc))
    s1 = math.sqrt(l1)
    s2 = math.sqrt(l2)
    ratio = s2 / s1 if s1 > 1e-9 else 0.0
    return s1, s2, ratio


def _check_general_position_homography(
    pts: Sequence[tuple[float, float]], ref_scale: float
) -> tuple[bool, float, str | None]:
    """Verify point set is non-collinear and in general position for 8-DOF homography.

    Catches both global collinearity and the classic 3-collinear + 1-off-line
    projective degeneracy via leave-one-out spread testing.
    """
    n = len(pts)
    s1, _, ratio = _cov2d_spread(pts)
    if n < 4:
        return False, ratio, "insufficient_anchors"
    if s1 < 1.25 * ref_scale:
        return False, ratio, "clustered_anchors"
    if ratio < 0.16:
        return False, ratio, "collinear_anchors"

    if n <= 12:
        for skip in range(n):
            sub = [pts[i] for i in range(n) if i != skip]
            _, _, sub_ratio = _cov2d_spread(sub)
            if sub_ratio < 0.09:
                return False, ratio, "degenerate_homography_config"
    else:
        # Remove the single point farthest from the principal axis and re-check.
        mx = sum(p[0] for p in pts) / n
        my = sum(p[1] for p in pts) / n
        cxx = sum((p[0] - mx) ** 2 for p in pts)
        cyy = sum((p[1] - my) ** 2 for p in pts)
        cxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
        angle = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
        nx, ny = -math.sin(angle), math.cos(angle)
        farthest_idx = max(
            range(n), key=lambda i: abs((pts[i][0] - mx) * nx + (pts[i][1] - my) * ny)
        )
        sub = [pts[i] for i in range(n) if i != farthest_idx]
        _, _, sub_ratio = _cov2d_spread(sub)
        if sub_ratio < 0.09:
            return False, ratio, "degenerate_homography_config"

    return True, ratio, None


def _quad_sample_non_degenerate(
    pts: Sequence[tuple[float, float]], ref_scale: float
) -> bool:
    """Fast check that no 3 of 4 sampled points are nearly collinear."""
    min_alt = 0.35 * ref_scale
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        x3, y3 = pts[k]
        area2 = abs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1))
        base = max(
            math.hypot(x2 - x1, y2 - y1),
            math.hypot(x3 - x1, y3 - y1),
            math.hypot(x3 - x2, y3 - y2),
            1e-6,
        )
        if area2 / base < min_alt:
            return False
    return True


def _normalize_points_2d(
    pts: Sequence[tuple[float, float]], weights: Sequence[float]
) -> tuple[list[tuple[float, float]], list[list[float]], list[list[float]]] | None:
    wsum = sum(weights)
    if wsum <= 1e-12:
        return None
    mx = sum(w * p[0] for p, w in zip(pts, weights)) / wsum
    my = sum(w * p[1] for p, w in zip(pts, weights)) / wsum
    mean_dist = (
        sum(w * math.hypot(p[0] - mx, p[1] - my) for p, w in zip(pts, weights)) / wsum
    )
    if mean_dist < 1e-6 or not math.isfinite(mean_dist):
        return None
    s = math.sqrt(2.0) / mean_dist
    T = [[s, 0.0, -s * mx], [0.0, s, -s * my], [0.0, 0.0, 1.0]]
    Tinv = [[1.0 / s, 0.0, mx], [0.0, 1.0 / s, my], [0.0, 0.0, 1.0]]
    norm_pts = [(s * (p[0] - mx), s * (p[1] - my)) for p in pts]
    return norm_pts, T, Tinv


def _fit_homography_dlt(
    src_pts: Sequence[tuple[float, float]],
    dst_pts: Sequence[tuple[float, float]],
    weights: Sequence[float] | None = None,
) -> list[list[float]] | None:
    n = len(src_pts)
    if n < 4 or len(dst_pts) != n:
        return None
    w = [1.0] * n if weights is None else [max(1e-6, float(v)) for v in weights]
    ns = _normalize_points_2d(src_pts, w)
    nd = _normalize_points_2d(dst_pts, w)
    if ns is None or nd is None:
        return None
    s_norm, Ts, _ = ns
    d_norm, _, Td_inv = nd

    G = [[0.0] * 9 for _ in range(9)]
    for (x, y), (u, v), wi in zip(s_norm, d_norm, w):
        r1 = (-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u)
        r2 = (0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v)
        for row in (r1, r2):
            for i in range(9):
                ri = row[i]
                if ri == 0.0:
                    continue
                wri = wi * ri
                for j in range(i, 9):
                    rj = row[j]
                    if rj != 0.0:
                        G[i][j] += wri * rj
    for i in range(9):
        for j in range(i):
            G[i][j] = G[j][i]

    try:
        eig, axes = np.linalg.eigh(G)
    except np.linalg.LinAlgError:
        return None
    vec = axes[:, 0].tolist()
    l2nd, lmax = eig[1], eig[-1]
    if lmax <= 1e-12:
        return None
    # If the 2nd smallest eigenvalue is also near zero, DLT nullspace has dim >= 2 (degenerate).
    if l2nd / lmax < 1e-7:
        return None

    Hn = [
        [vec[0], vec[1], vec[2]],
        [vec[3], vec[4], vec[5]],
        [vec[6], vec[7], vec[8]],
    ]
    H = _mat3_mul(_mat3_mul(Td_inv, Hn), Ts)
    scale_ref = (
        H[2][2]
        if abs(H[2][2]) > 1e-9
        else math.sqrt(sum(v * v for row in H for v in row))
    )
    if scale_ref == 0.0 or not math.isfinite(scale_ref):
        return None
    H = [[v / scale_ref for v in row] for row in H]
    return H


def _check_homography_valid(
    H: Sequence[Sequence[float]],
    src_pts: Sequence[tuple[float, float]],
) -> tuple[list[list[float]] | None, bool]:
    """Check cheirality, Jacobian scale, orientation, and anisotropy across anchors."""
    if abs(_mat3_det(H)) < 1e-12:
        return None, False
    cx = sum(p[0] for p in src_pts) / max(len(src_pts), 1)
    cy = sum(p[1] for p in src_pts) / max(len(src_pts), 1)
    wc = H[2][0] * cx + H[2][1] * cy + H[2][2]
    if abs(wc) < 1e-9 or not math.isfinite(wc):
        return None, False
    Hm = [[-v for v in row] for row in H] if wc < 0.0 else [list(row) for row in H]
    wc = abs(wc)

    # Test all anchor points plus expanded bounding box corners of the anchor cloud
    xs = [p[0] for p in src_pts]
    ys = [p[1] for p in src_pts]
    test_pts = list(src_pts)
    if len(src_pts) >= 4:
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        mx = 0.1 * (x1 - x0)
        my = 0.1 * (y1 - y0)
        test_pts.extend(
            [
                (x0 - mx, y0 - my),
                (x1 + mx, y0 - my),
                (x1 + mx, y1 + my),
                (x0 - mx, y1 + my),
            ]
        )

    for idx, (x, y) in enumerate(test_pts):
        w = Hm[2][0] * x + Hm[2][1] * y + Hm[2][2]
        if not math.isfinite(w) or w <= 0.15 * wc:
            return None, False
        u = (Hm[0][0] * x + Hm[0][1] * y + Hm[0][2]) / w
        v = (Hm[1][0] * x + Hm[1][1] * y + Hm[1][2]) / w
        j00 = (Hm[0][0] - u * Hm[2][0]) / w
        j01 = (Hm[0][1] - u * Hm[2][1]) / w
        j10 = (Hm[1][0] - v * Hm[2][0]) / w
        j11 = (Hm[1][1] - v * Hm[2][1]) / w
        det_j = j00 * j11 - j01 * j10
        if idx < len(src_pts):
            if not (0.14 <= det_j <= 7.0):
                return None, False
            frob2 = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
            disc = math.sqrt(max(0.0, frob2 * frob2 - 4.0 * det_j * det_j))
            s_max = math.sqrt(0.5 * (frob2 + disc))
            s_min = math.sqrt(max(1e-12, 0.5 * (frob2 - disc)))
            if s_max / s_min > 4.2:
                return None, False
        else:
            if det_j <= 0.04 or det_j > 16.0:
                return None, False

    return Hm, True


def _fit_affine(
    src_pts: Sequence[tuple[float, float]],
    dst_pts: Sequence[tuple[float, float]],
    weights: Sequence[float] | None = None,
) -> list[list[float]] | None:
    n = len(src_pts)
    if n < 3 or len(dst_pts) != n:
        return None
    w = [1.0] * n if weights is None else [max(1e-6, float(v)) for v in weights]
    M = [[0.0] * 3 for _ in range(3)]
    bu = [0.0] * 3
    bv = [0.0] * 3
    for (x, y), (u, v), wi in zip(src_pts, dst_pts, w):
        vec = (x, y, 1.0)
        for i in range(3):
            wvi = wi * vec[i]
            bu[i] += wvi * u
            bv[i] += wvi * v
            for j in range(3):
                M[i][j] += wvi * vec[j]
    au = _solve_linear(M, bu)
    av = _solve_linear(M, bv)
    if au is None or av is None:
        return None
    det_a = au[0] * av[1] - au[1] * av[0]
    if not (0.16 <= det_a <= 6.2):
        return None
    frob2 = au[0] ** 2 + au[1] ** 2 + av[0] ** 2 + av[1] ** 2
    disc = math.sqrt(max(0.0, frob2 * frob2 - 4.0 * det_a * det_a))
    s_max = math.sqrt(0.5 * (frob2 + disc))
    s_min = math.sqrt(max(1e-12, 0.5 * (frob2 - disc)))
    if s_max / s_min > 3.2:
        return None
    return [
        [au[0], au[1], au[2]],
        [av[0], av[1], av[2]],
        [0.0, 0.0, 1.0],
    ]


def _fit_similarity(
    src_pts: Sequence[tuple[float, float]],
    dst_pts: Sequence[tuple[float, float]],
    weights: Sequence[float] | None = None,
    min_spread: float = 12.0,
    max_abs_rot_rad: float | None = None,
) -> list[list[float]] | None:
    n = len(src_pts)
    if n < 2 or len(dst_pts) != n:
        return None
    w = [1.0] * n if weights is None else [max(1e-6, float(v)) for v in weights]
    wsum = sum(w)
    if wsum <= 1e-12:
        return None
    sx = sum(wi * p[0] for p, wi in zip(src_pts, w)) / wsum
    sy = sum(wi * p[1] for p, wi in zip(src_pts, w)) / wsum
    dx = sum(wi * p[0] for p, wi in zip(dst_pts, w)) / wsum
    dy = sum(wi * p[1] for p, wi in zip(dst_pts, w)) / wsum

    s_xx = 0.0
    a_num = 0.0
    b_num = 0.0
    for (x, y), (u, v), wi in zip(src_pts, dst_pts, w):
        tx, ty = x - sx, y - sy
        tu, tv = u - dx, v - dy
        s_xx += wi * (tx * tx + ty * ty)
        a_num += wi * (tx * tu + ty * tv)
        b_num += wi * (tx * tv - ty * tu)

    if s_xx / wsum < (0.5 * min_spread) ** 2:
        return None
    a = a_num / s_xx
    b = b_num / s_xx
    scale = math.hypot(a, b)
    if not (0.35 <= scale <= 2.8):
        return None
    if max_abs_rot_rad is not None:
        rot = abs(math.atan2(b, a))
        if rot > max_abs_rot_rad:
            return None
    tx_val = dx - (a * sx - b * sy)
    ty_val = dy - (b * sx + a * sy)
    return [
        [a, -b, tx_val],
        [b, a, ty_val],
        [0.0, 0.0, 1.0],
    ]


def _fit_translation(
    src_pts: Sequence[tuple[float, float]],
    dst_pts: Sequence[tuple[float, float]],
    linear_part: Sequence[Sequence[float]] | None = None,
) -> list[list[float]] | None:
    if not src_pts or len(src_pts) != len(dst_pts):
        return None
    if linear_part is not None:
        a00, a01 = linear_part[0][0], linear_part[0][1]
        a10, a11 = linear_part[1][0], linear_part[1][1]
    else:
        a00, a01, a10, a11 = 1.0, 0.0, 0.0, 1.0
    dxs = [u - (a00 * x + a01 * y) for (x, y), (u, v) in zip(src_pts, dst_pts)]
    dys = [v - (a10 * x + a11 * y) for (x, y), (u, v) in zip(src_pts, dst_pts)]
    tx = _median(dxs)
    ty = _median(dys)
    return [
        [a00, a01, tx],
        [a10, a11, ty],
        [0.0, 0.0, 1.0],
    ]


# ---------------------------------------------------------------------------
# Table Plane Registration (Flat river/meld Anchors Only)
# ---------------------------------------------------------------------------


@dataclass
class _PlanarCandidate:
    cand_idx: int
    obs_id: int | None
    zone: str
    seat: int | None
    code: str | None
    code_reliability: float
    cx: float
    cy: float
    scale: float
    zone_score: float


@dataclass
class _PlaneAnchor:
    anchor_id: int
    table_x: float
    table_y: float
    table_scale: float
    zone: str
    seat: int | None
    obs_ids: set[int] = field(default_factory=set)
    code_weights: dict[str, float] = field(default_factory=dict)
    support: int = 1
    last_frame: int = 0

    def dominant_code(self) -> str | None:
        if not self.code_weights:
            return None
        best_c = max(
            sorted(self.code_weights.keys()), key=lambda c: self.code_weights[c]
        )
        total = sum(self.code_weights.values())
        if total <= 0.0:
            return None
        if (
            self.code_weights[best_c] / total >= 0.55
            and self.code_weights[best_c] >= 0.45
        ):
            return best_c
        return None


class _TablePlaneRegisterer:
    """Maintains canonical table-plane landmarks and estimates image->table transforms."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.reference_frame: int | None = None
        self.ref_tile_scale: float = DEFAULT_TILE_SCALE
        self.anchors: dict[int, _PlaneAnchor] = {}
        self.next_anchor_id: int = 1
        self.last_valid_matrix: list[list[float]] | None = None
        self.last_valid_model: str = "none"

    def _extract_planar_candidates(
        self, raw_tiles: Sequence[dict[str, Any]]
    ) -> tuple[list[_PlanarCandidate], int]:
        candidates: list[_PlanarCandidate] = []
        rejected_non_planar = 0
        for tile in raw_tiles:
            if not isinstance(tile, dict):
                rejected_non_planar += 1
                continue
            zone = _parse_zone(tile.get("zone"))
            if zone not in PLANAR_ZONES:
                rejected_non_planar += 1
                continue
            if (
                tile.get("surface") in ("back", "dark", "side")
                or tile.get("inferred_link")
                or tile.get("event_uncertain")
                or tile.get("region_conflict")
                or tile.get("seat_pending")
                or tile.get("border")
            ):
                rejected_non_planar += 1
                continue
            status = tile.get("status")
            if isinstance(status, str) and status.lower() in (
                "lost",
                "missing",
                "deleted",
                "predicted",
            ):
                rejected_non_planar += 1
                continue
            state = tile.get("state")
            if isinstance(state, str) and state.lower() == "moving":
                rejected_non_planar += 1
                continue
            zscore_raw = tile.get("zone_score")
            zscore = float(zscore_raw) if _is_finite_number(zscore_raw) else 0.85
            if zscore < 0.55:
                rejected_non_planar += 1
                continue
            quad = _parse_quad(tile.get("quad"))
            if quad is None or not quad["convex"]:
                rejected_non_planar += 1
                continue

            code = _parse_valid_code(tile.get("code"))
            rel = _calibrate_code_reliability(tile) if code is not None else 0.0
            if rel <= 0.0:
                code = None
            candidates.append(
                _PlanarCandidate(
                    cand_idx=len(candidates),
                    obs_id=_parse_obs_id(tile.get("id")),
                    zone=zone,
                    seat=_parse_valid_seat(tile.get("seat")),
                    code=code,
                    code_reliability=rel,
                    cx=quad["cx"],
                    cy=quad["cy"],
                    scale=quad["scale"],
                    zone_score=zscore,
                )
            )
        return candidates, rejected_non_planar

    def _build_direct_corrs(
        self, candidates: Sequence[_PlanarCandidate]
    ) -> list[tuple[int, int, float, str]]:
        """Direct tracker-ID correspondences between current planar tiles and table anchors."""
        corrs: list[tuple[int, int, float, str]] = []
        anchor_ids_sorted = sorted(self.anchors.keys())
        for c in candidates:
            if c.obs_id is None:
                continue
            for aid in anchor_ids_sorted:
                anc = self.anchors[aid]
                if c.obs_id not in anc.obs_ids:
                    continue
                w = 1.0
                if c.zone != anc.zone:
                    w *= 0.65
                if c.seat is not None and anc.seat is not None and c.seat != anc.seat:
                    w *= 0.55
                dom = anc.dominant_code()
                if (
                    c.code is not None
                    and dom is not None
                    and c.code != dom
                    and c.code_reliability >= 0.70
                ):
                    w *= 0.45
                corrs.append((c.cand_idx, aid, w, "id"))
        return corrs

    def _build_reloc_corrs(
        self, candidates: Sequence[_PlanarCandidate]
    ) -> list[tuple[int, int, float, str]]:
        """Appearance + zone/seat correspondences for ID-less relocalization after head turns."""
        corrs: list[tuple[int, int, float, str]] = []
        anchor_ids_sorted = sorted(self.anchors.keys())
        for c in candidates:
            for aid in anchor_ids_sorted:
                anc = self.anchors[aid]
                if c.zone != anc.zone and c.zone_score >= 0.75:
                    continue
                if c.seat is not None and anc.seat is not None and c.seat != anc.seat:
                    continue
                dom = anc.dominant_code()
                if c.code is not None and dom is not None:
                    if c.code != dom:
                        continue
                    w = 0.95
                    src = "code_seat"
                else:
                    w = 0.45
                    src = "constellation"
                corrs.append((c.cand_idx, aid, w, src))
        return corrs

    def _evaluate_model_1to1(
        self,
        H: Sequence[Sequence[float]],
        candidates: Sequence[_PlanarCandidate],
        corrs: Sequence[tuple[int, int, float, str]],
        thresh: float,
    ) -> tuple[list[tuple[int, int, float, float, str]], float]:
        """Compute optimal greedy 1-to-1 inliers for H on candidate correspondences."""
        scored: list[tuple[float, int, int, float, str]] = []
        for cidx, aid, w, src in corrs:
            c = candidates[cidx]
            anc = self.anchors[aid]
            proj = _apply_h(H, c.cx, c.cy)
            if proj is None:
                continue
            err = math.hypot(proj[0] - anc.table_x, proj[1] - anc.table_y)
            if err <= thresh:
                # Prefer direct ID / code matches slightly when distances tie
                rank_key = err - 0.8 * w
                scored.append((rank_key, cidx, aid, err, src))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        used_c: set[int] = set()
        used_a: set[int] = set()
        inliers: list[tuple[int, int, float, float, str]] = []
        msac_gain = 0.0
        t2 = thresh * thresh
        for _, cidx, aid, err, src in scored:
            if cidx in used_c or aid in used_a:
                continue
            used_c.add(cidx)
            used_a.add(aid)
            w = 1.0 if src == "id" else (0.95 if src == "code_seat" else 0.55)
            inliers.append((cidx, aid, err, w, src))
            msac_gain += w * (t2 - err * err)
        return inliers, msac_gain

    def _expand_inliers_from_table(
        self,
        H: Sequence[Sequence[float]],
        candidates: Sequence[_PlanarCandidate],
        thresh: float,
    ) -> list[tuple[int, int, float, float, str]]:
        """Project all planar candidates through H and match 1-to-1 to compatible anchors."""
        anchor_ids_sorted = sorted(self.anchors.keys())
        scored: list[tuple[float, int, int, float, float, str]] = []
        for c in candidates:
            proj = _apply_h(H, c.cx, c.cy)
            if proj is None:
                continue
            for aid in anchor_ids_sorted:
                anc = self.anchors[aid]
                err = math.hypot(proj[0] - anc.table_x, proj[1] - anc.table_y)
                if err > thresh:
                    continue
                if c.seat is not None and anc.seat is not None and c.seat != anc.seat:
                    continue
                dom = anc.dominant_code()
                if (
                    c.code is not None
                    and dom is not None
                    and c.code != dom
                    and c.code_reliability >= 0.80
                ):
                    continue
                is_id = c.obs_id is not None and c.obs_id in anc.obs_ids
                src = (
                    "id"
                    if is_id
                    else (
                        "code_seat"
                        if (c.code is not None and c.code == dom)
                        else "spatial"
                    )
                )
                w = 1.0 if is_id else (0.95 if src == "code_seat" else 0.70)
                scored.append((err - 0.5 * w, c.cand_idx, aid, err, w, src))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        used_c: set[int] = set()
        used_a: set[int] = set()
        inliers: list[tuple[int, int, float, float, str]] = []
        for _, cidx, aid, err, w, src in scored:
            if cidx in used_c or aid in used_a:
                continue
            used_c.add(cidx)
            used_a.add(aid)
            inliers.append((cidx, aid, err, w, src))
        return inliers

    def _fit_irls_homography(
        self,
        inliers: Sequence[tuple[int, int, float, float, str]],
        candidates: Sequence[_PlanarCandidate],
        thresh: float,
    ) -> tuple[list[list[float]], float, float] | None:
        if len(inliers) < 4:
            return None
        src_pts = [
            (candidates[cidx].cx, candidates[cidx].cy) for cidx, _, _, _, _ in inliers
        ]
        dst_pts = [
            (self.anchors[aid].table_x, self.anchors[aid].table_y)
            for _, aid, _, _, _ in inliers
        ]
        ok_dst, ratio_dst, _ = _check_general_position_homography(
            dst_pts, self.ref_tile_scale
        )
        ok_src, ratio_src, _ = _check_general_position_homography(
            src_pts, self.ref_tile_scale
        )
        if not (ok_dst and ok_src):
            return None
        base_w = [w for _, _, _, w, _ in inliers]
        H = _fit_homography_dlt(src_pts, dst_pts, base_w)
        if H is None:
            return None
        Hm, valid = _check_homography_valid(H, src_pts)
        if not valid or Hm is None:
            return None
        # Two Huber IRLS refinement steps
        delta = max(2.0, 0.35 * thresh)
        cur_H = Hm
        for _ in range(2):
            irls_w: list[float] = []
            for (sx, sy), (dx, dy), bw in zip(src_pts, dst_pts, base_w):
                p = _apply_h(cur_H, sx, sy)
                if p is None:
                    irls_w.append(0.1 * bw)
                else:
                    e = math.hypot(p[0] - dx, p[1] - dy)
                    hw = 1.0 if e <= delta else (delta / max(e, 1e-6))
                    irls_w.append(bw * hw)
            H_next = _fit_homography_dlt(src_pts, dst_pts, irls_w)
            if H_next is None:
                break
            H_next_v, ok_v = _check_homography_valid(H_next, src_pts)
            if not ok_v or H_next_v is None:
                break
            cur_H = H_next_v
        errs = []
        for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
            p = _apply_h(cur_H, sx, sy)
            if p is None:
                return None
            errs.append(math.hypot(p[0] - dx, p[1] - dy))
        rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
        return cur_H, rmse, min(ratio_dst, ratio_src)

    def _try_fast_direct(
        self,
        candidates: Sequence[_PlanarCandidate],
        direct_corrs: Sequence[tuple[int, int, float, str]],
        thresh: float,
    ) -> dict[str, Any] | None:
        """Fast path when all direct-ID correspondences already agree tightly without outliers."""
        # Deduplicate 1-to-1 direct corrs
        by_c: dict[int, list[tuple[int, int, float, str]]] = {}
        by_a: dict[int, int] = {}
        for item in direct_corrs:
            by_c.setdefault(item[0], []).append(item)
            by_a[item[1]] = by_a.get(item[1], 0) + 1
        clean_corrs = [
            lst[0]
            for lst in by_c.values()
            if len(lst) == 1 and by_a.get(lst[0][1], 0) == 1
        ]
        if len(clean_corrs) < 4:
            return None
        inlier_seed = [(cidx, aid, 0.0, w, src) for cidx, aid, w, src in clean_corrs]
        fit = self._fit_irls_homography(inlier_seed, candidates, thresh)
        if fit is None:
            return None
        H, rmse, cond = fit
        tight = 0.35 * self.ref_tile_scale
        max_err = 0.0
        final_inliers: list[tuple[int, int, float, float, str]] = []
        for cidx, aid, w, src in clean_corrs:
            c = candidates[cidx]
            anc = self.anchors[aid]
            p = _apply_h(H, c.cx, c.cy)
            if p is None:
                return None
            e = math.hypot(p[0] - anc.table_x, p[1] - anc.table_y)
            if e > tight:
                return None
            max_err = max(max_err, e)
            final_inliers.append((cidx, aid, e, w, src))
        return {
            "model": "homography",
            "matrix": H,
            "inliers": final_inliers,
            "rmse": rmse,
            "cond": cond,
            "fallback_reason": None,
            "relocalized": False,
        }

    def _ransac_search(
        self,
        candidates: Sequence[_PlanarCandidate],
        corrs: Sequence[tuple[int, int, float, str]],
        thresh: float,
        frame_seed: int,
        allow_translation: bool,
        relocalizing: bool,
    ) -> dict[str, Any] | None:
        """Run deterministic MSAC across homography, affine, similarity, and translation."""
        if not corrs:
            return None
        rng = random.Random(
            (frame_seed * 1315423911 + len(corrs) * 2654435761) & 0xFFFFFFFF
        )
        n_corrs = len(corrs)

        # ---- 1) 2-point Similarity MSAC (robust to large rotation/pan & collinearity) ----
        best_sim: (
            tuple[float, list[list[float]], list[tuple[int, int, float, float, str]]]
            | None
        ) = None
        coarse_thresh = thresh * 1.45 if relocalizing else thresh * 1.15
        sim_pairs: list[tuple[int, int]] = []
        if n_corrs <= 20:
            for i in range(n_corrs - 1):
                for j in range(i + 1, n_corrs):
                    sim_pairs.append((i, j))
        else:
            # Top-weighted subset plus deterministic random pairs
            top_idx = sorted(range(n_corrs), key=lambda k: (-corrs[k][2], k))[:16]
            for i in range(len(top_idx) - 1):
                for j in range(i + 1, len(top_idx)):
                    sim_pairs.append((top_idx[i], top_idx[j]))
            for _ in range(120):
                i, j = rng.sample(range(n_corrs), 2)
                sim_pairs.append((i, j))

        max_rot = math.radians(105.0) if relocalizing else math.radians(125.0)
        for i, j in sim_pairs:
            ci, ai, _, _ = corrs[i]
            cj, aj, _, _ = corrs[j]
            if ci == cj or ai == aj:
                continue
            cand_i, cand_j = candidates[ci], candidates[cj]
            anc_i, anc_j = self.anchors[ai], self.anchors[aj]
            d_dst = math.hypot(
                anc_i.table_x - anc_j.table_x, anc_i.table_y - anc_j.table_y
            )
            if d_dst < 1.05 * self.ref_tile_scale:
                continue
            d_src = math.hypot(cand_i.cx - cand_j.cx, cand_i.cy - cand_j.cy)
            if d_src < 1e-3:
                continue
            pair_scale = d_dst / d_src
            if not (0.38 <= pair_scale <= 2.65):
                continue
            # Local tile scale consistency filter (rejects gross scale mismatches fast)
            tile_scale_i = anc_i.table_scale / max(cand_i.scale, 1e-3)
            tile_scale_j = anc_j.table_scale / max(cand_j.scale, 1e-3)
            expected_scale = 0.5 * (tile_scale_i + tile_scale_j)
            if not (0.50 * expected_scale <= pair_scale <= 2.0 * expected_scale):
                continue

            H_s = _fit_similarity(
                [(cand_i.cx, cand_i.cy), (cand_j.cx, cand_j.cy)],
                [(anc_i.table_x, anc_i.table_y), (anc_j.table_x, anc_j.table_y)],
                min_spread=0.8 * self.ref_tile_scale,
                max_abs_rot_rad=max_rot,
            )
            if H_s is None:
                continue
            inliers, gain = self._evaluate_model_1to1(
                H_s, candidates, corrs, coarse_thresh
            )
            if len(inliers) < 2:
                continue
            if best_sim is None or gain > best_sim[0]:
                best_sim = (gain, H_s, inliers)

        # ---- 2) 4-point Homography MSAC (handles strong perspective warps + outliers) ----
        best_hom: (
            tuple[float, list[list[float]], list[tuple[int, int, float, float, str]]]
            | None
        ) = None
        if n_corrs >= 4:
            quad_samples: list[tuple[int, int, int, int]] = []
            if n_corrs <= 9:
                quad_samples = list(itertools.combinations(range(n_corrs), 4))
            else:
                top_idx = sorted(range(n_corrs), key=lambda k: (-corrs[k][2], k))[
                    : min(14, n_corrs)
                ]
                for _ in range(130):
                    samp = tuple(sorted(rng.sample(top_idx, 4)))
                    quad_samples.append(samp)
                if len(top_idx) < n_corrs:
                    for _ in range(50):
                        samp = tuple(sorted(rng.sample(range(n_corrs), 4)))
                        quad_samples.append(samp)
                quad_samples = list(dict.fromkeys(quad_samples))

            for q in quad_samples:
                c_ids = [corrs[k][0] for k in q]
                a_ids = [corrs[k][1] for k in q]
                if len(set(c_ids)) < 4 or len(set(a_ids)) < 4:
                    continue
                s_pts = [(candidates[ci].cx, candidates[ci].cy) for ci in c_ids]
                d_pts = [
                    (self.anchors[ai].table_x, self.anchors[ai].table_y) for ai in a_ids
                ]
                if not (
                    _quad_sample_non_degenerate(s_pts, self.ref_tile_scale)
                    and _quad_sample_non_degenerate(d_pts, self.ref_tile_scale)
                ):
                    continue
                H_q = _fit_homography_dlt(s_pts, d_pts)
                if H_q is None:
                    continue
                H_qv, ok = _check_homography_valid(H_q, s_pts)
                if not ok or H_qv is None:
                    continue
                inliers, gain = self._evaluate_model_1to1(
                    H_qv, candidates, corrs, thresh
                )
                if len(inliers) < 4:
                    continue
                if best_hom is None or gain > best_hom[0]:
                    best_hom = (gain, H_qv, inliers)

        # ---- 3) 3-point Affine MSAC (for 3 non-collinear anchors or 3-collinear+1) ----
        best_aff: (
            tuple[float, list[list[float]], list[tuple[int, int, float, float, str]]]
            | None
        ) = None
        if n_corrs >= 3:
            tri_samples: list[tuple[int, int, int]] = []
            if n_corrs <= 9:
                tri_samples = list(itertools.combinations(range(n_corrs), 3))
            else:
                top_idx = sorted(range(n_corrs), key=lambda k: (-corrs[k][2], k))[
                    : min(14, n_corrs)
                ]
                for _ in range(90):
                    tri_samples.append(tuple(sorted(rng.sample(top_idx, 3))))
                tri_samples = list(dict.fromkeys(tri_samples))
            for tri in tri_samples:
                c_ids = [corrs[k][0] for k in tri]
                a_ids = [corrs[k][1] for k in tri]
                if len(set(c_ids)) < 3 or len(set(a_ids)) < 3:
                    continue
                s_pts = [(candidates[ci].cx, candidates[ci].cy) for ci in c_ids]
                d_pts = [
                    (self.anchors[ai].table_x, self.anchors[ai].table_y) for ai in a_ids
                ]
                _, _, rs = _cov2d_spread(s_pts)
                _, _, rd = _cov2d_spread(d_pts)
                if rs < 0.12 or rd < 0.12:
                    continue
                H_a = _fit_affine(s_pts, d_pts)
                if H_a is None:
                    continue
                inliers, gain = self._evaluate_model_1to1(
                    H_a, candidates, corrs, thresh
                )
                if len(inliers) < 3:
                    continue
                if best_aff is None or gain > best_aff[0]:
                    best_aff = (gain, H_a, inliers)

        # ---- 4) Refine candidate models using expanded table inliers ----
        refined_candidates: list[dict[str, Any]] = []
        degeneracy_note: str | None = None

        # Seed homography refinement from either best_hom or best_sim (e.g. after relocalization)
        hom_seeds: list[list[tuple[int, int, float, float, str]]] = []
        if best_hom is not None:
            hom_seeds.append(
                self._expand_inliers_from_table(best_hom[1], candidates, thresh)
            )
            hom_seeds.append(best_hom[2])
        if best_sim is not None and len(best_sim[2]) >= 4:
            hom_seeds.append(
                self._expand_inliers_from_table(best_sim[1], candidates, coarse_thresh)
            )
            hom_seeds.append(best_sim[2])

        best_ref_hom: dict[str, Any] | None = None
        for seed in hom_seeds:
            if len(seed) < 4:
                continue
            dst_pts = [
                (self.anchors[aid].table_x, self.anchors[aid].table_y)
                for _, aid, _, _, _ in seed
            ]
            ok_gp, _, reason = _check_general_position_homography(
                dst_pts, self.ref_tile_scale
            )
            if not ok_gp:
                if degeneracy_note is None:
                    degeneracy_note = reason
                continue
            fit = self._fit_irls_homography(seed, candidates, thresh)
            if fit is None:
                if degeneracy_note is None:
                    degeneracy_note = "homography_ill_conditioned"
                continue
            H_ref, _, cond = fit
            # One ICP-style expansion + final IRLS refit
            exp_inliers = self._expand_inliers_from_table(H_ref, candidates, thresh)
            if len(exp_inliers) >= 4:
                fit2 = self._fit_irls_homography(exp_inliers, candidates, thresh)
                if fit2 is not None:
                    H_ref, _, cond = fit2
                    exp_inliers = self._expand_inliers_from_table(
                        H_ref, candidates, thresh
                    )
            if len(exp_inliers) < 4:
                continue
            rmse = math.sqrt(
                sum(e * e for _, _, e, _, _ in exp_inliers) / len(exp_inliers)
            )
            if rmse > thresh * 0.95:
                continue
            entry = {
                "model": "homography",
                "matrix": H_ref,
                "inliers": exp_inliers,
                "rmse": rmse,
                "cond": cond,
                "fallback_reason": None,
                "relocalized": relocalizing,
            }
            if best_ref_hom is None or (len(exp_inliers), -rmse) > (
                len(best_ref_hom["inliers"]),
                -best_ref_hom["rmse"],
            ):
                best_ref_hom = entry
        if best_ref_hom is not None:
            refined_candidates.append(best_ref_hom)

        # Refine affine
        aff_seeds: list[list[tuple[int, int, float, float, str]]] = []
        if best_aff is not None:
            aff_seeds.append(
                self._expand_inliers_from_table(best_aff[1], candidates, thresh)
            )
            aff_seeds.append(best_aff[2])
        if best_sim is not None and len(best_sim[2]) >= 3:
            aff_seeds.append(best_sim[2])
        best_ref_aff: dict[str, Any] | None = None
        for seed in aff_seeds:
            if len(seed) < 3:
                continue
            s_pts = [(candidates[ci].cx, candidates[ci].cy) for ci, _, _, _, _ in seed]
            d_pts = [
                (self.anchors[ai].table_x, self.anchors[ai].table_y)
                for _, ai, _, _, _ in seed
            ]
            ws = [w for _, _, _, w, _ in seed]
            _, _, rs = _cov2d_spread(s_pts)
            _, _, rd = _cov2d_spread(d_pts)
            if rs < 0.12 or rd < 0.12:
                if degeneracy_note is None:
                    degeneracy_note = "collinear_anchors"
                continue
            H_a = _fit_affine(s_pts, d_pts, ws)
            if H_a is None:
                continue
            exp_inliers = self._expand_inliers_from_table(H_a, candidates, thresh)
            if len(exp_inliers) < 3:
                continue
            rmse = math.sqrt(
                sum(e * e for _, _, e, _, _ in exp_inliers) / len(exp_inliers)
            )
            if rmse > thresh:
                continue
            fb = degeneracy_note or (
                "insufficient_anchors"
                if len(exp_inliers) < 4
                else "homography_ill_conditioned"
            )
            entry = {
                "model": "affine",
                "matrix": H_a,
                "inliers": exp_inliers,
                "rmse": rmse,
                "cond": min(rs, rd),
                "fallback_reason": fb,
                "relocalized": relocalizing,
            }
            if best_ref_aff is None or (len(exp_inliers), -rmse) > (
                len(best_ref_aff["inliers"]),
                -best_ref_aff["rmse"],
            ):
                best_ref_aff = entry
        if best_ref_aff is not None:
            refined_candidates.append(best_ref_aff)

        # Refine similarity (works even on strictly collinear rows of >= 2 tiles!)
        if best_sim is not None:
            seed = best_sim[2]
            s_pts = [(candidates[ci].cx, candidates[ci].cy) for ci, _, _, _, _ in seed]
            d_pts = [
                (self.anchors[ai].table_x, self.anchors[ai].table_y)
                for _, ai, _, _, _ in seed
            ]
            ws = [w for _, _, _, w, _ in seed]
            H_s = _fit_similarity(
                s_pts,
                d_pts,
                ws,
                min_spread=0.8 * self.ref_tile_scale,
                max_abs_rot_rad=max_rot,
            )
            if H_s is not None:
                exp_inliers = self._expand_inliers_from_table(H_s, candidates, thresh)
                if len(exp_inliers) >= 2:
                    s_pts2 = [
                        (candidates[ci].cx, candidates[ci].cy)
                        for ci, _, _, _, _ in exp_inliers
                    ]
                    d_pts2 = [
                        (self.anchors[ai].table_x, self.anchors[ai].table_y)
                        for _, ai, _, _, _ in exp_inliers
                    ]
                    ws2 = [w for _, _, _, w, _ in exp_inliers]
                    H_s2 = _fit_similarity(
                        s_pts2,
                        d_pts2,
                        ws2,
                        min_spread=0.8 * self.ref_tile_scale,
                        max_abs_rot_rad=max_rot,
                    )
                    if H_s2 is not None:
                        H_s = H_s2
                        exp_inliers = self._expand_inliers_from_table(
                            H_s, candidates, thresh
                        )
                if len(exp_inliers) >= 2:
                    rmse = math.sqrt(
                        sum(e * e for _, _, e, _, _ in exp_inliers) / len(exp_inliers)
                    )
                    if rmse <= thresh * 1.05:
                        _, _, rd = _cov2d_spread(
                            [
                                (self.anchors[ai].table_x, self.anchors[ai].table_y)
                                for _, ai, _, _, _ in exp_inliers
                            ]
                        )
                        if rd < 0.16:
                            fb = "collinear_anchors"
                        elif len(exp_inliers) < 4:
                            fb = "insufficient_anchors"
                        else:
                            fb = degeneracy_note or "homography_ill_conditioned"
                        refined_candidates.append(
                            {
                                "model": "similarity",
                                "matrix": H_s,
                                "inliers": exp_inliers,
                                "rmse": rmse,
                                "cond": rd,
                                "fallback_reason": fb,
                                "relocalized": relocalizing,
                            }
                        )

        # ---- 5) Select the highest-fidelity valid model ----
        if refined_candidates:
            # Prefer homography when valid and matching inlier support with tight RMSE;
            # otherwise affine, otherwise similarity.
            by_model = {m["model"]: m for m in refined_candidates}
            hom = by_model.get("homography")
            aff = by_model.get("affine")
            sim = by_model.get("similarity")

            if hom is not None:
                best_other_n = max(
                    len(aff["inliers"]) if aff else 0,
                    len(sim["inliers"]) if sim else 0,
                )
                if len(hom["inliers"]) >= best_other_n:
                    return hom
            if aff is not None:
                sim_n = len(sim["inliers"]) if sim else 0
                if len(aff["inliers"]) >= sim_n:
                    return aff
            if sim is not None:
                return sim
            return refined_candidates[0]

        # ---- 6) Translation fallback ONLY for direct tracker-ID match (never ID-less 1-point!) ----
        if allow_translation and not relocalizing:
            best_tr: dict[str, Any] | None = None
            prev_lin = (
                self.last_valid_matrix
                if (
                    self.last_valid_matrix is not None
                    and self.last_valid_model in ("similarity", "affine", "identity")
                )
                else None
            )
            for cidx, aid, w, src in corrs:
                if src != "id":
                    continue
                c = candidates[cidx]
                anc = self.anchors[aid]
                # Sanity check scale compatibility
                scale_ratio = anc.table_scale / max(c.scale, 1e-3)
                if not (0.55 <= scale_ratio <= 1.85):
                    continue
                H_t = _fit_translation(
                    [(c.cx, c.cy)], [(anc.table_x, anc.table_y)], linear_part=prev_lin
                )
                if H_t is None:
                    continue
                inliers = self._expand_inliers_from_table(
                    H_t, candidates, thresh * 1.15
                )
                if not inliers:
                    inliers = [(cidx, aid, 0.0, w, src)]
                rmse = math.sqrt(sum(e * e for _, _, e, _, _ in inliers) / len(inliers))
                entry = {
                    "model": "translation",
                    "matrix": H_t,
                    "inliers": inliers,
                    "rmse": rmse,
                    "cond": 0.0,
                    "fallback_reason": "single_anchor",
                    "relocalized": False,
                }
                if best_tr is None or (len(inliers), -rmse) > (
                    len(best_tr["inliers"]),
                    -best_tr["rmse"],
                ):
                    best_tr = entry
            if best_tr is not None:
                return best_tr

        return None

    def _update_anchors(
        self,
        frame: int,
        H: list[list[float]],
        model: str,
        candidates: Sequence[_PlanarCandidate],
        inliers: Sequence[tuple[int, int, float, float, str]],
    ) -> None:
        matched_cidxs: set[int] = set()
        for cidx, aid, err, _, _ in inliers:
            matched_cidxs.add(cidx)
            c = candidates[cidx]
            anc = self.anchors[aid]
            proj = _apply_h(H, c.cx, c.cy)
            # Gently refine early anchor position, then lock to prevent drift
            if (
                proj is not None
                and err <= 0.40 * self.ref_tile_scale
                and anc.support < 5
            ):
                alpha = 1.0 / float(anc.support + 1)
                anc.table_x = (1.0 - alpha) * anc.table_x + alpha * proj[0]
                anc.table_y = (1.0 - alpha) * anc.table_y + alpha * proj[1]
            if c.obs_id is not None:
                anc.obs_ids.add(c.obs_id)
            if c.code is not None and c.code_reliability >= 0.50:
                anc.code_weights[c.code] = (
                    anc.code_weights.get(c.code, 0.0) + c.code_reliability
                )
            if anc.seat is None and c.seat is not None:
                anc.seat = c.seat
            anc.support += 1
            anc.last_frame = frame

        # Add newly discovered static planar tiles to anchor map when transform is well-determined
        # (also allow during early bootstrap < 4 anchors under translation).
        allow_add = model in ("homography", "affine", "similarity", "identity") or (
            model == "translation" and len(self.anchors) < 4
        )
        if not allow_add:
            return
        min_new_sep = 0.65 * self.ref_tile_scale
        for c in candidates:
            if c.cand_idx in matched_cidxs:
                continue
            proj = _apply_h(H, c.cx, c.cy)
            if proj is None:
                continue
            # Ensure we do not duplicate an existing anchor at the same spot
            too_close = False
            for anc in self.anchors.values():
                if (
                    math.hypot(proj[0] - anc.table_x, proj[1] - anc.table_y)
                    < min_new_sep
                ):
                    too_close = True
                    break
            if too_close:
                continue
            aid = self.next_anchor_id
            self.next_anchor_id += 1
            obs_set = {c.obs_id} if c.obs_id is not None else set()
            cw = (
                {c.code: c.code_reliability}
                if (c.code is not None and c.code_reliability >= 0.50)
                else {}
            )
            self.anchors[aid] = _PlaneAnchor(
                anchor_id=aid,
                table_x=proj[0],
                table_y=proj[1],
                table_scale=self.ref_tile_scale,
                zone=c.zone,
                seat=c.seat,
                obs_ids=obs_set,
                code_weights=cw,
                support=1,
                last_frame=frame,
            )

    def register(
        self,
        frame: int,
        raw_tiles: Sequence[dict[str, Any]],
        img_size: Sequence[Any] | None,
    ) -> tuple[
        dict[str, Any],
        Callable[[float, float], tuple[float, float] | None] | None,
        Callable[[float, float], tuple[float, float] | None] | None,
    ]:
        candidates, rejected_non_planar = self._extract_planar_candidates(raw_tiles)

        # One transient landing is not a lasting world reference. If it
        # disappears before we have a baseline, bootstrap from the first
        # supported group instead. Stored coordinates belong to the old map.
        if (
            self.reference_frame is not None
            and len(self.anchors) < 3
            and len(candidates) >= 4
            and not self._build_direct_corrs(candidates)
        ):
            self.reset()
        # Case 1: Reference frame initialization
        if self.reference_frame is None:
            if not candidates:
                return (
                    {
                        "status": "uninitialized",
                        "valid": False,
                        "model": "none",
                        "reference_frame": None,
                        "ref_tile_scale": self.ref_tile_scale,
                        "matrix": None,
                        "inlier_count": 0,
                        "outlier_count": 0,
                        "candidate_count": 0,
                        "anchor_pool_size": 0,
                        "reprojection_error": None,
                        "normalized_error": None,
                        "condition_ratio": None,
                        "inliers": [],
                        "outliers": [],
                        "rejected_non_planar": rejected_non_planar,
                        "fallback_reason": "no_planar_tiles",
                        "relocalized": False,
                    },
                    None,
                    None,
                )

            self.reference_frame = frame
            self.ref_tile_scale = _clamp(
                _median([c.scale for c in candidates], DEFAULT_TILE_SCALE), 10.0, 90.0
            )
            I = _mat3_identity()
            inlier_records: list[dict[str, Any]] = []
            for c in candidates:
                aid = self.next_anchor_id
                self.next_anchor_id += 1
                obs_set = {c.obs_id} if c.obs_id is not None else set()
                cw = (
                    {c.code: c.code_reliability}
                    if (c.code is not None and c.code_reliability >= 0.50)
                    else {}
                )
                self.anchors[aid] = _PlaneAnchor(
                    anchor_id=aid,
                    table_x=c.cx,
                    table_y=c.cy,
                    table_scale=c.scale,
                    zone=c.zone,
                    seat=c.seat,
                    obs_ids=obs_set,
                    code_weights=cw,
                    support=1,
                    last_frame=frame,
                )
                inlier_records.append(
                    {
                        "obs_id": c.obs_id,
                        "anchor_id": aid,
                        "residual": 0.0,
                        "zone": c.zone,
                        "source": "reference",
                    }
                )
            _, _, cond = _cov2d_spread([(c.cx, c.cy) for c in candidates])
            self.last_valid_matrix = I
            self.last_valid_model = "identity"
            proj = lambda x, y, M=I: _apply_h(M, x, y)
            return (
                {
                    "status": "initialized",
                    "valid": True,
                    "model": "identity",
                    "reference_frame": self.reference_frame,
                    "ref_tile_scale": round(self.ref_tile_scale, 3),
                    "matrix": [row[:] for row in I],
                    "inlier_count": len(candidates),
                    "outlier_count": 0,
                    "candidate_count": len(candidates),
                    "anchor_pool_size": len(self.anchors),
                    "reprojection_error": 0.0,
                    "normalized_error": 0.0,
                    "condition_ratio": round(cond, 4),
                    "inliers": inlier_records,
                    "outliers": [],
                    "rejected_non_planar": rejected_non_planar,
                    "fallback_reason": None,
                    "relocalized": False,
                },
                proj,
                proj,
            )

        # Case 2: No planar tiles visible in this frame
        if not candidates:
            return (
                {
                    "status": "lost",
                    "valid": False,
                    "model": "none",
                    "reference_frame": self.reference_frame,
                    "ref_tile_scale": round(self.ref_tile_scale, 3),
                    "matrix": None,
                    "inlier_count": 0,
                    "outlier_count": 0,
                    "candidate_count": 0,
                    "anchor_pool_size": len(self.anchors),
                    "reprojection_error": None,
                    "normalized_error": None,
                    "condition_ratio": None,
                    "inliers": [],
                    "outliers": [],
                    "rejected_non_planar": rejected_non_planar,
                    "fallback_reason": "no_planar_tiles",
                    "relocalized": False,
                },
                None,
                None,
            )

        # Case 3: Estimate transform via direct ID correspondences, then relocalization if needed
        thresh = _clamp(0.45 * self.ref_tile_scale, 9.0, 28.0)
        direct_corrs = self._build_direct_corrs(candidates)
        result = self._try_fast_direct(candidates, direct_corrs, thresh)

        if result is None and direct_corrs:
            result = self._ransac_search(
                candidates,
                direct_corrs,
                thresh,
                frame_seed=int(frame) if frame is not None else 0,
                allow_translation=True,
                relocalizing=False,
            )

        # Trigger ID-less relocalization if direct tracking yielded too few inliers (e.g. head turn / ID churn)
        need_reloc = result is None or (
            len(result["inliers"]) < 2
            and len(candidates) >= 2
            and len(self.anchors) >= 2
        )
        if need_reloc:
            reloc_corrs = self._build_reloc_corrs(candidates)
            if len(reloc_corrs) >= 2:
                reloc_res = self._ransac_search(
                    candidates,
                    reloc_corrs,
                    thresh,
                    frame_seed=(int(frame) if frame is not None else 0) + 7919,
                    allow_translation=False,
                    relocalizing=True,
                )
                if reloc_res is not None and (
                    result is None or len(reloc_res["inliers"]) > len(result["inliers"])
                ):
                    result = reloc_res

        if result is None:
            fb_reason = (
                "insufficient_reloc_anchors"
                if (not direct_corrs and len(candidates) < 2)
                else "no_consistent_transform"
            )
            return (
                {
                    "status": "lost",
                    "valid": False,
                    "model": "none",
                    "reference_frame": self.reference_frame,
                    "ref_tile_scale": round(self.ref_tile_scale, 3),
                    "matrix": None,
                    "inlier_count": 0,
                    "outlier_count": len(direct_corrs),
                    "candidate_count": len(candidates),
                    "anchor_pool_size": len(self.anchors),
                    "reprojection_error": None,
                    "normalized_error": None,
                    "condition_ratio": None,
                    "inliers": [],
                    "outliers": [
                        {
                            "obs_id": candidates[cidx].obs_id,
                            "anchor_id": aid,
                            "residual": None,
                            "reason": "unmatched_direct_correspondence",
                        }
                        for cidx, aid, _, _ in direct_corrs
                    ],
                    "rejected_non_planar": rejected_non_planar,
                    "fallback_reason": fb_reason,
                    "relocalized": False,
                },
                None,
                None,
            )

        H = result["matrix"]
        H_inv = _mat3_inv(H)
        inliers = result["inliers"]
        inlier_cidxs = {cidx for cidx, _, _, _, _ in inliers}
        inlier_pairs = {(cidx, aid) for cidx, aid, _, _, _ in inliers}

        # Identify explicit spatial outliers among direct correspondences
        outlier_records: list[dict[str, Any]] = []
        seen_outlier_c: set[int] = set()
        for cidx, aid, _, _ in direct_corrs:
            if (
                (cidx, aid) in inlier_pairs
                or cidx in inlier_cidxs
                or cidx in seen_outlier_c
            ):
                continue
            seen_outlier_c.add(cidx)
            c = candidates[cidx]
            anc = self.anchors[aid]
            proj = _apply_h(H, c.cx, c.cy)
            res = (
                math.hypot(proj[0] - anc.table_x, proj[1] - anc.table_y)
                if proj is not None
                else None
            )
            outlier_records.append(
                {
                    "obs_id": c.obs_id,
                    "anchor_id": aid,
                    "residual": round(res, 3) if res is not None else None,
                    "reason": "spatial_outlier",
                }
            )

        inlier_records = [
            {
                "obs_id": candidates[cidx].obs_id,
                "anchor_id": aid,
                "residual": round(err, 3),
                "zone": candidates[cidx].zone,
                "source": src,
            }
            for cidx, aid, err, _, src in inliers
        ]

        # Update anchor pool with registered inliers & newly seen planar tiles
        self._update_anchors(frame, H, result["model"], candidates, inliers)
        self.last_valid_matrix = [row[:] for row in H]
        self.last_valid_model = result["model"]

        status = (
            "ok"
            if result["model"] == "homography"
            else ("degraded" if result["model"] == "translation" else "fallback")
        )
        rmse = float(result["rmse"])
        norm_err = rmse / max(self.ref_tile_scale, 1e-6)

        proj_fn = lambda x, y, M=H: _apply_h(M, x, y)
        inv_fn = (
            (lambda u, v, Minv=H_inv: _apply_h(Minv, u, v))
            if H_inv is not None
            else None
        )

        plane_dict = {
            "status": status,
            "valid": True,
            "model": result["model"],
            "reference_frame": self.reference_frame,
            "ref_tile_scale": round(self.ref_tile_scale, 3),
            "matrix": [[round(v, 7) for v in row] for row in H],
            "inlier_count": len(inlier_records),
            "outlier_count": len(outlier_records),
            "candidate_count": len(candidates),
            "anchor_pool_size": len(self.anchors),
            "reprojection_error": round(rmse, 4),
            "normalized_error": round(norm_err, 4),
            "condition_ratio": round(float(result["cond"]), 4),
            "inliers": inlier_records,
            "outliers": outlier_records,
            "rejected_non_planar": rejected_non_planar,
            "fallback_reason": result["fallback_reason"],
            "relocalized": bool(result["relocalized"]),
        }
        return plane_dict, proj_fn, inv_fn


# ---------------------------------------------------------------------------
# Multi-Hypothesis Probabilistic Tracking Data Structures
# ---------------------------------------------------------------------------


@dataclass
class _FrameObs:
    obs_idx: int
    obs_id: int | None
    zone: str  # "hand" (seat==0 only), "river", "meld"
    seat: int | None  # 0 for hand; 0..3 or None for river/meld
    code: str | None  # valid code or None
    raw_code: Any
    code_reliability: float
    score: float
    zone_score: float
    seat_score: float
    border: bool
    inferred_link: bool
    surface: str | None
    state: str | None
    img_xy: tuple[float, float] | None
    table_xy: tuple[float, float] | None
    scale: float
    hand_slot: float | None = None


@dataclass
class _TileEntity:
    entity_id: int
    zone: str
    seat: int
    code_ll: list[float]
    code_read_counts: dict[str, int]
    code_obs_count: int
    assigned_code: str | None
    code_prob: float
    pinned_code: str | None
    table_xy: tuple[float, float] | None
    last_img_xy: tuple[float, float] | None
    last_hand_slot: float | None
    last_scale: float
    active_obs_id: int | None
    seen_obs_ids: tuple[int, ...]
    first_frame: int
    first_ms: float
    last_seen_frame: int
    last_seen_ms: float
    last_code_frame: int | None
    last_code_ms: float | None
    present_count: int
    missed_frames: int
    occluded: bool
    id_switches: int
    code_conflicts: int
    retired: bool

    def clone(self) -> _TileEntity:
        return _TileEntity(
            entity_id=self.entity_id,
            zone=self.zone,
            seat=self.seat,
            code_ll=self.code_ll[:],
            code_read_counts=dict(self.code_read_counts),
            code_obs_count=self.code_obs_count,
            assigned_code=self.assigned_code,
            code_prob=self.code_prob,
            pinned_code=self.pinned_code,
            table_xy=self.table_xy,
            last_img_xy=self.last_img_xy,
            last_hand_slot=self.last_hand_slot,
            last_scale=self.last_scale,
            active_obs_id=self.active_obs_id,
            seen_obs_ids=self.seen_obs_ids,
            first_frame=self.first_frame,
            first_ms=self.first_ms,
            last_seen_frame=self.last_seen_frame,
            last_seen_ms=self.last_seen_ms,
            last_code_frame=self.last_code_frame,
            last_code_ms=self.last_code_ms,
            present_count=self.present_count,
            missed_frames=self.missed_frames,
            occluded=self.occluded,
            id_switches=self.id_switches,
            code_conflicts=self.code_conflicts,
            retired=self.retired,
        )

    def code_posterior(self, forbidden_codes: set[str] | None = None) -> list[float]:
        """Compute posterior probability over the 27 valid codes, masking forbidden codes."""
        if self.code_obs_count == 0:
            allowed = [
                i
                for i in range(NUM_CODES)
                if not forbidden_codes or VALID_CODES[i] not in forbidden_codes
            ]
            if not allowed:
                return [0.0] * NUM_CODES
            p = 1.0 / len(allowed)
            return [p if i in allowed else 0.0 for i in range(NUM_CODES)]
        masked: list[float] = []
        for i in range(NUM_CODES):
            if forbidden_codes and VALID_CODES[i] in forbidden_codes:
                masked.append(float("-inf"))
            else:
                masked.append(self.code_ll[i])
        if all(not math.isfinite(v) for v in masked):
            return [0.0] * NUM_CODES
        return _softmax_log_scores(masked)

    def top_codes(
        self, forbidden_codes: set[str] | None = None, k: int = 2
    ) -> list[tuple[str, float]]:
        probs = self.code_posterior(forbidden_codes)
        ranked = sorted(
            ((VALID_CODES[i], probs[i]) for i in range(NUM_CODES) if probs[i] > 0.0),
            key=lambda x: (-x[1], x[0]),
        )
        return ranked[:k]

    def update_code_evidence(
        self, code: str, reliability: float, frame: int, t_ms: float
    ) -> None:
        same_n = self.code_read_counts.get(code, 0)
        weight = max(0.15, 1.0 / (1.0 + 0.30 * same_n))
        idx, m_ll, mm_ll = _code_obs_log_likelihood_vec(
            code, reliability, weight=weight
        )
        for i in range(NUM_CODES):
            self.code_ll[i] += m_ll if i == idx else mm_ll
        self.code_read_counts[code] = same_n + 1
        self.code_obs_count += 1
        self.last_code_frame = frame
        self.last_code_ms = t_ms

    def to_item_dict(
        self,
        support: float = 1.0,
        include_extra: bool = True,
    ) -> dict[str, Any]:
        item_id = (
            self.active_obs_id if self.active_obs_id is not None else -self.entity_id
        )
        d: dict[str, Any] = {
            "id": int(item_id),
            "zone": self.zone,
            "seat": int(self.seat),
            "code": self.assigned_code,
            "frame": int(self.last_seen_frame),
            "ms": float(self.last_seen_ms),
        }
        if include_extra:
            d["entity_id"] = int(self.entity_id)
            d["support"] = round(float(support), 4)
            d["code_prob"] = round(float(self.code_prob), 4)
            d["occluded"] = bool(self.occluded)
            d["id_switches"] = int(self.id_switches)
            if self.table_xy is not None:
                d["table_xy"] = [round(self.table_xy[0], 2), round(self.table_xy[1], 2)]
        return d

    def to_entity_record(self) -> dict[str, Any]:
        top2 = self.top_codes(k=2)
        return {
            "entity_id": int(self.entity_id),
            "zone": self.zone,
            "seat": int(self.seat),
            "assigned_code": self.assigned_code,
            "pinned_code": self.pinned_code,
            "code_prob": round(float(self.code_prob), 4),
            "top_codes": [[c, round(p, 4)] for c, p in top2],
            "code_obs_count": int(self.code_obs_count),
            "active_obs_id": self.active_obs_id,
            "first_frame": int(self.first_frame),
            "first_ms": float(self.first_ms),
            "last_seen_frame": int(self.last_seen_frame),
            "last_seen_ms": float(self.last_seen_ms),
            "occluded": bool(self.occluded),
            "missed_frames": int(self.missed_frames),
            "present_count": int(self.present_count),
            "id_switches": int(self.id_switches),
            "code_conflicts": int(self.code_conflicts),
            "retired": bool(self.retired),
            "table_xy": [round(self.table_xy[0], 2), round(self.table_xy[1], 2)]
            if self.table_xy
            else None,
        }


@dataclass
class _HypothesisState:
    hypothesis_id: int
    parent_hypothesis_id: int | None
    parent_weights: list[tuple[int, float]]
    log_score: float
    frame_log_likelihood: float
    entities: dict[int, _TileEntity]
    obs_to_entity: dict[int, int]  # obs_idx -> entity_id for current frame
    frame_events: list[dict[str, Any]]
    frame_stats: dict[str, int]

    def clone(
        self,
        new_hyp_id: int,
        parent_id: int | None,
    ) -> _HypothesisState:
        return _HypothesisState(
            hypothesis_id=new_hyp_id,
            parent_hypothesis_id=parent_id,
            parent_weights=[(parent_id, 1.0)] if parent_id is not None else [],
            log_score=self.log_score,
            frame_log_likelihood=0.0,
            entities={eid: ent.clone() for eid, ent in self.entities.items()},
            obs_to_entity={},
            frame_events=[],
            frame_stats={
                "matched": 0,
                "spawned": 0,
                "clutter": 0,
                "occluded": 0,
                "retired": 0,
                "id_switches": 0,
                "code_conflicts": 0,
                "max_count_conflicts": 0,
            },
        )

    def active_code_counts(
        self, exclude_entity_id: int | None = None
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for eid, ent in self.entities.items():
            if ent.retired or eid == exclude_entity_id:
                continue
            code = ent.pinned_code or ent.assigned_code
            if code in VALID_CODE_SET:
                counts[code] = counts.get(code, 0) + 1
        return counts

    def saturated_codes(self, exclude_entity_id: int | None = None) -> set[str]:
        counts = self.active_code_counts(exclude_entity_id=exclude_entity_id)
        return {c for c, n in counts.items() if n >= MAX_COPIES_PER_CODE}

    def total_assigned_tiles(self) -> int:
        return sum(
            1
            for ent in self.entities.values()
            if not ent.retired
            and (ent.pinned_code or ent.assigned_code) in VALID_CODE_SET
        )

    def structural_signature(self) -> tuple[Any, ...]:
        """Canonical signature for merging equivalent hypotheses in the beam."""
        ent_sigs = []
        for ent in self.entities.values():
            if ent.retired:
                continue
            if ent.table_xy is not None:
                tx = round(ent.table_xy[0] / 8.0)
                ty = round(ent.table_xy[1] / 8.0)
            else:
                tx, ty = None, None
            ent_sigs.append(
                (
                    ent.zone,
                    ent.seat,
                    ent.pinned_code or ent.assigned_code,
                    ent.active_obs_id,
                    ent.occluded,
                    tx,
                    ty,
                )
            )
        ent_sigs.sort(
            key=lambda x: (
                x[0],
                x[1],
                x[2] or "",
                -1 if x[3] is None else x[3],
                x[4],
                -999999 if x[5] is None else x[5],
                -999999 if x[6] is None else x[6],
            )
        )
        return tuple(ent_sigs)


# ---------------------------------------------------------------------------
# Causal V20 Estimator
# ---------------------------------------------------------------------------


class V20:
    """Causal probabilistic multi-hypothesis Mahjong tile state estimator.

    Interface:
        v20 = V20()
        snapshot = v20.step(row)
    """

    def __init__(
        self,
        beam_width: int = DEFAULT_BEAM_WIDTH,
        commit_support: float = DEFAULT_COMMIT_SUPPORT,
        commit_code_prob: float = DEFAULT_COMMIT_CODE_PROB,
    ) -> None:
        if not 1 <= beam_width <= 8:
            raise ValueError("beam_width must be in [1, 8]")
        self.beam_width = int(beam_width)
        self.commit_support: float = _clamp(float(commit_support), 0.50, 0.98)
        self.commit_code_prob: float = _clamp(float(commit_code_prob), 0.50, 0.98)
        self._plane_reg = _TablePlaneRegisterer()
        self._next_entity_id: int = 1
        self._next_hyp_id: int = 1
        self._beam: list[_HypothesisState] = []
        self._current_segment: Any = None
        self._last_frame: int | None = None
        self._last_t_ms: float | None = None
        self._last_snapshot: dict[str, Any] | None = None
        self._reset_internal()

    def _alloc_entity_id(self) -> int:
        eid = self._next_entity_id
        self._next_entity_id += 1
        return eid

    def _alloc_hyp_id(self) -> int:
        hid = self._next_hyp_id
        self._next_hyp_id += 1
        return hid

    def _reset_internal(self) -> None:
        self._plane_reg.reset()
        init_h = _HypothesisState(
            hypothesis_id=self._alloc_hyp_id(),
            parent_hypothesis_id=None,
            parent_weights=[],
            log_score=0.0,
            frame_log_likelihood=0.0,
            entities={},
            obs_to_entity={},
            frame_events=[],
            frame_stats={
                "matched": 0,
                "spawned": 0,
                "clutter": 0,
                "occluded": 0,
                "retired": 0,
                "id_switches": 0,
                "code_conflicts": 0,
                "max_count_conflicts": 0,
            },
        )
        self._beam = [init_h]
        self._last_frame = None
        self._last_t_ms = None
        self._last_snapshot = None

    def reset(self) -> None:
        """Explicitly reset internal causal filter state."""
        self._current_segment = None
        self._reset_internal()

    # ---- Observation Parsing (strictly current frame tiles; never multiplies memory.items) ----

    def _parse_frame_observations(
        self,
        raw_tiles: Sequence[Any],
        plane_info: dict[str, Any],
        proj_fn: Callable[[float, float], tuple[float, float] | None] | None,
    ) -> tuple[list[_FrameObs], list[dict[str, Any]], dict[str, int]]:
        obs_list: list[_FrameObs] = []
        extra_ambiguities: list[dict[str, Any]] = []
        excluded_counts = {
            "other_hand": 0,
            "non_target_zone": 0,
            "dark_surface": 0,
            "invalid_code": 0,
            "missing_seat_hand": 0,
        }

        ref_scale = float(plane_info.get("ref_tile_scale") or DEFAULT_TILE_SCALE)

        for tile in raw_tiles:
            if not isinstance(tile, dict):
                continue
            zone = _parse_zone(tile.get("zone"))
            seat = _parse_valid_seat(tile.get("seat"))
            obs_id = _parse_obs_id(tile.get("id"))
            status = tile.get("status")
            if isinstance(status, str) and status.lower() in (
                "lost",
                "missing",
                "deleted",
            ):
                continue

            # Strict domain safety filtering: ONLY self hand (seat == 0) and public river/meld
            if zone == "hand":
                if seat is None:
                    excluded_counts["missing_seat_hand"] += 1
                    continue
                if seat != 0:
                    excluded_counts["other_hand"] += 1
                    continue
            elif zone in PUBLIC_ZONES:
                pass  # seat may be 0..3 or None (if None, only match existing entity; never emit unattributed)
            else:
                excluded_counts["non_target_zone"] += 1
                continue

            surface = tile.get("surface")
            surface_str = surface.lower() if isinstance(surface, str) else None
            raw_code = tile.get("code")
            code = _parse_valid_code(raw_code)
            if raw_code not in (None, "") and code is None:
                excluded_counts["invalid_code"] += 1
                extra_ambiguities.append(
                    {
                        "type": "invalid_code_ignored",
                        "reason": "unrecognized_tile_code",
                        "obs_id": obs_id,
                        "zone": zone,
                        "seat": seat,
                        "raw_code": str(raw_code),
                    }
                )

            if surface_str in ("back", "side", "dark"):
                excluded_counts["dark_surface"] += 1
                code = None
                rel = 0.0
            else:
                rel = _calibrate_code_reliability(tile) if code is not None else 0.0

            quad = _parse_quad(tile.get("quad"))
            img_xy = (quad["cx"], quad["cy"]) if quad is not None else None
            scale = quad["scale"] if quad is not None else ref_scale

            table_xy: tuple[float, float] | None = None
            if (
                zone in PLANAR_ZONES
                and img_xy is not None
                and proj_fn is not None
                and plane_info.get("valid")
            ):
                table_xy = proj_fn(img_xy[0], img_xy[1])

            score_raw = tile.get("score")
            score = (
                _clamp(float(score_raw), 0.0, 1.0)
                if _is_finite_number(score_raw)
                else 0.75
            )
            zscore_raw = tile.get("zone_score")
            zscore = (
                _clamp(float(zscore_raw), 0.0, 1.0)
                if _is_finite_number(zscore_raw)
                else 0.80
            )
            sscore_raw = tile.get("seat_score")
            sscore = (
                _clamp(float(sscore_raw), 0.0, 1.0)
                if _is_finite_number(sscore_raw)
                else 0.80
            )

            obs_list.append(
                _FrameObs(
                    obs_idx=len(obs_list),
                    obs_id=obs_id,
                    zone=zone,
                    seat=seat,
                    code=code,
                    raw_code=raw_code,
                    code_reliability=rel,
                    score=score,
                    zone_score=zscore,
                    seat_score=sscore,
                    border=bool(tile.get("border", False)),
                    inferred_link=bool(tile.get("inferred_link", False)),
                    surface=surface_str,
                    state=tile.get("state").lower()
                    if isinstance(tile.get("state"), str)
                    else None,
                    img_xy=img_xy,
                    table_xy=table_xy,
                    scale=scale,
                )
            )

        # Compute normalized horizontal rack slot for visible self-hand detections
        hand_obs = [
            o
            for o in obs_list
            if o.zone == "hand" and o.seat == 0 and o.img_xy is not None
        ]
        if len(hand_obs) >= 2:
            xs = [o.img_xy[0] for o in hand_obs if o.img_xy is not None]
            xmin, xmax = min(xs), max(xs)
            span = max(xmax - xmin, 1.0)
            for o in hand_obs:
                assert o.img_xy is not None
                o.hand_slot = (o.img_xy[0] - xmin) / span
        elif len(hand_obs) == 1:
            hand_obs[0].hand_slot = 0.5

        return obs_list, extra_ambiguities, excluded_counts

    # ---- Probabilistic Scoring Terms ----

    def _plane_spatial_sigma(self, plane_info: dict[str, Any]) -> tuple[float, float]:
        """Return (sigma_in_tile_scales, hard_gate_in_tile_scales) for planar matching."""
        model = plane_info.get("model", "none")
        norm_err = float(plane_info.get("normalized_error") or 0.0)
        if model in ("homography", "identity"):
            sigma = 0.25 + 0.5 * norm_err
            gate = 1.08 + 0.8 * norm_err
        elif model == "affine":
            sigma = 0.30 + 0.5 * norm_err
            gate = 1.15 + 0.8 * norm_err
        elif model == "similarity":
            sigma = 0.34 + 0.5 * norm_err
            gate = 1.22 + 0.8 * norm_err
        else:  # translation
            sigma = 0.50 + 0.5 * norm_err
            gate = 1.45 + 0.8 * norm_err
        return _clamp(sigma, 0.22, 0.75), _clamp(gate, 1.05, 1.85)

    def _hypergeometric_birth_log_prob(
        self, code: str | None, reliability: float, hyp: _HypothesisState
    ) -> tuple[float, bool]:
        """Log likelihood of observing `code` on a brand-new physical tile under 108-tile deck."""
        if code is None:
            return 0.0, False
        counts = hyp.active_code_counts()
        k_c = counts.get(code, 0)
        total_k = sum(counts.values())
        rem_total = max(1, TOTAL_DECK_TILES - total_k)
        rem_c = max(0, MAX_COPIES_PER_CODE - k_c)
        p_true_c = rem_c / float(rem_total)
        # Predictive prob = P(true==c)*r + P(true!=c)*(1-r)/26
        r = _clamp(reliability, 0.04, 0.93)
        p_obs = p_true_c * r + (1.0 - p_true_c) * ((1.0 - r) / float(NUM_CODES - 1))
        saturated = rem_c == 0
        return math.log(max(p_obs, 1e-9)), saturated

    def _score_code_match(
        self, obs: _FrameObs, ent: _TileEntity, forbidden_codes: set[str]
    ) -> tuple[float, bool]:
        """Return (log P(obs.code | entity), is_code_conflict)."""
        if obs.code is None:
            return 0.0, False
        r = _clamp(obs.code_reliability, 0.04, 0.93)
        if ent.pinned_code is not None:
            if obs.code == ent.pinned_code:
                return math.log(r), False
            return math.log((1.0 - r) / float(NUM_CODES - 1)), (
                obs.code_reliability >= 0.55
            )
        if ent.code_obs_count == 0:
            return math.log(1.0 / float(NUM_CODES)), False
        probs = ent.code_posterior(forbidden_codes)
        p_c = probs[CODE_TO_IDX[obs.code]]
        p_pred = p_c * r + (1.0 - p_c) * ((1.0 - r) / float(NUM_CODES - 1))
        conflict = (
            ent.assigned_code is not None
            and obs.code != ent.assigned_code
            and ent.code_prob >= 0.60
            and obs.code_reliability >= 0.55
        )
        return math.log(max(p_pred, 1e-9)), conflict

    def _score_match(
        self,
        obs: _FrameObs,
        ent: _TileEntity,
        hyp: _HypothesisState,
        plane_info: dict[str, Any],
        dt_ms: float,
        df: int,
        hand_shift_xy: tuple[float, float] | None,
    ) -> tuple[float, list[str], float | None] | None:
        """Compute association log-score for matching `obs` to `ent`, or None if gated out."""
        if ent.retired:
            return None

        tags: list[str] = []
        ref_scale = float(plane_info.get("ref_tile_scale") or DEFAULT_TILE_SCALE)
        plane_valid = bool(plane_info.get("valid", False))
        relocalized = bool(plane_info.get("relocalized", False))
        large_gap = dt_ms >= 2000.0 or df >= 10

        # 1. Zone & seat compatibility
        zone_pen = 0.0
        if obs.zone == "hand":
            if ent.zone != "hand" or ent.seat != 0:
                return None
        else:
            if ent.zone not in PLANAR_ZONES:
                return None
            if obs.zone != ent.zone:
                if obs.zone_score >= 0.78:
                    return None
                zone_pen -= 1.6 * obs.zone_score
            if obs.seat is not None and obs.seat != ent.seat:
                if obs.seat_score >= 0.78:
                    return None
                zone_pen -= 1.8 * obs.seat_score

        # 2. Spatial likelihood & hard non-merging gate
        spatial_ll = 0.0
        table_dist_norm: float | None = None
        if obs.zone in PLANAR_ZONES:
            if plane_valid and obs.table_xy is not None and ent.table_xy is not None:
                dist = math.hypot(
                    obs.table_xy[0] - ent.table_xy[0], obs.table_xy[1] - ent.table_xy[1]
                )
                table_dist_norm = dist / max(ref_scale, 1e-6)
                sigma, hard_gate = self._plane_spatial_sigma(plane_info)
                if table_dist_norm > hard_gate:
                    # Distinct slot on registered table plane -> NEVER merge!
                    return None
                spatial_ll = -0.5 * (table_dist_norm / sigma) ** 2
                if table_dist_norm <= 0.45:
                    tags.append("same_table_spot")
            else:
                # Plane is unavailable (e.g. sudden head turn) or entity lacks table_xy yet.
                if (
                    obs.obs_id is not None
                    and obs.obs_id == ent.active_obs_id
                    and ent.missed_frames == 0
                    and not large_gap
                ):
                    if obs.img_xy is not None and ent.last_img_xy is not None:
                        img_d = math.hypot(
                            obs.img_xy[0] - ent.last_img_xy[0],
                            obs.img_xy[1] - ent.last_img_xy[1],
                        ) / max(obs.scale, 1e-6)
                        if img_d > 3.5:
                            return None
                        spatial_ll = -0.5 * (img_d / 1.1) ** 2
                    else:
                        spatial_ll = -0.4
                else:
                    # Marginalize over unknown table location -> substantial uncertainty penalty
                    # so re-entry vs new tile genuinely competes in the beam!
                    spatial_ll = -2.25
                    tags.append("unlocalized_match")
        else:
            # Self hand (upright, not on table plane)
            if (
                obs.obs_id is not None
                and obs.obs_id == ent.active_obs_id
                and ent.missed_frames == 0
                and not large_gap
            ):
                if obs.img_xy is not None and ent.last_img_xy is not None:
                    sx, sy = hand_shift_xy if hand_shift_xy is not None else (0.0, 0.0)
                    dx = (obs.img_xy[0] - sx) - ent.last_img_xy[0]
                    dy = (obs.img_xy[1] - sy) - ent.last_img_xy[1]
                    img_d = math.hypot(dx, dy) / max(obs.scale, 1e-6)
                    if img_d > 3.8:
                        return None
                    spatial_ll = -0.5 * (img_d / 0.9) ** 2
                else:
                    spatial_ll = -0.3
            else:
                if obs.hand_slot is not None and ent.last_hand_slot is not None:
                    slot_d = abs(obs.hand_slot - ent.last_hand_slot)
                    spatial_ll = -0.5 * (slot_d / 0.28) ** 2 - 0.85
                else:
                    spatial_ll = -1.75

        # 3. Tracker ID continuity / ID-switch term
        id_ll = 0.0
        same_active_id = obs.obs_id is not None and obs.obs_id == ent.active_obs_id
        seen_prev_id = obs.obs_id is not None and obs.obs_id in ent.seen_obs_ids
        if same_active_id:
            if ent.missed_frames == 0 and not obs.inferred_link and not large_gap:
                id_ll = 2.20
            else:
                id_ll = 0.90
        elif seen_prev_id:
            id_ll = 0.65
            tags.append("id_reverted")
        else:
            if ent.missed_frames > 0 or large_gap or relocalized or not plane_valid:
                id_ll = -0.75
            else:
                id_ll = -2.35
            tags.append("id_switch")

        # 4. Code predictive likelihood
        forbidden = hyp.saturated_codes(exclude_entity_id=ent.entity_id)
        code_ll, code_conflict = self._score_code_match(obs, ent, forbidden)
        if code_conflict:
            tags.append("code_conflict")

        # Bonus when matching an occluded entity back into view with consistent code/position
        occ_term = 0.0
        if ent.occluded:
            tags.append("reentry")
            if table_dist_norm is not None and table_dist_norm <= 0.45:
                occ_term = 0.35

        total_score = zone_pen + spatial_ll + id_ll + code_ll + occ_term
        return total_score, tags, table_dist_norm

    def _score_new_entity(
        self,
        obs: _FrameObs,
        hyp: _HypothesisState,
        plane_info: dict[str, Any],
    ) -> tuple[float, list[str], bool]:
        """Compute log-score of spawning a brand-new physical entity for `obs`."""
        tags: list[str] = ["spawn_new"]
        ref_scale = float(plane_info.get("ref_tile_scale") or DEFAULT_TILE_SCALE)
        plane_valid = bool(plane_info.get("valid", False))

        code_ll, saturated = self._hypergeometric_birth_log_prob(
            obs.code, obs.code_reliability, hyp
        )
        if saturated:
            tags.append("max_code_count_conflict")

        # Base birth prior (slightly higher cost for hand when hand is already large)
        birth_prior = -1.35 if obs.zone in PLANAR_ZONES else -1.55
        if obs.zone == "hand":
            active_hand = sum(
                1 for e in hyp.entities.values() if not e.retired and e.zone == "hand"
            )
            if active_hand >= 14:
                birth_prior -= 2.5

        # Physical non-overlap penalty: two distinct flat table tiles CANNOT occupy the exact same spot!
        overlap_pen = 0.0
        if obs.zone in PLANAR_ZONES and plane_valid and obs.table_xy is not None:
            min_d = float("inf")
            for ent in hyp.entities.values():
                if ent.retired or ent.zone not in PLANAR_ZONES or ent.table_xy is None:
                    continue
                d = math.hypot(
                    obs.table_xy[0] - ent.table_xy[0], obs.table_xy[1] - ent.table_xy[1]
                ) / max(ref_scale, 1e-6)
                min_d = min(min_d, d)
            if min_d < 0.62:
                # Strongly penalize spawning a duplicate on top of an existing table tile
                overlap_pen = -4.6 * ((0.62 - min_d) / 0.62 + 0.55)
                tags.append("table_spot_overlap")

        # If this tracker ID already belongs to an active entity that got gated out -> ID-jump conflict!
        if obs.obs_id is not None:
            for ent in hyp.entities.values():
                if not ent.retired and ent.active_obs_id == obs.obs_id:
                    tags.append("id_jump_conflict")
                    break

        return code_ll + birth_prior + overlap_pen, tags, saturated

    def _score_clutter(self, obs: _FrameObs) -> float:
        """Log-score of explaining `obs` as a transient false positive / duplicate box."""
        # Crisp high-confidence detections are almost never clutter; weak border noise may be.
        quality = 0.5 * obs.score + 0.5 * obs.zone_score
        if obs.border:
            quality *= 0.80
        if obs.code is not None and obs.code_reliability >= 0.70:
            quality = min(1.0, quality + 0.12)
        p_clutter = _clamp(0.35 * (1.0 - quality), 0.0004, 0.30)
        return math.log(p_clutter) - (2.8 if obs.code is not None else 1.4)

    # ---- Applying an Observation Assignment to a Hypothesis ----

    def _apply_match(
        self,
        hyp: _HypothesisState,
        obs: _FrameObs,
        eid: int,
        score_delta: float,
        tags: Sequence[str],
        table_dist: float | None,
        frame: int,
        t_ms: float,
        plane_info: dict[str, Any],
    ) -> list[_HypothesisState]:
        """Update entity `eid` with `obs`; may return 2 hypotheses if a genuine code conflict splits."""
        ent = hyp.entities[eid]
        prev_obs_id = ent.active_obs_id
        was_occluded = ent.occluded

        ent.occluded = False
        ent.missed_frames = 0
        ent.last_seen_frame = frame
        ent.last_seen_ms = t_ms
        ent.present_count += 1
        ent.last_scale = obs.scale
        if obs.img_xy is not None:
            ent.last_img_xy = obs.img_xy
        if obs.hand_slot is not None:
            ent.last_hand_slot = obs.hand_slot

        if obs.obs_id is not None:
            if prev_obs_id is not None and obs.obs_id != prev_obs_id:
                ent.id_switches += 1
                hyp.frame_stats["id_switches"] += 1
                hyp.frame_events.append(
                    {
                        "type": "id_switch_reentry" if was_occluded else "id_switch",
                        "obs_id": obs.obs_id,
                        "prev_obs_id": prev_obs_id,
                        "entity_id": eid,
                        "code": ent.pinned_code or ent.assigned_code,
                        "zone": ent.zone,
                        "seat": ent.seat,
                        "table_dist": round(table_dist, 3)
                        if table_dist is not None
                        else None,
                    }
                )
            ent.active_obs_id = obs.obs_id
            if obs.obs_id not in ent.seen_obs_ids:
                ent.seen_obs_ids = ent.seen_obs_ids + (obs.obs_id,)

        if (
            obs.zone in PLANAR_ZONES
            and obs.table_xy is not None
            and plane_info.get("valid")
        ):
            if ent.table_xy is None:
                ent.table_xy = obs.table_xy
            elif plane_info.get("model") in (
                "homography",
                "affine",
                "similarity",
                "identity",
            ):
                alpha = 0.25 if ent.present_count <= 4 else 0.08
                ent.table_xy = (
                    (1.0 - alpha) * ent.table_xy[0] + alpha * obs.table_xy[0],
                    (1.0 - alpha) * ent.table_xy[1] + alpha * obs.table_xy[1],
                )

        hyp.log_score += score_delta
        hyp.frame_log_likelihood += score_delta
        hyp.obs_to_entity[obs.obs_idx] = eid
        hyp.frame_stats["matched"] += 1

        if "code_conflict" in tags:
            ent.code_conflicts += 1
            hyp.frame_stats["code_conflicts"] += 1

        # Update Bayesian code posterior if a readable face code was observed
        if obs.code is not None and obs.code_reliability > 0.0:
            ent.update_code_evidence(obs.code, obs.code_reliability, frame, t_ms)
            forbidden = hyp.saturated_codes(exclude_entity_id=eid)
            if obs.code in forbidden:
                hyp.frame_stats["max_count_conflicts"] += 1
                hyp.frame_events.append(
                    {
                        "type": "max_code_count_conflict",
                        "obs_id": obs.obs_id,
                        "entity_id": eid,
                        "code": obs.code,
                        "zone": ent.zone,
                        "seat": ent.seat,
                    }
                )
            top2 = ent.top_codes(forbidden_codes=forbidden, k=2)
            if not top2:
                ent.assigned_code = None
                ent.code_prob = 0.0
                return [hyp]

            c1, p1 = top2[0]
            c2, p2 = top2[1] if len(top2) > 1 else (None, 0.0)

            if ent.pinned_code is not None:
                # Keep pinned hypothesis consistent; release pin once code_ll strongly confirms it
                if ent.pinned_code in forbidden:
                    ent.pinned_code = None
                    ent.assigned_code = c1 if p1 >= self.commit_code_prob else None
                    ent.code_prob = p1
                    return [hyp]
                probs = ent.code_posterior(forbidden)
                p_pin = probs[CODE_TO_IDX[ent.pinned_code]]
                ent.assigned_code = ent.pinned_code
                ent.code_prob = p_pin
                if p_pin >= 0.85 and p_pin == p1:
                    ent.pinned_code = None
                return [hyp]

            # Check whether two distinct codes genuinely compete on this entity
            if c2 is not None and p1 < 0.72 and p2 >= 0.22:
                # Split into two competing code hypotheses, splitting probability mass cleanly
                mass = max(p1 + p2, 1e-9)
                h2 = hyp.clone(self._alloc_hyp_id(), hyp.parent_hypothesis_id)
                h2.parent_weights = list(hyp.parent_weights)
                h2.frame_log_likelihood = hyp.frame_log_likelihood
                h2.obs_to_entity = dict(hyp.obs_to_entity)
                h2.frame_events = list(hyp.frame_events)
                h2.frame_stats = dict(hyp.frame_stats)

                ent.pinned_code = c1
                ent.assigned_code = c1
                ent.code_prob = p1
                hyp.log_score += math.log(max(p1 / mass, 1e-6))
                hyp.frame_events.append(
                    {
                        "type": "code_conflict_branch",
                        "entity_id": eid,
                        "obs_id": obs.obs_id,
                        "chosen_code": c1,
                        "alt_code": c2,
                        "probs": [round(p1, 4), round(p2, 4)],
                    }
                )

                ent2 = h2.entities[eid]
                ent2.pinned_code = c2
                ent2.assigned_code = c2
                ent2.code_prob = p2
                h2.log_score += math.log(max(p2 / mass, 1e-6))
                h2.frame_events.append(
                    {
                        "type": "code_conflict_branch",
                        "entity_id": eid,
                        "obs_id": obs.obs_id,
                        "chosen_code": c2,
                        "alt_code": c1,
                        "probs": [round(p2, 4), round(p1, 4)],
                    }
                )
                return [hyp, h2]

            if p1 >= self.commit_code_prob and (p1 - p2) >= 0.16:
                ent.assigned_code = c1
                ent.code_prob = p1
            else:
                # Insufficient evidence -> retain unread/uncommitted until corroborated
                ent.assigned_code = None
                ent.code_prob = p1
        return [hyp]

    def _apply_spawn(
        self,
        hyp: _HypothesisState,
        obs: _FrameObs,
        score_delta: float,
        tags: Sequence[str],
        saturated: bool,
        frame: int,
        t_ms: float,
    ) -> _HypothesisState:
        # Unattributed river/meld tile without seat cannot spawn a valid entity
        if obs.seat is None:
            hyp.log_score += score_delta - 0.5
            hyp.frame_log_likelihood += score_delta - 0.5
            return hyp

        eid = self._alloc_entity_id()
        ent = _TileEntity(
            entity_id=eid,
            zone=obs.zone,
            seat=obs.seat,
            code_ll=[0.0] * NUM_CODES,
            code_read_counts={},
            code_obs_count=0,
            assigned_code=None,
            code_prob=0.0,
            pinned_code=None,
            table_xy=obs.table_xy,
            last_img_xy=obs.img_xy,
            last_hand_slot=obs.hand_slot,
            last_scale=obs.scale,
            active_obs_id=obs.obs_id,
            seen_obs_ids=(obs.obs_id,) if obs.obs_id is not None else (),
            first_frame=frame,
            first_ms=t_ms,
            last_seen_frame=frame,
            last_seen_ms=t_ms,
            last_code_frame=None,
            last_code_ms=None,
            present_count=1,
            missed_frames=0,
            occluded=False,
            id_switches=0,
            code_conflicts=0,
            retired=False,
        )

        if obs.code is not None and obs.code_reliability > 0.0:
            ent.update_code_evidence(obs.code, obs.code_reliability, frame, t_ms)
            forbidden = hyp.saturated_codes()
            if obs.code in forbidden or saturated:
                hyp.frame_stats["max_count_conflicts"] += 1
                hyp.frame_events.append(
                    {
                        "type": "max_code_count_conflict",
                        "obs_id": obs.obs_id,
                        "entity_id": eid,
                        "code": obs.code,
                        "zone": obs.zone,
                        "seat": obs.seat,
                    }
                )
            top2 = ent.top_codes(forbidden_codes=forbidden, k=2)
            if top2:
                c1, p1 = top2[0]
                p2 = top2[1][1] if len(top2) > 1 else 0.0
                if p1 >= self.commit_code_prob and (p1 - p2) >= 0.16:
                    ent.assigned_code = c1
                    ent.code_prob = p1
                else:
                    ent.assigned_code = None
                    ent.code_prob = p1

        hyp.entities[eid] = ent
        hyp.obs_to_entity[obs.obs_idx] = eid
        hyp.log_score += score_delta
        hyp.frame_log_likelihood += score_delta
        hyp.frame_stats["spawned"] += 1

        if "id_jump_conflict" in tags:
            hyp.frame_events.append(
                {
                    "type": "id_jump_conflict",
                    "obs_id": obs.obs_id,
                    "new_entity_id": eid,
                    "code": obs.code,
                    "zone": obs.zone,
                    "seat": obs.seat,
                }
            )
        return hyp

    # ---- Per-Parent Hypothesis Expansion (Locked + Bounded Beam Contested Search) ----

    def _estimate_hand_shift(
        self, obs_list: Sequence[_FrameObs], parent: _HypothesisState
    ) -> tuple[float, float] | None:
        dxs: list[float] = []
        dys: list[float] = []
        for obs in obs_list:
            if obs.zone != "hand" or obs.obs_id is None or obs.img_xy is None:
                continue
            for ent in parent.entities.values():
                if (
                    not ent.retired
                    and ent.zone == "hand"
                    and ent.active_obs_id == obs.obs_id
                    and ent.missed_frames == 0
                    and ent.last_img_xy is not None
                ):
                    dxs.append(obs.img_xy[0] - ent.last_img_xy[0])
                    dys.append(obs.img_xy[1] - ent.last_img_xy[1])
                    break
        if not dxs:
            return None
        return (_median(dxs), _median(dys))

    def _expand_parent_hypothesis(
        self,
        parent: _HypothesisState,
        obs_list: Sequence[_FrameObs],
        plane_info: dict[str, Any],
        inv_proj_fn: Callable[[float, float], tuple[float, float] | None] | None,
        img_size: tuple[float, float] | None,
        frame: int,
        t_ms: float,
        dt_ms: float,
        df: int,
    ) -> list[_HypothesisState]:
        hand_shift = self._estimate_hand_shift(obs_list, parent)

        # Build ranked candidate actions for each observation against parent entities
        # Action tuple: (kind, entity_id_or_None, score, tags, extra)
        obs_options: dict[int, list[tuple[str, int | None, float, list[str], Any]]] = {}
        entity_contenders: dict[int, list[tuple[int, float]]] = {}

        active_eids = sorted(eid for eid, e in parent.entities.items() if not e.retired)
        for obs in obs_list:
            opts: list[tuple[str, int | None, float, list[str], Any]] = []
            for eid in active_eids:
                ent = parent.entities[eid]
                res = self._score_match(
                    obs, ent, parent, plane_info, dt_ms, df, hand_shift
                )
                if res is not None:
                    sc, tags, tdist = res
                    opts.append(("match", eid, sc, tags, tdist))
            sc_new, tags_new, sat = self._score_new_entity(obs, parent, plane_info)
            opts.append(("new", None, sc_new, tags_new, sat))
            sc_clut = self._score_clutter(obs)
            if sc_clut >= max(o[2] for o in opts) - 3.5:
                opts.append(("clutter", None, sc_clut, ["clutter"], None))

            opts.sort(
                key=lambda x: (
                    -x[2],
                    0 if x[0] == "match" else (1 if x[0] == "new" else 2),
                    x[1] or 0,
                )
            )
            # Keep top 4 options per observation
            opts = opts[:4]
            obs_options[obs.obs_idx] = opts
            best_sc = opts[0][2]
            for kind, eid, sc, _, _ in opts:
                if kind == "match" and eid is not None and sc >= best_sc - 3.5:
                    entity_contenders.setdefault(eid, []).append((obs.obs_idx, sc))

        # Partition observations into UNAMBIGUOUS (locked) vs CONTESTED (branching)
        locked_matches: list[tuple[_FrameObs, int, float, list[str], float | None]] = []
        locked_spawns: list[tuple[_FrameObs, float, list[str], bool]] = []
        contested_obs: list[_FrameObs] = []
        used_entities_locked: set[int] = set()

        for obs in obs_list:
            opts = obs_options[obs.obs_idx]
            top = opts[0]
            second_sc = opts[1][2] if len(opts) > 1 else float("-inf")
            margin = top[2] - second_sc

            if (
                top[0] == "match"
                and top[1] is not None
                and margin >= 3.4
                and len(entity_contenders.get(top[1], [])) == 1
                and "code_conflict" not in top[3]
                and top[1] not in used_entities_locked
            ):
                locked_matches.append((obs, top[1], top[2], top[3], top[4]))
                used_entities_locked.add(top[1])
            elif (
                top[0] == "new"
                and margin >= 3.4
                and not bool(top[4])  # not max-4 saturated
                and "id_jump_conflict" not in top[3]
                and "table_spot_overlap" not in top[3]
            ):
                locked_spawns.append((obs, top[2], top[3], bool(top[4])))
            else:
                contested_obs.append(obs)

        # Start working hypothesis(es) from parent with all unambiguous locked actions applied
        base_h = parent.clone(self._alloc_hyp_id(), parent.hypothesis_id)
        working: list[_HypothesisState] = [base_h]
        for obs, eid, sc, tags, tdist in locked_matches:
            next_w: list[_HypothesisState] = []
            for h in working:
                next_w.extend(
                    self._apply_match(
                        h, obs, eid, sc, tags, tdist, frame, t_ms, plane_info
                    )
                )
            working = next_w
        for obs, sc, tags, sat in locked_spawns:
            for h in working:
                self._apply_spawn(h, obs, sc, tags, sat, frame, t_ms)

        # Order contested observations by smallest margin (most ambiguous first)
        contested_obs.sort(
            key=lambda o: (
                obs_options[o.obs_idx][0][2]
                - (
                    obs_options[o.obs_idx][1][2]
                    if len(obs_options[o.obs_idx]) > 1
                    else -99.0
                ),
                o.obs_idx,
            )
        )

        # Bounded sequential joint-assignment beam search over contested detections
        inner_cap = self.beam_width
        for obs in contested_obs:
            next_working: list[_HypothesisState] = []
            for h in working:
                already_matched = set(h.obs_to_entity.values())
                # Re-score dynamic options against current partial hypothesis `h`
                # (needed for exact hypergeometric max-4 & newly spawned overlap!)
                dyn_opts: list[tuple[str, int | None, float, list[str], Any]] = []
                for kind, eid, _, _, _ in obs_options[obs.obs_idx]:
                    if kind == "match" and eid is not None:
                        if eid in already_matched or eid not in h.entities:
                            continue
                        res = self._score_match(
                            obs, h.entities[eid], h, plane_info, dt_ms, df, hand_shift
                        )
                        if res is not None:
                            dyn_opts.append(("match", eid, res[0], res[1], res[2]))
                sc_new, tags_new, sat = self._score_new_entity(obs, h, plane_info)
                dyn_opts.append(("new", None, sc_new, tags_new, sat))
                sc_clut = self._score_clutter(obs)
                best_non_clut = max(o[2] for o in dyn_opts)
                if sc_clut >= best_non_clut - 3.2:
                    dyn_opts.append(("clutter", None, sc_clut, ["clutter"], None))

                dyn_opts.sort(key=lambda x: -x[2])
                top_sc = dyn_opts[0][2]
                # Keep options within 4.5 nats of best (at most 3 branches per contested obs)
                pruned_opts = [o for o in dyn_opts[:3] if o[2] >= top_sc - 4.5]

                for branch_i, (kind, eid, sc, tags, extra) in enumerate(pruned_opts):
                    if branch_i == 0 and len(pruned_opts) == 1:
                        h_branch = h
                    else:
                        h_branch = h.clone(self._alloc_hyp_id(), h.parent_hypothesis_id)
                        h_branch.parent_weights = list(h.parent_weights)
                        h_branch.frame_log_likelihood = h.frame_log_likelihood
                        h_branch.obs_to_entity = dict(h.obs_to_entity)
                        h_branch.frame_events = list(h.frame_events)
                        h_branch.frame_stats = dict(h.frame_stats)

                    if kind == "match" and eid is not None:
                        next_working.extend(
                            self._apply_match(
                                h_branch,
                                obs,
                                eid,
                                sc,
                                tags,
                                extra,
                                frame,
                                t_ms,
                                plane_info,
                            )
                        )
                    elif kind == "new":
                        self._apply_spawn(
                            h_branch, obs, sc, tags, bool(extra), frame, t_ms
                        )
                        next_working.append(h_branch)
                    else:
                        h_branch.log_score += sc
                        h_branch.frame_log_likelihood += sc
                        h_branch.frame_stats["clutter"] += 1
                        h_branch.frame_events.append(
                            {
                                "type": "clutter_rejected",
                                "obs_id": obs.obs_id,
                                "zone": obs.zone,
                                "seat": obs.seat,
                            }
                        )
                        next_working.append(h_branch)

            next_working.sort(key=lambda x: (-x.log_score, x.hypothesis_id))
            working = next_working[:inner_cap]

        # Account for unmatched (occluded / out-of-FOV / discarded-from-hand) entities
        final_children: list[_HypothesisState] = []
        self_hand_visible_count = sum(
            1 for o in obs_list if o.zone == "hand" and o.seat == 0
        )
        new_seat0_public_codes = [
            o.code
            for o in obs_list
            if o.zone in PUBLIC_ZONES and o.seat == 0 and o.code is not None
        ]

        for h in working:
            matched_eids = set(h.obs_to_entity.values())
            # Identify newly spawned seat-0 public tiles in this hypothesis
            newly_discarded_codes: dict[str, int] = {}
            for eid in h.obs_to_entity.values():
                ent = h.entities[eid]
                if (
                    ent.first_frame == frame
                    and ent.zone in PUBLIC_ZONES
                    and ent.seat == 0
                ):
                    c = ent.pinned_code or ent.assigned_code
                    if c is not None:
                        newly_discarded_codes[c] = newly_discarded_codes.get(c, 0) + 1

            hand_retire_candidates: list[int] = []
            for eid, ent in h.entities.items():
                if ent.retired or eid in matched_eids:
                    continue
                ent.occluded = True
                ent.missed_frames += 1
                h.frame_stats["occluded"] += 1

                # FOV-aware miss penalty
                if ent.zone in PLANAR_ZONES:
                    in_fov = False
                    if (
                        plane_info.get("valid")
                        and inv_proj_fn is not None
                        and ent.table_xy is not None
                        and img_size is not None
                    ):
                        proj_img = inv_proj_fn(ent.table_xy[0], ent.table_xy[1])
                        if proj_img is not None:
                            w_img, h_img = img_size
                            margin = 0.08 * min(w_img, h_img)
                            in_fov = (margin <= proj_img[0] <= w_img - margin) and (
                                margin <= proj_img[1] <= h_img - margin
                            )
                    if in_fov and ent.missed_frames <= 6:
                        h.log_score -= 0.25
                        h.frame_log_likelihood -= 0.25
                elif ent.zone == "hand":
                    c = ent.pinned_code or ent.assigned_code
                    if self_hand_visible_count >= 1:
                        if c is not None and (
                            newly_discarded_codes.get(c, 0) > 0
                            or c in new_seat0_public_codes
                        ):
                            hand_retire_candidates.append(eid)
                        elif ent.missed_frames <= 4:
                            h.log_score -= 0.20
                            h.frame_log_likelihood -= 0.20

            # Branch retirement for self-hand tile that just appeared in seat 0's river/meld
            if hand_retire_candidates:
                # Consume at most 1 hand entity per newly discarded matching code
                h_ret = h.clone(self._alloc_hyp_id(), h.parent_hypothesis_id)
                h_ret.parent_weights = list(h.parent_weights)
                h_ret.frame_log_likelihood = h.frame_log_likelihood
                h_ret.obs_to_entity = dict(h.obs_to_entity)
                h_ret.frame_events = list(h.frame_events)
                h_ret.frame_stats = dict(h.frame_stats)

                used_disc = dict(newly_discarded_codes)
                retired_any = False
                for eid in hand_retire_candidates:
                    ent_r = h_ret.entities[eid]
                    c = ent_r.pinned_code or ent_r.assigned_code
                    if c is not None and used_disc.get(c, 0) > 0:
                        ent_r.retired = True
                        used_disc[c] -= 1
                        retired_any = True
                        h_ret.frame_stats["retired"] += 1
                        h_ret.frame_events.append(
                            {
                                "type": "hand_tile_discarded",
                                "entity_id": eid,
                                "code": c,
                                "seat": 0,
                            }
                        )
                if retired_any:
                    h_ret.log_score += 1.65
                    h_ret.frame_log_likelihood += 1.65
                    h.log_score -= 0.75
                    h.frame_log_likelihood -= 0.75
                    final_children.append(h_ret)
                    final_children.append(h)
                    continue

            final_children.append(h)

        return final_children

    @staticmethod
    def _reconcile_occupancy(h, row, frame, t_ms):
        observed = set(h.obs_to_entity.values())
        recent = {}
        retire = set()
        for eid in sorted(observed):
            e = h.entities[eid]
            oid = e.active_obs_id
            if oid is not None:
                if oid in recent:
                    e.active_obs_id = None
                else:
                    recent[oid] = e
        for eid, e in h.entities.items():
            if eid in observed:
                continue
            if e.retired:
                retire.add(eid)
                continue
            nxt = recent.get(e.active_obs_id)
            if nxt is not None:
                e.active_obs_id = None
                if (
                    e.assigned_code
                    and e.assigned_code == nxt.assigned_code
                    and (e.zone == "hand" or e.zone == "river" and nxt.zone == "meld")
                ):
                    retire.add(eid)
            if e.zone == "hand" and t_ms - e.last_seen_ms > 3500:
                retire.add(eid)
            if e.assigned_code is None and t_ms - e.last_seen_ms > 1200:
                retire.add(eid)
        # A newly confirmed complete standing hand replaces stale, missing
        # slots. No code is taken from cached memory as a new observation.
        memory = row.get("memory") or {}
        held = [
            e
            for e in h.entities.values()
            if not e.retired and e.zone == "hand" and e.entity_id not in retire
        ]
        fresh = sum(e.entity_id in observed for e in held)
        limit = 14
        if (
            not memory.get("conflict")
            and (memory.get("turn") or {}).get("state") == "ready"
        ):
            expected = 14 - 3 * sum(g.get("seat") == 0 for g in memory.get("packs", []))
            if 2 <= expected <= 14 and fresh == expected:
                limit = expected
        if len(held) > limit:
            old = sorted(
                held,
                key=lambda e: (
                    e.entity_id in observed,
                    e.last_seen_ms,
                    e.code_prob,
                    e.entity_id,
                ),
            )
            retire.update(e.entity_id for e in old[: len(held) - limit])
        for eid in retire:
            del h.entities[eid]
        if retire:
            h.frame_stats["retired"] += len(retire)
            h.obs_to_entity = {
                i: j for i, j in h.obs_to_entity.items() if j not in retire
            }

    def _enforce_hard_invariants(self, hyp: _HypothesisState) -> bool:
        """Guarantee max 4 per code and valid zone/seat on every hypothesis."""
        counts: dict[str, list[int]] = {}
        for eid, ent in hyp.entities.items():
            if ent.retired:
                continue
            if ent.zone == "hand" and ent.seat != 0:
                return False
            if ent.zone not in ("hand", "river", "meld") or ent.seat not in VALID_SEATS:
                return False
            c = ent.pinned_code or ent.assigned_code
            if c is not None:
                if c not in VALID_CODE_SET:
                    ent.assigned_code = None
                    ent.pinned_code = None
                    continue
                counts.setdefault(c, []).append(eid)
        for c, eids in counts.items():
            if len(eids) > MAX_COPIES_PER_CODE:
                # Keep the 4 strongest entities; unassign excess and heavily penalize
                eids.sort(
                    key=lambda i: (
                        -hyp.entities[i].code_prob,
                        -hyp.entities[i].present_count,
                        hyp.entities[i].first_frame,
                        i,
                    )
                )
                for excess_eid in eids[MAX_COPIES_PER_CODE:]:
                    ent = hyp.entities[excess_eid]
                    ent.assigned_code = None
                    ent.pinned_code = None
                    hyp.log_score -= 4.0
                    hyp.frame_stats["max_count_conflicts"] += 1
        return True

    def _deduplicate_and_prune(
        self, candidates: list[_HypothesisState]
    ) -> list[_HypothesisState]:
        valid = [h for h in candidates if self._enforce_hard_invariants(h)]
        if not valid:
            return self._beam[:1]

        by_sig: dict[tuple[Any, ...], list[_HypothesisState]] = {}
        for h in valid:
            sig = h.structural_signature()
            by_sig.setdefault(sig, []).append(h)

        merged: list[_HypothesisState] = []
        for group in by_sig.values():
            group.sort(key=lambda x: (-x.log_score, x.hypothesis_id))
            winner = group[0]
            if len(group) > 1:
                scores = [g.log_score for g in group]
                lse = _log_sum_exp(scores)
                weights = _softmax_log_scores(scores)
                # Aggregate exact parent lineage weights across merged branches
                p_acc: dict[int, float] = {}
                for g, gw in zip(group, weights):
                    for pid, pw in g.parent_weights:
                        p_acc[pid] = p_acc.get(pid, 0.0) + gw * pw
                winner.log_score = lse
                if p_acc:
                    winner.parent_weights = sorted(
                        p_acc.items(), key=lambda x: (-x[1], x[0])
                    )
                    winner.parent_hypothesis_id = winner.parent_weights[0][0]
            merged.append(winner)

        merged.sort(key=lambda x: (-x.log_score, x.hypothesis_id))
        pruned = merged[: self.beam_width]

        # Re-center log_scores to prevent long-stream floating-point drift while preserving exact deltas
        top_score = pruned[0].log_score
        if abs(top_score) > 1e5:
            for h in pruned:
                h.log_score -= top_score
        return pruned

    # ---- Consensus Reliable Decision & Ambiguity Extraction ----

    def _extract_consensus_items_and_ambiguities(
        self,
        beam: Sequence[_HypothesisState],
        probs: Sequence[float],
        obs_list: Sequence[_FrameObs],
        plane_info: dict[str, Any],
        extra_ambiguities: Sequence[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        top_h = beam[0]

        # Compute multiplicity marginals P(count(zone, seat, code) >= m) across beam
        zsc_counts_per_h: list[dict[tuple[str, int, str], int]] = []
        # Also compute entity-identity marginal support across beam
        entity_code_support: dict[tuple[int, str], float] = {}
        obs_code_support: dict[tuple[int, str], float] = {}

        for h, p in zip(beam, probs):
            zsc: dict[tuple[str, int, str], int] = {}
            for ent in h.entities.values():
                if ent.retired:
                    continue
                c = ent.pinned_code or ent.assigned_code
                if c not in VALID_CODE_SET:
                    continue
                if ent.zone == "hand" and ent.seat != 0:
                    continue
                if (
                    ent.zone not in ("hand", "river", "meld")
                    or ent.seat not in VALID_SEATS
                ):
                    continue
                key = (ent.zone, ent.seat, c)
                zsc[key] = zsc.get(key, 0) + 1
                entity_code_support[(ent.entity_id, c)] = (
                    entity_code_support.get((ent.entity_id, c), 0.0) + p
                )
                if ent.active_obs_id is not None:
                    obs_code_support[(ent.active_obs_id, c)] = (
                        obs_code_support.get((ent.active_obs_id, c), 0.0) + p
                    )
            zsc_counts_per_h.append(zsc)

        # Group top hypothesis's resolved entities by (zone, seat, code)
        grouped: dict[tuple[str, int, str], list[_TileEntity]] = {}
        for ent in top_h.entities.values():
            if ent.retired:
                continue
            c = ent.pinned_code or ent.assigned_code
            if c not in VALID_CODE_SET:
                continue
            if ent.zone == "hand" and ent.seat != 0:
                continue
            if ent.zone not in ("hand", "river", "meld") or ent.seat not in VALID_SEATS:
                continue
            grouped.setdefault((ent.zone, ent.seat, c), []).append(ent)

        # Extract only items meeting BOTH entity/multiplicity marginal support AND code posterior!
        candidate_items: list[tuple[float, _TileEntity, str]] = []
        withheld_entities: list[tuple[_TileEntity, float, float]] = []

        for (zone, seat, code), ents in sorted(grouped.items()):
            # Order copies by strongest support / earliest established
            ents.sort(
                key=lambda e: (
                    -entity_code_support.get((e.entity_id, code), 0.0),
                    -e.code_prob,
                    e.first_frame,
                    e.entity_id,
                )
            )
            for copy_rank, ent in enumerate(ents, start=1):
                mult_support = sum(
                    p
                    for zsc, p in zip(zsc_counts_per_h, probs)
                    if zsc.get((zone, seat, code), 0) >= copy_rank
                )
                ent_support = entity_code_support.get((ent.entity_id, code), 0.0)
                if ent.active_obs_id is not None:
                    ent_support = max(
                        ent_support,
                        min(
                            mult_support,
                            obs_code_support.get((ent.active_obs_id, code), 0.0),
                        ),
                    )
                eff_support = min(mult_support, max(ent_support, probs[0]))
                if (
                    mult_support >= self.commit_support
                    and eff_support >= self.commit_support
                    and ent.code_prob >= self.commit_code_prob
                ):
                    candidate_items.append((eff_support, ent, code))
                else:
                    withheld_entities.append((ent, eff_support, mult_support))

        # Final hard global max-4 per code check on emitted items
        code_emitted: dict[str, int] = {}
        candidate_items.sort(
            key=lambda x: (-x[0], -x[1].code_prob, x[1].first_frame, x[1].entity_id)
        )
        items: list[dict[str, Any]] = []
        for eff_support, ent, code in candidate_items:
            if code_emitted.get(code, 0) >= MAX_COPIES_PER_CODE:
                continue
            code_emitted[code] = code_emitted.get(code, 0) + 1
            items.append(ent.to_item_dict(support=eff_support, include_extra=True))

        # Deterministic output ordering: seat, zone, entity_id
        zone_order = {"hand": 0, "meld": 1, "river": 2}
        items.sort(
            key=lambda d: (
                d["seat"],
                zone_order.get(d["zone"], 9),
                d["code"],
                d["entity_id"],
            )
        )

        # ---- Build rich, structured ambiguity list ----
        ambiguous: list[dict[str, Any]] = list(extra_ambiguities)
        seen_amb_keys: set[tuple[Any, ...]] = set()

        def _add_amb(rec: dict[str, Any], key: tuple[Any, ...]) -> None:
            if key not in seen_amb_keys:
                seen_amb_keys.add(key)
                ambiguous.append(rec)

        # 1) Unread / low-confidence entities in top hypothesis
        for ent in sorted(top_h.entities.values(), key=lambda e: e.entity_id):
            if ent.retired:
                continue
            c = ent.pinned_code or ent.assigned_code
            if c is None:
                top2 = ent.top_codes(k=2)
                if ent.code_obs_count == 0:
                    _add_amb(
                        {
                            "type": "unread_code",
                            "reason": "no_clear_face_reading_yet",
                            "entity_id": ent.entity_id,
                            "obs_id": ent.active_obs_id,
                            "zone": ent.zone,
                            "seat": ent.seat,
                            "occluded": ent.occluded,
                            "table_xy": [
                                round(ent.table_xy[0], 2),
                                round(ent.table_xy[1], 2),
                            ]
                            if ent.table_xy
                            else None,
                        },
                        ("unread_code", ent.entity_id),
                    )
                else:
                    _add_amb(
                        {
                            "type": "code_conflict"
                            if (len(top2) >= 2 and top2[1][1] >= 0.20)
                            else "low_confidence_code",
                            "reason": "insufficient_code_posterior",
                            "entity_id": ent.entity_id,
                            "obs_id": ent.active_obs_id,
                            "zone": ent.zone,
                            "seat": ent.seat,
                            "candidates": [tc for tc, _ in top2],
                            "probabilities": [round(tp, 4) for _, tp in top2],
                        },
                        ("code_uncertain", ent.entity_id),
                    )

        # 2) Withheld multi-candidate items (top hypothesis had a code, but beam split!)
        for ent, eff_sup, mult_sup in withheld_entities:
            top2 = ent.top_codes(k=2)
            # Check whether split is code_conflict or reentry_vs_new / existence split
            alt_codes: dict[str, float] = {}
            for h, p in zip(beam, probs):
                eh = h.entities.get(ent.entity_id)
                if eh is not None and not eh.retired:
                    ch = eh.pinned_code or eh.assigned_code
                    if ch:
                        alt_codes[ch] = alt_codes.get(ch, 0.0) + p
            if len(alt_codes) >= 2:
                sorted_ac = sorted(alt_codes.items(), key=lambda x: (-x[1], x[0]))
                _add_amb(
                    {
                        "type": "code_conflict",
                        "reason": "competing_hypotheses_disagree_on_code",
                        "entity_id": ent.entity_id,
                        "obs_id": ent.active_obs_id,
                        "zone": ent.zone,
                        "seat": ent.seat,
                        "candidates": [k for k, _ in sorted_ac],
                        "probabilities": [round(v, 4) for _, v in sorted_ac],
                    },
                    ("code_conflict", ent.entity_id),
                )
            else:
                _add_amb(
                    {
                        "type": "reentry_vs_new"
                        if mult_sup < self.commit_support
                        else "low_confidence_code",
                        "reason": "multi_hypothesis_support_below_commit_threshold",
                        "entity_id": ent.entity_id,
                        "obs_id": ent.active_obs_id,
                        "zone": ent.zone,
                        "seat": ent.seat,
                        "code": ent.pinned_code or ent.assigned_code,
                        "support": round(eff_sup, 4),
                        "multiplicity_support": round(mult_sup, 4),
                        "candidates": [tc for tc, _ in top2],
                    },
                    ("withheld", ent.entity_id),
                )

        # 3) Cross-hypothesis disagreements on current-frame observations (reentry_vs_new / association_conflict)
        if len(beam) >= 2 and probs[1] >= 0.12:
            for obs in obs_list:
                # Track whether hypotheses disagree on entity_id or total count for this observation
                mapping_modes: dict[str, float] = {}
                assigned_eids: dict[int | None, float] = {}
                for h, p in zip(beam, probs):
                    eid = h.obs_to_entity.get(obs.obs_idx)
                    assigned_eids[eid] = assigned_eids.get(eid, 0.0) + p
                    if eid is None:
                        mode = "clutter"
                    else:
                        ent_h = h.entities[eid]
                        mode = "new" if ent_h.present_count == 1 else f"existing:{eid}"
                    mapping_modes[mode] = mapping_modes.get(mode, 0.0) + p
                if len(mapping_modes) >= 2:
                    has_new = "new" in mapping_modes and mapping_modes["new"] >= 0.12
                    has_existing = any(
                        k.startswith("existing:") and v >= 0.12
                        for k, v in mapping_modes.items()
                    )
                    if has_new and has_existing:
                        amb_type = "reentry_vs_new"
                    elif len([k for k, v in mapping_modes.items() if v >= 0.12]) >= 2:
                        amb_type = "association_conflict"
                    else:
                        amb_type = None
                    if amb_type is not None:
                        _add_amb(
                            {
                                "type": amb_type,
                                "reason": "competing_association_hypotheses",
                                "obs_id": obs.obs_id,
                                "zone": obs.zone,
                                "seat": obs.seat,
                                "code": obs.code,
                                "modes": {
                                    k: round(v, 4)
                                    for k, v in sorted(
                                        mapping_modes.items(), key=lambda x: -x[1]
                                    )
                                },
                                "plane_valid": bool(plane_info.get("valid")),
                            },
                            (amb_type, obs.obs_idx),
                        )

        # 4) Explicit conflict events (max-4 violations, ID-jump conflicts, missing seat)
        for ev in top_h.frame_events:
            etype = ev.get("type")
            if etype in ("max_code_count_conflict", "id_jump_conflict"):
                _add_amb(
                    {
                        "type": etype,
                        "reason": etype,
                        "obs_id": ev.get("obs_id"),
                        "entity_id": ev.get("entity_id") or ev.get("new_entity_id"),
                        "code": ev.get("code"),
                        "zone": ev.get("zone"),
                        "seat": ev.get("seat"),
                    },
                    (etype, ev.get("obs_id"), ev.get("code")),
                )

        for obs in obs_list:
            if (
                obs.zone in PUBLIC_ZONES
                and obs.seat is None
                and obs.obs_idx not in top_h.obs_to_entity
            ):
                _add_amb(
                    {
                        "type": "missing_seat",
                        "reason": "public_tile_without_seat_or_anchor_match",
                        "obs_id": obs.obs_id,
                        "zone": obs.zone,
                        "code": obs.code,
                    },
                    ("missing_seat", obs.obs_idx),
                )

        if not plane_info.get("valid") and any(
            o.zone in PLANAR_ZONES for o in obs_list
        ):
            _add_amb(
                {
                    "type": "plane_degraded",
                    "reason": str(
                        plane_info.get("fallback_reason") or plane_info.get("status")
                    ),
                    "plane_status": plane_info.get("status"),
                },
                ("plane_degraded",),
            )

        return items, ambiguous

    # ---- Main Causal Step ----

    def step(self, row: dict[str, Any]) -> dict[str, Any]:
        """Process one causal observation frame without mutating `row` or historical snapshots."""
        if not isinstance(row, dict):
            raise TypeError("row must be a dict")

        frame_raw = row.get("frame")
        frame = (
            int(frame_raw)
            if isinstance(frame_raw, int) and not isinstance(frame_raw, bool)
            else ((self._last_frame + 1) if self._last_frame is not None else 0)
        )
        t_ms_raw = row.get("t_ms")
        t_ms = (
            float(t_ms_raw)
            if _is_finite_number(t_ms_raw)
            else (float(self._last_t_ms) if self._last_t_ms is not None else 0.0)
        )
        segment = row.get("segment")
        reset_flag = bool(row.get("reset", False))
        duplicate_flag = bool(row.get("duplicate", False))

        # Detect reset / segment switch / frame rewind
        need_reset = False
        reset_reason: str | None = None
        if reset_flag:
            need_reset = True
            reset_reason = "explicit_reset"
        elif self._last_frame is not None:
            if segment != self._current_segment:
                need_reset = True
                reset_reason = "segment_change"
            elif frame < self._last_frame:
                need_reset = True
                reset_reason = "frame_rewind"

        elapsed = t_ms - self._last_t_ms if self._last_t_ms is not None else 0.0
        if not need_reset and (elapsed < 0 or elapsed > 2000):
            need_reset = True
            reset_reason = "time_discontinuity"
        if need_reset:
            self._reset_internal()

        # Handle duplicate frame without double-counting evidence or mutating prior snapshots
        is_duplicate = duplicate_flag or (
            not need_reset
            and self._last_frame is not None
            and frame == self._last_frame
        )
        if is_duplicate and self._last_snapshot is not None:
            dup_snap = copy.deepcopy(self._last_snapshot)
            dup_snap["frame"] = frame
            dup_snap["t_ms"] = t_ms
            dup_snap["segment"] = segment
            dup_snap["reset"] = False
            dup_snap["reset_reason"] = None
            dup_snap["duplicate"] = True
            dup_snap["offline"] = False
            return dup_snap

        dt_ms = max(0.0, elapsed)
        df = max(1, frame - self._last_frame) if self._last_frame is not None else 1

        # Parse image size safely
        size_raw = row.get("size")
        img_size: tuple[float, float] | None = None
        if (
            isinstance(size_raw, (list, tuple))
            and len(size_raw) >= 2
            and _is_finite_number(size_raw[0])
            and _is_finite_number(size_raw[1])
            and float(size_raw[0]) > 0
            and float(size_raw[1]) > 0
        ):
            img_size = (float(size_raw[0]), float(size_raw[1]))

        raw_tiles = row.get("tiles")
        if not isinstance(raw_tiles, list):
            raw_tiles = []

        # 1. Table-plane registration on flat river/meld tiles only
        reference = self._plane_reg.reference_frame
        plane_info, proj_fn, inv_proj_fn = self._plane_reg.register(
            frame, raw_tiles, img_size
        )
        if reference is not None and reference != self._plane_reg.reference_frame:
            for h in self._beam:
                for entity in h.entities.values():
                    entity.table_xy = None
            plane_info["reanchored"] = True

        # 2. Extract relevant current-frame tile observations (strictly ignoring stale memory.items!)
        obs_list, extra_ambiguities, excluded_counts = self._parse_frame_observations(
            raw_tiles, plane_info, proj_fn
        )

        # 3. Expand beam hypotheses
        all_children: list[_HypothesisState] = []
        for parent in self._beam:
            all_children.extend(
                self._expand_parent_hypothesis(
                    parent=parent,
                    obs_list=obs_list,
                    plane_info=plane_info,
                    inv_proj_fn=inv_proj_fn,
                    img_size=img_size,
                    frame=frame,
                    t_ms=t_ms,
                    dt_ms=dt_ms,
                    df=df,
                )
            )

        # The camera tracker can re-use a number for a different tile. Do
        # not publish two active owners of one tracker ID. If the same tile
        # moved between zones, release its old occupancy. On an ID jump with
        # a different face retain the old entity, without the borrowed ID.
        for h in all_children:
            self._reconcile_occupancy(h, row, frame, t_ms)
        # 4. Enforce invariants, merge structurally equivalent states, prune to beam_width
        self._beam = self._deduplicate_and_prune(all_children)
        scores = [h.log_score for h in self._beam]
        probs = _softmax_log_scores(scores)
        top_score = scores[0]

        # 5. Consensus reliable items & structured ambiguities
        items, ambiguous = self._extract_consensus_items_and_ambiguities(
            self._beam, probs, obs_list, plane_info, extra_ambiguities
        )

        # 6. Build immutable, self-contained causal snapshot
        hypotheses_out: list[dict[str, Any]] = []
        for rank_idx, (h, p) in enumerate(zip(self._beam, probs), start=1):
            h_items = [
                ent.to_item_dict(support=p, include_extra=True)
                for ent in sorted(h.entities.values(), key=lambda e: e.entity_id)
                if not ent.retired
                and (ent.pinned_code or ent.assigned_code) in VALID_CODE_SET
                and (ent.zone != "hand" or ent.seat == 0)
            ]
            h_entities = [
                ent.to_entity_record()
                for ent in sorted(h.entities.values(), key=lambda e: e.entity_id)
                if not ent.retired
            ]
            hypotheses_out.append(
                {
                    "rank": rank_idx,
                    "hypothesis_id": int(h.hypothesis_id),
                    "parent_hypothesis_id": int(h.parent_hypothesis_id)
                    if h.parent_hypothesis_id is not None
                    else None,
                    "parent_weights": [
                        [int(pid), round(float(pw), 6)] for pid, pw in h.parent_weights
                    ],
                    "probability": round(float(p), 6),
                    "score": round(float(h.log_score), 6),
                    "delta_score": round(float(h.log_score - top_score), 6),
                    "item_count": len(h_items),
                    "unresolved_count": sum(
                        1
                        for ent in h.entities.values()
                        if not ent.retired
                        and (ent.pinned_code or ent.assigned_code) is None
                    ),
                    "items": h_items,
                    "entities": h_entities,
                    "obs_links": {
                        str(k): int(v) for k, v in sorted(h.obs_to_entity.items())
                    },
                    "evidence": {
                        "frame_log_likelihood": round(float(h.frame_log_likelihood), 4),
                        "matched": int(h.frame_stats["matched"]),
                        "spawned": int(h.frame_stats["spawned"]),
                        "clutter": int(h.frame_stats["clutter"]),
                        "occluded": int(h.frame_stats["occluded"]),
                        "retired": int(h.frame_stats["retired"]),
                        "id_switches": int(h.frame_stats["id_switches"]),
                        "code_conflicts": int(h.frame_stats["code_conflicts"]),
                        "max_count_conflicts": int(
                            h.frame_stats["max_count_conflicts"]
                        ),
                        "events": copy.deepcopy(h.frame_events),
                    },
                }
            )

        obs_summary = [
            {
                "obs_idx": o.obs_idx,
                "obs_id": o.obs_id,
                "zone": o.zone,
                "seat": o.seat,
                "code": o.code,
                "reliability": round(o.code_reliability, 4),
                "border": o.border,
                "state": o.state,
                "surface": o.surface,
                "table_xy": [round(o.table_xy[0], 2), round(o.table_xy[1], 2)]
                if o.table_xy
                else None,
            }
            for o in obs_list
        ]

        snapshot: dict[str, Any] = {
            "frame": frame,
            "t_ms": t_ms,
            "segment": segment,
            "reset": need_reset,
            "reset_reason": reset_reason,
            "duplicate": False,
            "offline": False,
            "dt_ms": round(dt_ms, 3),
            "items": items,
            "ambiguous": ambiguous,
            "hypotheses": hypotheses_out,
            "plane": plane_info,
            "observations_summary": obs_summary,
            "diagnostics": {
                "beam_size": len(hypotheses_out),
                "relevant_obs": len(obs_list),
                "excluded": dict(excluded_counts),
                "memory_items_reused": False,
            },
        }

        self._current_segment = segment
        self._last_frame = frame
        self._last_t_ms = t_ms
        self._last_snapshot = copy.deepcopy(snapshot)
        return snapshot


# ---------------------------------------------------------------------------
# Independent Offline Bidirectional Smoothing (`smooth`)
# ---------------------------------------------------------------------------


def _split_snapshot_segments(
    snapshots: Sequence[dict[str, Any]],
) -> list[tuple[int, int]]:
    if not snapshots:
        return []
    segments: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(snapshots)):
        cur = snapshots[i]
        prev = snapshots[i - 1]
        is_reset = bool(cur.get("reset", False))
        seg_changed = cur.get("segment") != prev.get("segment")
        f_cur = cur.get("frame")
        f_prev = prev.get("frame")
        rewound = (
            isinstance(f_cur, int)
            and isinstance(f_prev, int)
            and not bool(cur.get("duplicate", False))
            and f_cur < f_prev
        )
        if is_reset or seg_changed or rewound:
            segments.append((start, i - 1))
            start = i
    segments.append((start, len(snapshots) - 1))
    return segments


def _recompute_entity_full_code_posterior(
    obs_records: Sequence[tuple[int, str, float]],
) -> tuple[str | None, float, list[int], dict[str, float]]:
    """Compute exact full-segment Bayesian code posterior from distinct frame readings."""
    if not obs_records:
        return None, 0.0, [], {}
    code_ll = [0.0] * NUM_CODES
    read_counts: dict[str, int] = {}
    frames_by_code: dict[str, list[int]] = {}
    for frame_num, code, rel in obs_records:
        if code not in VALID_CODE_SET or rel <= 0.0:
            continue
        same_n = read_counts.get(code, 0)
        w = max(0.15, 1.0 / (1.0 + 0.30 * same_n))
        idx, m_ll, mm_ll = _code_obs_log_likelihood_vec(code, rel, weight=w)
        for i in range(NUM_CODES):
            code_ll[i] += m_ll if i == idx else mm_ll
        read_counts[code] = same_n + 1
        frames_by_code.setdefault(code, []).append(frame_num)

    if not read_counts:
        return None, 0.0, [], {}
    probs = _softmax_log_scores(code_ll)
    ranked = sorted(
        ((VALID_CODES[i], probs[i]) for i in range(NUM_CODES)),
        key=lambda x: (-x[1], x[0]),
    )
    best_code, best_prob = ranked[0]
    second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
    dist_map = {c: p for c, p in ranked[:3] if p >= 0.05}
    if best_prob >= DEFAULT_COMMIT_CODE_PROB and (best_prob - second_prob) >= 0.16:
        return (
            best_code,
            best_prob,
            sorted(set(frames_by_code.get(best_code, []))),
            dist_map,
        )
    return None, best_prob, [], dist_map


def _extract_smoothed_consensus_items(
    hyps: Sequence[dict[str, Any]],
    commit_support: float = DEFAULT_COMMIT_SUPPORT,
    commit_code_prob: float = DEFAULT_COMMIT_CODE_PROB,
) -> list[dict[str, Any]]:
    """Extract reliable consensus items from smoothed hypotheses obeying all safety invariants."""
    if not hyps:
        return []
    probs = [float(h.get("probability", 0.0)) for h in hyps]
    top_h = hyps[0]

    zsc_counts_per_h: list[dict[tuple[str, int, str], int]] = []
    ent_code_support: dict[tuple[int, str], float] = {}
    obs_code_support: dict[tuple[int, str], float] = {}

    for h, p in zip(hyps, probs):
        zsc: dict[tuple[str, int, str], int] = {}
        for ent in h.get("entities", []):
            if ent.get("retired"):
                continue
            code = _parse_valid_code(ent.get("assigned_code"))
            zone = _parse_zone(ent.get("zone"))
            seat = _parse_valid_seat(ent.get("seat"))
            if code is None or zone not in ("hand", "river", "meld") or seat is None:
                continue
            if zone == "hand" and seat != 0:
                continue
            key = (zone, seat, code)
            zsc[key] = zsc.get(key, 0) + 1
            eid = int(ent["entity_id"])
            ent_code_support[(eid, code)] = ent_code_support.get((eid, code), 0.0) + p
            oid = _parse_obs_id(ent.get("active_obs_id"))
            if oid is not None:
                obs_code_support[(oid, code)] = (
                    obs_code_support.get((oid, code), 0.0) + p
                )
        zsc_counts_per_h.append(zsc)

    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for ent in top_h.get("entities", []):
        if ent.get("retired"):
            continue
        code = _parse_valid_code(ent.get("assigned_code"))
        zone = _parse_zone(ent.get("zone"))
        seat = _parse_valid_seat(ent.get("seat"))
        if code is None or zone not in ("hand", "river", "meld") or seat is None:
            continue
        if zone == "hand" and seat != 0:
            continue
        grouped.setdefault((zone, seat, code), []).append(ent)

    cand_items: list[tuple[float, float, int, dict[str, Any], str]] = []
    for (zone, seat, code), ents in sorted(grouped.items()):
        ents.sort(
            key=lambda e: (
                -ent_code_support.get((int(e["entity_id"]), code), 0.0),
                -float(e.get("code_prob", 0.0)),
                int(e.get("first_frame", 0)),
                int(e["entity_id"]),
            )
        )
        for rank_k, ent in enumerate(ents, start=1):
            mult_sup = sum(
                p
                for zsc, p in zip(zsc_counts_per_h, probs)
                if zsc.get((zone, seat, code), 0) >= rank_k
            )
            eid = int(ent["entity_id"])
            e_sup = ent_code_support.get((eid, code), 0.0)
            oid = _parse_obs_id(ent.get("active_obs_id"))
            if oid is not None:
                e_sup = max(
                    e_sup, min(mult_sup, obs_code_support.get((oid, code), 0.0))
                )
            eff_sup = min(mult_sup, max(e_sup, probs[0]))
            cprob = float(ent.get("code_prob", 0.0))
            if (
                mult_sup >= commit_support
                and eff_sup >= commit_support
                and cprob >= commit_code_prob
            ):
                cand_items.append(
                    (eff_sup, cprob, int(ent.get("first_frame", 0)), ent, code)
                )

    cand_items.sort(key=lambda x: (-x[0], -x[1], x[2], int(x[3]["entity_id"])))
    code_emitted: dict[str, int] = {}
    out_items: list[dict[str, Any]] = []
    for eff_sup, cprob, _, ent, code in cand_items:
        if code_emitted.get(code, 0) >= MAX_COPIES_PER_CODE:
            continue
        code_emitted[code] = code_emitted.get(code, 0) + 1
        oid = _parse_obs_id(ent.get("active_obs_id"))
        eid = int(ent["entity_id"])
        item: dict[str, Any] = {
            "id": int(oid) if oid is not None else -eid,
            "zone": ent["zone"],
            "seat": int(ent["seat"]),
            "code": code,
            "frame": int(ent.get("last_seen_frame", 0)),
            "ms": float(ent.get("last_seen_ms", 0.0)),
            "entity_id": eid,
            "support": round(eff_sup, 4),
            "code_prob": round(cprob, 4),
            "occluded": bool(ent.get("occluded", False)),
            "id_switches": int(ent.get("id_switches", 0)),
            "offline_inferred": False,
        }
        if ent.get("table_xy") is not None:
            item["table_xy"] = list(ent["table_xy"])
        out_items.append(item)

    zone_order = {"hand": 0, "meld": 1, "river": 2}
    out_items.sort(
        key=lambda d: (
            d["seat"],
            zone_order.get(d["zone"], 9),
            d["code"],
            d["entity_id"],
        )
    )
    return out_items


def smooth(snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Independent offline bidirectional smoother over causal V20 snapshots.

    Properties:
      - Never modifies `snapshots` or any nested object inside it.
      - Returns a list of the exact same length with `"offline": True` on every entry.
      - Uses future frames ONLY within the same contiguous segment (never across resets).
      - Explicitly annotates every retrospective inference with `"posterior_evidence"`.
      - Preserves all domain safety invariants (valid codes, no other hands, max-4,
        never projects a tile backward before it physically existed).
    """
    if not isinstance(snapshots, list):
        raise TypeError("snapshots must be a list of snapshot dicts")
    if not snapshots:
        return []

    output: list[dict[str, Any]] = [copy.deepcopy(s) for s in snapshots]
    segments = _split_snapshot_segments(output)

    for seg_start, seg_end in segments:
        # ---- Pass 1: Forward-Backward Lineage Smoothing across the Beam DAG ----
        active_indices = [
            t
            for t in range(seg_start, seg_end + 1)
            if t == seg_start or not bool(output[t].get("duplicate", False))
        ]
        smooth_probs: dict[int, dict[int, float]] = {}
        lineage_support_frame: dict[tuple[int, int], int] = {}

        if active_indices:
            t_last = active_indices[-1]
            last_hyps = output[t_last].get("hypotheses", [])
            smooth_probs[t_last] = {
                int(h["hypothesis_id"]): float(h.get("probability", 0.0))
                for h in last_hyps
            }

            for k in range(len(active_indices) - 2, -1, -1):
                t = active_indices[k]
                t_next = active_indices[k + 1]
                cur_hyps = output[t].get("hypotheses", [])
                next_hyps = output[t_next].get("hypotheses", [])
                if not cur_hyps:
                    smooth_probs[t] = {}
                    continue

                cur_ids = {int(h["hypothesis_id"]) for h in cur_hyps}
                next_p_map = smooth_probs.get(t_next, {})
                back_mass: dict[int, float] = {hid: 0.0 for hid in cur_ids}
                matched_any = False

                for nh in next_hyps:
                    nhid = int(nh["hypothesis_id"])
                    np = next_p_map.get(nhid, float(nh.get("probability", 0.0)))
                    pweights = nh.get("parent_weights")
                    if not pweights and nh.get("parent_hypothesis_id") is not None:
                        pweights = [[int(nh["parent_hypothesis_id"]), 1.0]]
                    if not pweights:
                        continue
                    for pid_raw, pw_raw in pweights:
                        pid = int(pid_raw)
                        pw = float(pw_raw)
                        if pid in cur_ids and pw > 0.0:
                            back_mass[pid] += np * pw
                            matched_any = True
                            # Track future frame that strongly backed this parent
                            f_next = output[t_next].get("frame")
                            if np >= 0.65 and isinstance(f_next, int):
                                prev_f = lineage_support_frame.get((t, pid))
                                if prev_f is None or f_next < prev_f:
                                    lineage_support_frame[(t, pid)] = f_next

                total_back = sum(back_mass.values())
                if matched_any and total_back > 1e-12:
                    # Add tiny floor for pruned branches and renormalize
                    smoothed_t: dict[int, float] = {}
                    for h in cur_hyps:
                        hid = int(h["hypothesis_id"])
                        cp = float(h.get("probability", 0.0))
                        smoothed_t[hid] = back_mass[hid] / total_back + 1e-5 * cp
                    norm = sum(smoothed_t.values())
                    smooth_probs[t] = {hid: v / norm for hid, v in smoothed_t.items()}
                else:
                    smooth_probs[t] = {
                        int(h["hypothesis_id"]): float(h.get("probability", 0.0))
                        for h in cur_hyps
                    }

            # Fill duplicate frames with their preceding active frame's smoothed probs
            last_active_map: dict[int, float] = smooth_probs[active_indices[0]]
            for t in range(seg_start, seg_end + 1):
                if t in smooth_probs:
                    last_active_map = smooth_probs[t]
                else:
                    smooth_probs[t] = dict(last_active_map)

        # Apply smoothed probabilities & re-rank hypotheses for every frame in segment
        for t in range(seg_start, seg_end + 1):
            snap = output[t]
            hyps = snap.get("hypotheses", [])
            sp_map = smooth_probs.get(t, {})
            for h in hyps:
                hid = int(h["hypothesis_id"])
                h["causal_probability"] = float(h.get("probability", 0.0))
                h["probability"] = round(
                    float(sp_map.get(hid, h["causal_probability"])), 6
                )
            hyps.sort(
                key=lambda h: (
                    -float(h.get("probability", 0.0)),
                    int(h["hypothesis_id"]),
                )
            )
            for r_idx, h in enumerate(hyps, start=1):
                h["rank"] = r_idx

        # ---- Pass 2: Entity-Level Bidirectional Code Evidence Accumulation ----
        # Collect per-entity face readings across ALL non-duplicate frames of the segment
        # following the smoothed top hypothesis at each frame.
        entity_obs_readings: dict[int, list[tuple[int, str, float]]] = {}
        entity_first_frame: dict[int, int] = {}

        for t in active_indices:
            snap = output[t]
            frame_num = int(snap.get("frame", t))
            hyps = snap.get("hypotheses", [])
            if not hyps:
                continue
            top_h = hyps[0]
            obs_summary = snap.get("observations_summary", [])
            obs_by_idx = {int(o["obs_idx"]): o for o in obs_summary if "obs_idx" in o}
            obs_links = top_h.get("obs_links", {})

            for ent in top_h.get("entities", []):
                eid = int(ent["entity_id"])
                ff = int(ent.get("first_frame", frame_num))
                if eid not in entity_first_frame or ff < entity_first_frame[eid]:
                    entity_first_frame[eid] = ff

            for oidx_str, eid_raw in obs_links.items():
                eid = int(eid_raw)
                obs = obs_by_idx.get(int(oidx_str))
                if obs is None:
                    continue
                code = _parse_valid_code(obs.get("code"))
                rel = float(obs.get("reliability", 0.0))
                if code is not None and rel > 0.0:
                    entity_obs_readings.setdefault(eid, []).append(
                        (frame_num, code, rel)
                    )

        # Compute full-segment smoothed code posterior per entity
        entity_full_code: dict[int, tuple[str, float, list[int]]] = {}
        for eid, readings in entity_obs_readings.items():
            best_c, best_p, sup_frames, _ = _recompute_entity_full_code_posterior(
                readings
            )
            if best_c is not None:
                entity_full_code[eid] = (best_c, best_p, sup_frames)

        # ---- Pass 3: Reconstruct Each Smoothed Snapshot With Explicit Posterior Evidence ----
        for t in range(seg_start, seg_end + 1):
            snap = output[t]
            causal_snap = snapshots[t]
            frame_num = int(snap.get("frame", t))
            hyps = snap.get("hypotheses", [])
            posterior_evidence: list[dict[str, Any]] = []

            # Record lineage resolution if future frames substantially shifted hypothesis posteriors
            causal_hyps = causal_snap.get("hypotheses", [])
            if hyps and causal_hyps:
                causal_top_id = int(causal_hyps[0]["hypothesis_id"])
                smooth_top_id = int(hyps[0]["hypothesis_id"])
                smooth_top_p = float(hyps[0]["probability"])
                causal_p_of_winner = float(hyps[0].get("causal_probability", 0.0))
                if (
                    smooth_top_id != causal_top_id
                    or (smooth_top_p - causal_p_of_winner) >= 0.18
                ):
                    later_frames = [
                        int(output[u].get("frame", u))
                        for u in range(t + 1, seg_end + 1)
                        if not bool(output[u].get("duplicate", False))
                    ]
                    key_f = lineage_support_frame.get((t, smooth_top_id))
                    sup_fs = (
                        [key_f]
                        if (key_f is not None and key_f > frame_num)
                        else later_frames[:3]
                    )
                    if sup_fs:
                        posterior_evidence.append(
                            {
                                "type": "lineage_resolved",
                                "causal_top_hypothesis_id": causal_top_id,
                                "smoothed_top_hypothesis_id": smooth_top_id,
                                "causal_probability": round(causal_p_of_winner, 4),
                                "smoothed_probability": round(smooth_top_p, 4),
                                "supporting_frames": sup_fs,
                            }
                        )

            # Propagate future entity code resolutions ONLY to entities already existing at frame_t
            entity_future_notes: dict[int, dict[str, Any]] = {}
            for h in hyps:
                # Enforce max-4 inside each hypothesis as we apply retrospective code updates
                code_counts: dict[str, int] = {}
                for ent in h.get("entities", []):
                    c_cur = _parse_valid_code(ent.get("assigned_code"))
                    if c_cur is not None and not ent.get("retired"):
                        code_counts[c_cur] = code_counts.get(c_cur, 0) + 1

                for ent in h.get("entities", []):
                    if ent.get("retired"):
                        continue
                    eid = int(ent["entity_id"])
                    # STRICT SAFETY: never back-project an entity before it existed!
                    if int(ent.get("first_frame", frame_num)) > frame_num:
                        continue
                    full_info = entity_full_code.get(eid)
                    if full_info is None:
                        continue
                    full_c, full_p, sup_frames = full_info
                    future_frames = [f for f in sup_frames if f > frame_num]
                    if not future_frames:
                        continue

                    old_c = _parse_valid_code(ent.get("assigned_code"))
                    old_p = float(ent.get("code_prob", 0.0))
                    if old_c == full_c and old_p >= DEFAULT_COMMIT_CODE_PROB:
                        continue

                    # Check max-4 constraint before assigning full_c
                    available_count = code_counts.get(full_c, 0) - (
                        1 if old_c == full_c else 0
                    )
                    if available_count >= MAX_COPIES_PER_CODE:
                        continue
                    if old_c is not None and old_c != full_c:
                        code_counts[old_c] = max(0, code_counts.get(old_c, 0) - 1)
                    if old_c != full_c:
                        code_counts[full_c] = code_counts.get(full_c, 0) + 1

                    ent["assigned_code"] = full_c
                    ent["code_prob"] = round(full_p, 4)
                    if eid not in entity_future_notes:
                        ev_type = (
                            "future_code_resolution"
                            if old_c is None
                            else "future_code_correction"
                        )
                        entity_future_notes[eid] = {
                            "type": ev_type,
                            "entity_id": eid,
                            "zone": ent.get("zone"),
                            "seat": ent.get("seat"),
                            "causal_code": old_c,
                            "smoothed_code": full_c,
                            "smoothed_code_prob": round(full_p, 4),
                            "supporting_frames": future_frames,
                        }

            # Re-extract smoothed consensus items
            smoothed_items = _extract_smoothed_consensus_items(hyps)
            causal_items = causal_snap.get("items", [])
            causal_by_eid = {
                int(it["entity_id"]): it for it in causal_items if "entity_id" in it
            }

            # Annotate every offline-inferred / revised item with exact posterior evidence
            resolved_eids: set[int] = set()
            for item in smoothed_items:
                eid = int(item["entity_id"])
                c_item = causal_by_eid.get(eid)
                note = entity_future_notes.get(eid)
                if note is not None and (
                    c_item is None or c_item.get("code") != item["code"]
                ):
                    item["offline_inferred"] = True
                    item["posterior_evidence"] = dict(note)
                    posterior_evidence.append(dict(note))
                    resolved_eids.add(eid)
                elif c_item is None:
                    # Resolved via backward lineage smoothing (e.g. reentry_vs_new disambiguated later!)
                    lin_evs = [
                        pe
                        for pe in posterior_evidence
                        if pe.get("type") == "lineage_resolved"
                    ]
                    sup_fs = (
                        lin_evs[0]["supporting_frames"]
                        if lin_evs
                        else [
                            int(output[u].get("frame", u))
                            for u in range(t + 1, seg_end + 1)
                            if not bool(output[u].get("duplicate", False))
                        ][:3]
                    )
                    lin_note = {
                        "type": "lineage_item_resolved",
                        "entity_id": eid,
                        "zone": item["zone"],
                        "seat": item["seat"],
                        "code": item["code"],
                        "supporting_frames": sup_fs,
                    }
                    item["offline_inferred"] = True
                    item["posterior_evidence"] = lin_note
                    posterior_evidence.append(lin_note)
                    resolved_eids.add(eid)
                else:
                    item["offline_inferred"] = False

            # Filter out ambiguities that were cleanly resolved by offline smoothing
            remaining_amb: list[dict[str, Any]] = []
            resolved_amb_count = 0
            lineage_decisive = (
                bool(hyps) and float(hyps[0].get("probability", 0.0)) >= 0.85
            )
            for amb in snap.get("ambiguous", []):
                if not isinstance(amb, dict):
                    remaining_amb.append(amb)
                    continue
                atype = amb.get("type")
                aeid = amb.get("entity_id")
                if (
                    aeid is not None
                    and int(aeid) in resolved_eids
                    and atype
                    in (
                        "unread_code",
                        "low_confidence_code",
                        "code_conflict",
                        "reentry_vs_new",
                    )
                ):
                    resolved_amb_count += 1
                    continue
                if (
                    lineage_decisive
                    and atype in ("reentry_vs_new", "association_conflict")
                    and posterior_evidence
                ):
                    resolved_amb_count += 1
                    continue
                remaining_amb.append(amb)

            snap["offline"] = True
            snap["items"] = smoothed_items
            snap["ambiguous"] = remaining_amb
            snap["posterior_evidence"] = posterior_evidence
            snap["offline_changed"] = bool(posterior_evidence) or (
                resolved_amb_count > 0
            )
            snap["causal_item_count"] = len(causal_items)

    return output


# ---------------------------------------------------------------------------
# Stream I/O & CLI
# ---------------------------------------------------------------------------


def _open_jsonl(path: Path):
    """Open plain .jsonl or gzip-compressed .jsonl.gz transparently."""
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    with open(path, "rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with _open_jsonl(p) as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def run_stream(
    rows: Iterable[dict[str, Any]],
    *,
    offline: bool = False,
    beam_width: int = DEFAULT_BEAM_WIDTH,
) -> dict[str, Any]:
    engine = V20(beam_width=beam_width)
    causal_snapshots = [engine.step(row) for row in rows]
    final_snapshots = smooth(causal_snapshots) if offline else causal_snapshots
    return {
        "version": "v20",
        "mode": "offline" if offline else "causal",
        "offline": bool(offline),
        "frame_count": len(final_snapshots),
        "snapshots": final_snapshots,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="V20 probabilistic multi-hypothesis Mahjong tile estimator (.jsonl / .jsonl.gz -> JSON)."
    )
    parser.add_argument(
        "input",
        help="Input observation stream path (.jsonl or .jsonl.gz).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output JSON file path (default: stdout).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=False,
        help="Explicitly run independent offline bidirectional smoothing after causal pass.",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=DEFAULT_BEAM_WIDTH,
        help=f"Maximum hypothesis beam width (default: {DEFAULT_BEAM_WIDTH}).",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=None,
        help="Optional JSON indentation spaces.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    rows = load_jsonl(args.input)
    result = run_stream(rows, offline=args.offline, beam_width=args.beam_width)
    payload = json.dumps(
        result, allow_nan=False, ensure_ascii=False, indent=args.indent
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    else:
        sys.stdout.write(payload + "\n")
    return 0


__all__ = [
    "MAX_COPIES_PER_CODE",
    "V20",
    "VALID_CODES",
    "load_jsonl",
    "main",
    "run_stream",
    "smooth",
]


if __name__ == "__main__":
    raise SystemExit(main())

"""V04. Classify a set of detected quadrilaterals in the wearer's coordinate system."""

from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parent / "weights" / "regions.npz"
ZONES = ("hand", "river", "meld", "wall", "moving")
SEATS = ("本人", "右家", "对家", "左家")


def geometry(q, back, width, height):
    """B x N x 4 x 2. Invariant to starting corner and winding. No class codes or game data."""
    centre = q.mean(2)
    edges = np.roll(q, -1, axis=2) - q
    ab = (edges[:, :, :2] - edges[:, :, 2:]) * 0.5 * (1152 / width)
    length = np.maximum(0.1, np.linalg.norm(ab, axis=-1))
    ux, uy = np.moveaxis(ab / length[:, :, :, None], -1, 0)
    c = ux * ux - uy * uy
    s = 2 * ux * uy
    area = np.abs(ab[:, :, 0, 0] * ab[:, :, 1, 1] - ab[:, :, 0, 1] * ab[:, :, 1, 0])
    xy = (centre - [width / 2, height / 2]) * (4 / width)
    L = (length - 34) / 17

    def orient(v):
        return np.where(
            c[:, :, 0] >= c[:, :, 1], v[:, :, 0] - v[:, :, 1], v[:, :, 1] - v[:, :, 0]
        )

    return np.clip(
        np.dstack(
            [
                xy,
                np.float32(back) * 2 - 1,
                (area**0.5 - 28) / 14,
                (length.prod(2) - area) / 300,
                L.mean(2),
                orient(L),
                c.mean(2),
                s.mean(2),
                orient(c),
                orient(s),
                (L * c).mean(2),
                (L * s).mean(2),
                (2 * c * c - 1).mean(2),
                (2 * c * s).mean(2),
            ]
        ),
        -4,
        4,
    ).astype(np.float32)


class Regions:
    def __init__(self, weights=WEIGHTS):
        with np.load(weights, allow_pickle=False) as f:
            self.params = {k: f[k] for k in f}

    def forward(self, x):
        def layer(n, z):
            return np.maximum(0, z @ self.params["w" + n] + self.params["b" + n])

        def context(local):
            scene = np.concatenate([local.mean(0), local.max(0)])
            return np.column_stack(
                [x, local, np.broadcast_to(scene, (len(x), len(scene)))]
            )

        a = layer("1", layer("0", x))
        b = layer("3", layer("2", context(a)))
        c = layer("5", layer("4", context(b)))
        y = c @ self.params["w6"] + self.params["b6"]
        prob = np.exp(y[:, :14] - y[:, :14].max(1, keepdims=True))
        return prob / prob.sum(1, keepdims=True), y[:, 14:] * 35

    def describe(self, tiles, size):
        if not tiles:
            return []
        q = np.float32([[t["quad"] for t in tiles]])
        back = np.array([[t["surface"] == "back" for t in tiles]])
        prob, xy = self.forward(geometry(q, back, *size)[0])
        return [(p, v) for p, v in zip(prob, xy)]


def region(p):
    groups = np.array([p[:4].sum(), p[4:8].sum(), p[8:12].sum(), p[12], p[13]])
    k = int(groups.argmax())
    score = float(groups[k])
    zone = ZONES[k] if score >= 0.54 else "unknown"
    seat = None
    seat_score = None
    if zone in ("hand", "river", "meld"):
        a = p[k * 4 : k * 4 + 4] / score
        seat_score = float(a.max())
        if seat_score >= 0.66:
            seat = int(a.argmax())
    return {
        "zone": zone,
        "seat": seat,
        "zone_score": round(score, 4),
        "seat_score": round(seat_score, 4) if seat_score is not None else None,
    }

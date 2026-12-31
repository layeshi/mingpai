"""Companion C3. Train an 11-channel stride-four quad detector on the host.

The cached bank stores only JPEG pixels, geometry and visibility. No tracks,
face identities, events or labels from development games enter the model.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from brain.vision.companion import train_faces_v24 as common
from brain.vision.companion import vision_v24 as vision

SIZE, STRIDE = 320, 4
GRID = SIZE // STRIDE
LOCAL = np.mgrid[-2:3, -2:3].reshape(2, -1)[::-1].T.astype(np.int32)
THRESHOLDS = (.35, .42, .48, .54)


def FinderV24():
    """Construct the three-scale residual FPN. Inputs are multiples of 16."""
    import torch
    from torch import nn

    def conv(a, b, kernel=3, stride=1, activate=True):
        layers = [nn.Conv2d(a, b, kernel, stride, kernel//2, bias=False), nn.BatchNorm2d(b)]
        if activate:
            layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    class ResBlock(nn.Module):
        def __init__(self, a, b, stride=1):
            super().__init__()
            self.path = nn.Sequential(conv(a, b, stride=stride), conv(b, b, activate=False))
            self.skip = (nn.Identity() if a == b and stride == 1
                         else conv(a, b, 1, stride, False))
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.path(x) + self.skip(x))

    class FPN(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(conv(3, 32, stride=2), ResBlock(32, 32))
            self.c2 = nn.Sequential(ResBlock(32, 64, 2), ResBlock(64, 64))
            self.c3 = nn.Sequential(ResBlock(64, 96, 2), ResBlock(96, 96), ResBlock(96, 96))
            self.c4 = nn.Sequential(ResBlock(96, 128, 2), ResBlock(128, 128), ResBlock(128, 128))
            self.p4 = conv(128, 96, 1)
            self.lat3 = conv(96, 96, 1, activate=False)
            self.lat2 = conv(64, 96, 1, activate=False)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.p3, self.p2 = conv(96, 96), conv(96, 96)
            self.head = nn.Sequential(ResBlock(96, 96), conv(96, 64), nn.Conv2d(64, 11, 1))
            with torch.no_grad():
                self.head[-1].bias[0] = -3.

        def forward(self, x):
            c2 = self.c2(self.stem(x))
            c3 = self.c3(c2)
            p4 = self.p4(self.c4(c3))
            p3 = self.p3(self.up(p4) + self.lat3(c3))
            return self.head(self.p2(self.up(p3) + self.lat2(c2)))

    return FPN()


def select_frames(count, actions, viewer, rng, amount=28):
    """Sample distinct landings and reaches, then fill with diverse other times."""
    weights = np.ones(count, np.float64)
    weights[:round(count*.2)] *= .25
    for e in actions:
        own = e["seat"] == viewer
        high = (e["action"] in ("CHI", "PENG", "GANG", "BU", "UPGRADE")
                or (own and e["action"] == "DRAW") or (not own and e["action"] == "PLAY"))
        end = round(e["end"] * 5)
        weights[max(0, end-4):end+3] += 5 if high else 1
        if high:
            weights[max(0, end-1):end+2] += 8
    # Weighted random permutation without replacement, with a short cooldown.
    keys = np.log(np.maximum(1e-12, np.random.default_rng(rng.getrandbits(64)).random(count)))
    chosen = set()
    order = np.argsort(-keys / weights).tolist()
    for gap in (4, 1):
        for i in order:
            if all(abs(i-j) >= gap for j in chosen):
                chosen.add(i)
                if len(chosen) == amount:
                    return chosen
    return chosen


def extract_frames(job, folder, rng, smoke):
    count, actions = common.events(job)
    selected = select_frames(count, actions, job["viewer"], rng, 4 if smoke else 28)
    landings = [(round(e["end"]*5), set(e["tiles"])) for e in actions if e["action"] == "PLAY"]
    rows = []
    for f, im, tiles in common.video_samples(job, count, selected):
        recent = {i for end, ids in landings if -1 <= f-end <= 4 for i in ids}
        objects = []
        for t in tiles:
            if t["surface"] not in ("face", "back") or t["visible"] / 80 < .22:
                continue
            zone = t["zone"]
            if zone == "hand" and t["seat"] == job["viewer"]:
                zone = "viewer"
            if zone == "river" and t["id"] in recent:
                zone = "landing"
            objects.append([t["quad_px"], int(t["surface"] == "back"), t["visible"], zone])
        if not cv2.imwrite(str(folder / f"{f}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError("cannot write frame bank")
        rows.append([f, objects])
    (folder / "labels.json").write_text(json.dumps(rows, separators=(",", ":")))


@dataclass
class Frame:
    jpeg: np.ndarray
    q: np.ndarray
    back: np.ndarray
    visible: np.ndarray
    zones: np.ndarray
    focus: list

    def image(self):
        im = cv2.imdecode(self.jpeg, cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError("damaged JPEG")
        return im


def prepare(jpeg, objects):
    q = np.asarray([o[0] for o in objects], np.float32).reshape(-1, 4, 2)
    back = np.float32([o[1] for o in objects])
    visible = np.float32([o[2] for o in objects]) / 80
    zones = np.array([o[3] for o in objects], dtype=str)
    centers = q.mean(1)
    focus = []
    for zone, weight in (("viewer", 5), ("meld", 3), ("landing", 4), ("river", 2)):
        group = centers[zones == zone]
        if len(group):
            focus.extend([group] * weight)
    if len(q):
        focus.extend([centers] * 3)
        # Dense rows with small or partially obscured objects.
        delta = centers[:, None] - centers
        dense = ((delta**2).sum(-1) < 55**2).sum(1) >= 4
        if dense.any():
            focus.extend([centers[dense]] * 2)
    return Frame(jpeg, q, back, visible, zones, focus)


def load_bank(paths):
    data = []
    for folder in paths:
        for f, objects in json.loads((folder / "labels.json").read_bytes()):
            data.append(prepare(np.fromfile(folder / f"{int(f)}.jpg", np.uint8), objects))
    return data


def still_bank(walls):
    data = []
    for _, row in common.stills(walls):
        objects = [[t["quad"], int(t["surface"] == "back"), t["visible"], "still"]
                   for t in row["objects"]]
        data.append(prepare(np.fromfile(common.V07 / (row["name"] + ".jpg"), np.uint8), objects))
    return data


def eligible(q, visible, width, height):
    center = q.mean(1)
    a, b = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
    area = .5 * np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0])
    return ((center >= 0) & (center < [width, height])).all(1) & (area >= 75) & (visible >= .22)


def targets(q, back, visible):
    """Nearest object owns a shared grid cell. Back quads have opposite winding."""
    y = np.zeros((GRID, GRID, 11), np.float32)
    use = eligible(q, visible, SIZE, SIZE)
    if not use.any():
        return y
    q, back, visible = q[use], back[use], visible[use]
    q[back > 0] = q[back > 0, ::-1]
    centers = q.mean(1)
    cells = (centers[:, None] // STRIDE).astype(np.int32) + LOCAL
    pixels = (cells.astype(np.float32) + .5) * STRIDE
    d2 = ((pixels - centers[:, None]) ** 2).sum(-1)
    heat = np.exp(-d2 / 16)
    heat /= heat.max(1, keepdims=True)
    i, j = np.nonzero(((cells >= 0) & (cells < GRID)).all(-1))
    x, z = cells[i, j].T
    # Explicitly choose a unique winner; repeated advanced indices have
    # undefined write order in NumPy.
    index = z * GRID + x
    order = np.lexsort((d2[i, j], index))
    take = order[np.r_[True, np.diff(index[order]) != 0]]
    i, j, x, z = i[take], j[take], x[take], z[take]
    y[z, x, 0] = heat[i, j]
    y[z, x, 1:9] = ((q[i] - pixels[i, j, None]) / 24).reshape(-1, 8)
    y[z, x, 9] = back[i]
    y[z, x, 10] = visible[i] >= .72
    return y


def example(frame, im, rng):
    h, w = im.shape[:2]
    if frame.focus and rng.random() < .9:
        x, y = rng.choice(rng.choice(frame.focus))
        focus = (float(x)+rng.uniform(-85, 85), float(y)+rng.uniform(-85, 85))
    else:
        focus = rng.uniform(0, w), rng.uniform(0, h)
    angle = rng.uniform(-12, 12) if rng.random() < .75 else rng.uniform(-180, 180)
    if rng.random() < .25:
        angle += rng.choice((90, 180, 270))
    m = cv2.getRotationMatrix2D(focus, angle, rng.uniform(.72, 1.35)).astype(np.float32)
    m[:, 2] += SIZE/2 - np.float32(focus)
    crop = cv2.warpAffine(im, m, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
    q = frame.q @ m[:, :2].T + m[:, 2]
    return common.lighting(crop, rng), targets(q, frame.back, frame.visible)


def finder_batches(args, videos, stills):
    def batch(step):
        rng = random.Random(args.seed + step)
        x = np.empty((args.batch, SIZE, SIZE, 3), np.uint8)
        y = np.empty((args.batch, GRID, GRID, 11), np.float32)
        # Two independently focused crops amortize each JPEG decode.
        for j in range(0, args.batch, 2):
            frame = rng.choice(stills if rng.random() < .14 else videos)
            image = frame.image()
            for k in range(j, min(args.batch, j+2)):
                x[k], y[k] = example(frame, image, rng)
        return x, y
    return batch


def objective(pred, y):
    import torch
    from torch.nn import functional as F

    p = pred.permute(0, 2, 3, 1)
    gt, heat = y[..., 0], p[..., 0]
    weight = gt.square()
    bce = F.binary_cross_entropy_with_logits
    detection = bce(heat, gt, reduction="none") * (heat.sigmoid() - gt).square()
    corners, truth = p[..., 1:9], y[..., 1:9]
    losses = [F.smooth_l1_loss(corners, torch.roll(truth, i, -1) if i else truth,
                               reduction="none", beta=.06).mean(-1) for i in range(0, 8, 2)]
    geometry = torch.stack(losses).amin(0)
    surface = bce(p[..., 9], y[..., 9], reduction="none")
    clear = bce(p[..., 10], y[..., 10], reduction="none")
    return (detection + weight * (2.25*geometry + .25*surface + .22*clear)).sum() / weight.sum().clamp(min=1)


def match_frame(frame, detections):
    """Score-ordered one-to-one convex IoU >= .5. Return reusable matches for all cuts."""
    mask = eligible(frame.q, frame.visible, 1024, 576)
    truth = frame.q[mask]
    zones = frame.zones[mask].tolist()
    areas = np.array([cv2.contourArea(q) for q in truth])
    lo, hi = truth.min(1), truth.max(1)
    free = np.ones(len(truth), bool)
    result = []
    for q, score, _, _ in detections:
        area = cv2.contourArea(q)
        candidates = np.flatnonzero(free & (hi > q.min(0)).all(1) & (lo < q.max(0)).all(1))
        best, idx = 0., None
        for i in candidates:
            intersection = cv2.intersectConvexConvex(q, truth[i])[0]
            iou = intersection / max(1e-6, area+areas[i]-intersection)
            if iou >= .5 and iou > best:
                best, idx = iou, i
        if idx is None:
            result.append((score, None, 0.))
        else:
            free[idx] = False
            ref = truth[idx]
            if frame.back[mask][idx]:
                ref = ref[::-1]
            distances = np.linalg.norm(q[:, None] - ref, axis=-1)
            err = min(distances[np.arange(4), (np.arange(4)+j) % 4].mean() for j in range(4))
            result.append((score, zones[idx], float(err)))
    return zones, result


def sweep(matches):
    total, counts = Counter(), {t: Counter() for t in THRESHOLDS}
    for zones, detections in matches:
        total.update(zones)
        for score, zone, err in detections:
            for threshold, stats in counts.items():
                if score >= threshold:
                    stats["predicted"] += 1
                    if zone is not None:
                        stats["tp"] += 1
                        stats["err"] += err
                        stats[zone] += 1
    report = {}
    for cut, stats in counts.items():
        def recall(*keys):
            n = sum(total[k] for k in keys)
            return sum(stats[k] for k in keys)/n if n else None

        tp = stats["tp"]
        report[cut] = dict(overall_f1=2*tp / max(1, total.total()+stats["predicted"]),
                           hand_recall=recall("viewer", "hand"), viewer_recall=recall("viewer"),
                           river_recall=recall("river", "landing"), meld_recall=recall("meld"),
                           mean_corner_err_px=stats["err"]/tp if tp else None,
                           matches=tp, predictions=stats["predicted"], targets=total.total())

    def rank(cut):
        m = report[cut]
        return (m["overall_f1"], min(m["hand_recall"] or 0, m["river_recall"] or 0), -cut)
    return max(THRESHOLDS, key=rank), report


def calibrate(net, frames, device):
    import torch

    def measurements():
        with torch.no_grad():
            for i in range(0, len(frames), 4):
                batch = frames[i:i+4]
                x = vision.normalize_bgr([f.image() for f in batch])
                output = net(torch.from_numpy(x).to(device)).cpu().numpy()
                if not np.isfinite(output).all():
                    raise ValueError("nonfinite finder logits")
                for frame, pred in zip(batch, output, strict=True):
                    items = vision.decode_proposals(pred, min(THRESHOLDS), (1024, 576))
                    yield match_frame(frame, items)
    return sweep(measurements())


def train(args):
    device = common.setup(args)
    walls, jobs = common.load_splits()
    paths, cal_paths = common.prepare_cache(args, jobs, extract_frames)
    training, calibration = load_bank(paths), load_bank(cal_paths)
    extra = still_bank(walls)
    print("video, still, calibration frames", len(training), len(extra), len(calibration), flush=True)
    net = FinderV24()
    common.train_steps(net, args, device, finder_batches(args, training, extra), objective)
    threshold, metrics = calibrate(net, calibration, device)
    common.export_checked(net, args, "finder_v24", walls, metrics[threshold], threshold=threshold,
                          threshold_sweep=metrics, train_frames=len(training),
                          calibration_frames=len(calibration), sampled_train_walls=[p.name for p in paths])


if __name__ == "__main__":
    train(common.options("finder_v24", 3200, 24))

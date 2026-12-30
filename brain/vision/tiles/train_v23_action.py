"""V23.2 masked causal action windows. Run as a script or with python -m.

Labels and physical IDs are offline-only. Additional studio quads can only
redact pixels missed by the detector. Geometry channels and registration
use the detector, never the studio tracks, event labels or camera pose.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections import deque
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from brain.vision.tiles import action_spotter as legacy
from brain.vision.tiles import train_v23_strip as common
from brain.vision.tiles.train_v23_strip import labels, nn, torch

T, H, W = 9, 64, 96
SHAPE = (T + T - 1 + T + 4, H, W)
HEADS = ("actor_seat", "action_type", "source_zone", "target_zone", "contact_offset")
ACTIONS = (
    "none",
    "discard",
    "claim_river_to_meld",
    "contribute_hand_to_meld",
    "draw",
    "hu",
    "rearrange",
)
ZONES = ("none", "hand", "river", "meld", "wall")
ROUTES = np.array([(0, 0), (1, 2), (2, 3), (1, 3), (4, 1), (1, 1), (1, 1)])
NONE = [4, 0, 0, 0, 0]


def face_mask(shape, tiles, extra_faces=()):
    """Exact union (including edge-clipped quads), before any filtering/resizing."""
    mask = np.zeros(shape[:2], np.uint8)
    for q in itertools.chain((t["quad"] for t in tiles), extra_faces):
        poly = np.asarray(q, np.float32)
        if poly.shape != (4, 2) or not np.isfinite(poly).all():
            raise ValueError("invalid redaction quad")
        cv2.fillConvexPoly(mask, np.rint(poly).astype(np.int32), 255)
    return mask


def frame_masks(image, row, extra_faces=()):
    tiles = row["tiles"]
    mask = face_mask(image.shape, tiles, extra_faces)
    # Pad the exact mask to cover antialiased ink. V22 also removes a 20%
    # halo around detector quads before taking filled exterior hand contours.
    clean = cv2.bitwise_and(
        image, image, mask=cv2.bitwise_not(cv2.dilate(mask, np.ones((3, 3), np.uint8)))
    )
    hand = legacy.silhouette(clean, tiles)
    geometry = face_mask(image.shape, tiles)
    return np.stack(
        [cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) for m in (hand, geometry)]
    )


def seat_priors():
    y, x = np.mgrid[0:H, 0:W]
    x, y = (x + 0.5) / W - 0.5, (y + 0.5) / H - 0.5
    nearest = np.argmax(np.stack([y, x, -y, -x]), axis=0)
    return np.uint8(np.arange(4)[:, None, None] == nearest) * 255


PRIORS = seat_priors()


def align_window(window, size):
    """Direct old->end local fits. Never propagate a bad transform through time."""
    if len(window) != T:
        raise ValueError("expected nine frames")
    w, h = size
    scale = np.diag([W / w, H / h, 1.0])
    inverse = np.diag([w / W, h / H, 1.0])
    aligned = []
    for masks, points in window[:-1]:
        reg = common.register(points, window[-1][1])
        if reg.registration_valid:
            matrix = scale @ reg.H @ inverse
            masks = np.stack([cv2.warpPerspective(m, matrix, (W, H)) for m in masks])
        aligned.append(masks)
    return np.concatenate([*aligned, window[-1][0]], axis=0)


def channels(aligned, rng=None):
    hand, geometry = aligned[::2], aligned[1::2]
    motion = np.abs(np.diff(hand.astype(np.int16), axis=0)).astype(np.uint8)
    return np.concatenate((hand, motion, geometry, PRIORS))


def action_tensor(images, rows):
    """Reference preprocessing for a complete detector window, CHW uint8."""
    history = [
        (frame_masks(im, row), common.anchors(row))
        for im, row in zip(images, rows, strict=True)
    ]
    return channels(align_window(history, images[-1].shape[1::-1]))


def action_targets(verified, meta, train):
    """Preserve the V22 release/+1/+2 windows and every baseline none example."""
    viewer = meta["config"]["seat"]
    events = meta["events"]
    examples = legacy.examples(dict(verified, viewer=viewer), events)
    targets = {}
    for f, cls, lag in examples:
        if cls == legacy.NONE:
            targets[f] = (NONE, "none")
            continue
        if cls == legacy.SORT:
            actor, kind = 4, 6  # simultaneous sorting has no single seat
        else:
            k, actor = divmod(cls - 2, 4)
            _, source, target = legacy.KINDS[k]
            kind = (1, 4, 2, 3, 5)[k]
            if list(ROUTES[kind]) != [ZONES.index(source), ZONES.index(target)]:
                raise ValueError("unexpected legacy contact class")
        src, dst = ROUTES[kind].tolist()
        targets[f] = ([actor, kind, src, dst, min(T - 1, lag)], ACTIONS[kind])
    if train:
        # Before first contact, the reaching arm is a hard negative for
        # completed transfers. Don't overwrite releases from another action.
        recent = set()
        for c in verified["contacts"]:
            recent.update(range(c["grab_frame"], c["release_frame"] + 3))
        for c in verified["contacts"]:
            f = c["grab_frame"] - 1
            if c["op"] in ("DRAW", "PLAY") and f >= T - 1 and f not in recent:
                targets.setdefault(f, (NONE, "pre_contact"))
    return targets


def paired_contacts(contacts):
    """V22's fixed first draw/discard pair per seat. No prediction filtering."""
    pairs = {}
    for a, b in itertools.pairwise(contacts):
        if (
            a["op"] == "DRAW"
            and b["op"] == "PLAY"
            and a["actor_seat"] == b["actor_seat"]
        ):
            pairs.setdefault(
                a["actor_seat"], (a["release_frame"] + 1, b["release_frame"] + 1)
            )
    return pairs


def hard_negative(x, mode):
    """Synthetic no-transfer controls from real, aligned motion masks."""
    frames = x.reshape(T, 2, H, W)
    if mode == "return":
        # Out and back to the exact original scene.
        return frames[[0, 1, 2, 3, 4, 3, 2, 1, 0]].reshape(x.shape)
    if mode == "pass":
        # A hand crosses the view while tile occupancy remains stationary.
        result = frames.copy()
        result[:, 1] = frames[0, 1]
        return result.reshape(x.shape)
    raise ValueError(mode)


def intervention(image, row, extra):
    """Replace actual raw pixels with patterned ink and a common blank face."""
    mask = face_mask(image.shape, row["tiles"], extra)
    edited = image.copy()
    edited[mask > 0] = (222, 235, 249)
    edited[::4][mask[::4] > 0] = (0, 0, 208)
    blank = cv2.bitwise_and(image, image, mask=cv2.bitwise_not(mask))
    return frame_masks(edited, row, extra), frame_masks(blank, row, extra)


def action_samples(job, tracks, part, smoke):
    verified = labels.contacts(job)
    if verified["wall"] != labels.wall(job):
        raise ValueError("unexpected contact wall")
    train = part == common.PARTS[0]
    targets = action_targets(verified, labels.read(job / "events.json"), train)
    pairs = paired_contacts(verified["contacts"]) if part == "validation" else {}
    ends = {f for pair in pairs.values() for f in pair}
    interventions = {i for f in ends for i in range(f - T + 1, f + 1)}
    wanted = {i for f in targets.keys() | ends for i in range(f - T + 1, f + 1)}
    samples, rows, refs = [], [], {}
    past = deque(maxlen=T)
    last = None

    def add(x, y, kind):
        samples.append(x)
        rows.append({"y": y, "frame": f, "kind": kind})
        return len(samples) - 1

    for f, image, row, truth in common.video_rows(job, tracks):
        if f not in wanted:
            continue
        if row.get("reset") or last != f - 1:
            past.clear()
        last = f
        extra = [
            t["quad_px"] for t in truth if t["surface"] == "face" and t["visible"] > 0
        ]
        orig = frame_masks(image, row, extra)
        variants = intervention(image, row, extra) if f in interventions else ()
        past.append(((orig, *variants), common.anchors(row)))
        if f not in targets and f not in ends:
            continue

        def aligned(index, orig=orig, size=image.shape[1::-1]):
            history = [(np.zeros_like(orig), {})] * (T - len(past))
            history.extend((m[index], points) for m, points in past)
            return align_window(history, size)

        x = aligned(0)
        if f in targets:
            y, kind = targets[f]
            idx = add(x, y, kind)
            if train and kind in ("draw", "discard") and f % 4 == 0:
                mode = "return" if f % 8 == 0 else "pass"
                add(hard_negative(x, mode), NONE, mode)
        else:
            idx = add(x, NONE, "counterfactual")
        if f in ends:
            refs[f] = [idx]
            for j in (1, 2):
                other = aligned(j)
                if not np.array_equal(x, other):
                    raise ValueError(
                        f"{job}/{f}: face intervention changed action input"
                    )
                refs[f].append(add(other, NONE, "counterfactual"))
    audit = {
        "contacts": len(verified["contacts"]),
        "checked_frames": verified["checked_frames"],
        "pairs": [
            {"seat": seat, "ends": pair, "indices": [refs[f] for f in pair]}
            for seat, pair in pairs.items()
        ],
    }
    return samples, rows, audit


class ActionNetV23(common.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            common.backbone(SHAPE[0], 2),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(192 * 4 * 6, 128),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList(nn.Linear(128, n) for n in (5, 7, 5, 5, 1))

    def forward(self, x):
        z = self.features(x)
        return tuple(head(z) for head in self.heads)


def confidence(logits, temperatures):
    actor, action, source, target = [
        common.softmax(z, temperatures[name]) for z, name in zip(logits[:4], HEADS[:4])
    ]
    seat = actor.argmax(1)
    kind = action.argmax(1)
    i = np.arange(len(kind))
    src, dst = ROUTES[kind].T
    score = action[i, kind] * np.cbrt(actor[i, seat] * source[i, src] * target[i, dst])
    candidate = (kind != 0) & ((seat != 4) | (kind == 6))
    return seat, kind, np.where(candidate, score, 0.0)


def rejection_threshold(scores, negative):
    """Keep at most 2% of calibration negatives, allowing headroom for 3%."""
    negatives = np.sort(scores[negative])[::-1]
    if not len(negatives):
        raise ValueError("no calibration negatives")
    cutoff = negatives[math.floor(0.02 * len(negatives))]
    return max(1e-6, float(np.nextafter(cutoff, np.inf)))


def decode(outputs, calibration):
    seat, kind, scores = confidence(outputs, calibration["temperatures"])
    accept = scores >= calibration["threshold"]
    return np.where(accept, seat, 4), np.where(accept, kind, 0)


def counterfactuals(path, data, calibration):
    """Exercise all three raw-pixel branches through the actual exported DNN."""
    net = cv2.dnn.readNetFromONNX(str(path))
    count = followed = changed = 0
    pairs = []
    for key, audit in data.audit.items():
        for pair in audit["pairs"]:
            got = []
            for indices in pair["indices"]:
                x = np.stack([channels(data.images[key][i]) for i in indices])
                if not np.array_equal(x, np.broadcast_to(x[:1], x.shape)):
                    raise ValueError("counterfactual tensors differ")
                branches = []
                for sample in x:
                    net.setInput(sample[None].astype(np.float32) / 255)
                    branches.append([v.copy() for v in net.forward(list(HEADS))])
                outputs = [np.concatenate(v) for v in zip(*branches)]
                seats, kinds = decode(outputs, calibration)
                if not all(
                    np.array_equal(out, np.broadcast_to(out[:1], out.shape))
                    for out in outputs
                ):
                    raise ValueError("face swap changed OpenCV output")
                got.append([int(seats[2]), ACTIONS[kinds[2]]])
                count += 1
            s = pair["seat"]
            correct = got == [[s, "draw"], [s, "discard"]]
            followed += int(correct)
            changed += int(got[0] != got[1])
            pairs.append(
                {
                    "wall": key,
                    "seat": s,
                    "ends": pair["ends"],
                    "predictions": got,
                    "correct": correct,
                }
            )
    if not pairs:
        raise ValueError("no counterfactual pairs")
    result = {
        "windows": count,
        "same_input": count,
        "same_output": count,
        "blank_same": count,
        "paired": len(pairs),
        "followed": followed,
        "changed": changed,
        "details": pairs,
    }
    print(
        "Counterfactuals",
        count,
        "unchanged,",
        followed,
        "/",
        len(pairs),
        "correct seat and action on both blank windows",
        flush=True,
    )
    return result


class ActionTask:
    name, shape, cache_shape, heads = "action", SHAPE, (2 * T, H, W), HEADS
    builder, model = staticmethod(action_samples), ActionNetV23
    description: ClassVar = {
        "channels": "9 hand silhouettes, 8 hand absdiff, 9 tile silhouettes, 4 seat priors",
        "actor_seat": ["self", "right", "opposite", "left", "none"],
        "action_type": ACTIONS,
        "zones": ZONES,
        "routes": ROUTES.tolist(),
        "contact_offset": "positive lookback in frames = clip(round(output * 8), 0, 8)",
        "decision": "argmax action, argmax seat; require non-none seat except rearrange; "
        "p_action * cbrt(p_seat * p_source[route] * p_target[route]) >= threshold",
    }
    transform = staticmethod(channels)
    counterfactuals = staticmethod(counterfactuals)

    @staticmethod
    def expand(row, part):
        return 1

    @staticmethod
    def criterion(data, device):
        weights = [
            common.balance(data.y[:, i], n, device) for i, n in enumerate((5, 7, 5, 5))
        ]
        weights[1][0] *= 1.4
        hard = torch.tensor(
            [
                1.3 if r["kind"] in ("pass", "return", "pre_contact") else 1.0
                for r in data.rows
            ],
            device=device,
        )

        def loss(pred, y, indices):
            ce = nn.functional.cross_entropy
            classification = sum(
                scale * ce(pred[i], y[:, i], weight=weights[i], reduction="none")
                for i, scale in enumerate((0.8, 1.0, 0.35, 0.35))
            )
            bearing = (y[:, 1] >= 1) & (y[:, 1] <= 4)
            regression = nn.functional.smooth_l1_loss(
                pred[4][:, 0], y[:, 4].float() / (T - 1), reduction="none", beta=0.125
            )
            return (
                classification * hard[indices] + regression * bearing.float()
            ).mean()

        return loss

    @staticmethod
    def calibrate(logits, data):
        temps = {
            name: common.temperature(logits[i], data.y[:, i])
            for i, name in enumerate(HEADS[:4])
        }
        _, _, scores = confidence(logits, temps)
        threshold = rejection_threshold(scores, data.y[:, 1] == 0)
        return {"temperatures": temps, "threshold": threshold}

    @staticmethod
    def evaluate(logits, data, calibration):
        seat, kind = decode(logits, calibration)
        actor, action, src, dst, lag = data.y.T
        correct = (seat == actor) & (kind == action)
        contact = (action >= 1) & (action <= 4)
        predicted_lag = np.clip(np.rint(logits[4][:, 0] * (T - 1)), 0, T - 1)
        return {
            "false_on_none": common.ratio(kind != 0, action == 0),
            "joint_recall": common.ratio(correct, action != 0),
            "joint_precision": common.ratio(correct, kind != 0),
            "source_accuracy": float((logits[2].argmax(1) == src).mean()),
            "target_accuracy": float((logits[3].argmax(1) == dst).mean()),
            "grab_within_one": common.ratio(
                abs(predicted_lag - lag) <= 1, correct & contact
            ),
            "by_action": {
                name: common.ratio(correct, action == i)
                for i, name in enumerate(ACTIONS)
            },
        }

    @staticmethod
    def score(metrics):
        p = metrics["joint_precision"]["rate"] or 0.0
        r = metrics["joint_recall"]["rate"] or 0.0
        return 2 * p * r / max(p + r, 1e-9) - 3 * max(
            0.0, metrics["false_on_none"]["rate"] - 0.029
        )


if __name__ == "__main__":
    common.run(ActionTask)

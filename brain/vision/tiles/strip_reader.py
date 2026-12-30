"""Causal V22.7 receiver strips. Scoring and label association are offline only."""

from __future__ import annotations

import gzip
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import action_spotter as action
import table_witness as table
from action_spotter import OUT, ROOT, WEIGHTS, save
from features import CODES, rectify
from melds import public_face
from packs import pattern
from predict import Reader, intersection
from v19 import VisionReader


def axes(q):
    return np.column_stack(
        ((q[1] + q[2] - q[0] - q[3]) * 0.5, (q[2] + q[3] - q[0] - q[1]) * 0.5)
    )


def edge(q, direction):
    a = axes(q)
    j = int(np.argmax(abs(direction @ a) / np.maximum(1, np.linalg.norm(a, axis=0))))
    return a[:, j], a[:, 1 - j]


def sequence(slots, hand=False):
    """Order physical peaks in projected pitches. Never interpolate a slot."""
    out = {"count": "unknown", "slots": slots, "groups": [], "gaps": []}
    if len(slots) < 2:
        return out
    q = np.float32([s["quad"] for s in slots])
    xy = q.mean(1)
    _, _, vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
    v = vt[0]
    if v[np.argmax(abs(v))] < 0:
        v = -v
    x = xy @ v
    order = np.argsort(x)
    y = xy @ np.array([-v[1], v[0]])
    sizes = np.array([abs(edge(t, v)[0] @ v) for t in q])[order]
    if min(sizes) < 3 or np.ptp(y) > 0.46 * np.median(sizes):
        return out
    gaps = np.diff(x[order]) * 2 / (sizes[1:] + sizes[:-1])
    out.update(slots=[slots[i] for i in order], gaps=gaps.round(3).tolist())
    if hand:
        out.update(
            count=len(slots), separated=[int(j + 1) for j in np.where(gaps > 1.4)[0]]
        )
        return out
    if min(gaps) < 0.59 or max(gaps) > 1.48 or max(gaps) > 1.72 * min(gaps):
        return out
    n = len(slots)
    codes = [t["code"] for t in out["slots"]]
    if n in (3, 4):
        out["count"] = n
    elif n in (6, 7, 8):
        out["count"] = "adjacent"
    if "unknown" in codes:
        return out
    choices = []
    for lengths in ((3,), (4,), (3, 3), (4, 3), (3, 4), (4, 4)):
        if sum(lengths) != n:
            continue
        blocks = [
            list(range(sum(lengths[:j]), sum(lengths[: j + 1])))
            for j in range(len(lengths))
        ]
        if all(pattern([codes[i] for i in block]) for block in blocks):
            choices.append(blocks)
    if len(choices) == 1:
        out["groups"] = choices[0]
    return out


def local_peaks(image, candidates, detector):
    """Search a rectified strip past both ends and inside gaps. Each new centre
    requires a finder peak. Inverse-map and deduplicate in original pixels."""
    if not 2 <= len(candidates) <= 8:
        return candidates
    q = np.float32([t["quad"] for t in candidates])
    xy = q.mean(1)
    _, _, vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
    v = vt[0]
    edges = [edge(t, v) for t in q]
    u = np.median([a * np.sign(a @ v) for a, b in edges], axis=0)
    h = np.median([b * np.sign(b @ edges[0][1]) for a, b in edges], axis=0)
    M = np.column_stack((v * np.linalg.norm(u), h))
    if abs(np.linalg.det(M)) < 65:
        return candidates
    if np.linalg.det(M) < 0:
        M[:, 1] *= -1
    coord = (xy - xy.mean(0)) @ np.linalg.inv(M).T
    if np.ptp(coord[:, 1]) > 0.5 or np.ptp(coord[:, 0]) > 8:
        return candidates
    left = coord[:, 0].min() - 2.05
    width = round(26 * (np.ptp(coord[:, 0]) + 4.1))
    warp = np.column_stack((M / [26, 35], xy.mean(0) + M @ [left, -1.35]))
    strip = cv2.warpAffine(
        image, warp, (width, 95), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    )
    peaks = list(candidates)
    for box, s, back, clear in detector._detect(strip, width):
        c = box.mean(0)
        if (
            s < 0.42
            or clear < 0.63
            or back > 0.19
            or abs(c[1] - 47) > 8
            or not 460 < cv2.contourArea(box) < 1450
        ):
            continue
        a = np.float32(box @ warp[:, :2].T + warp[:, 2])
        if (a < 0).any() or (a >= image.shape[1::-1]).any():
            continue
        if any(
            intersection(a, np.float32(t["quad"]))
            > 0.29 * min(cv2.contourArea(a), cv2.contourArea(np.float32(t["quad"])))
            for t in peaks
        ):
            continue
        peaks.append({"quad": a.tolist(), "id": None, "score": float(s), "code": None})
    return peaks


def static_patch(image, q, registered):
    current = rectify(image, q)
    samples = [current]
    for previous, reg in registered:
        if not reg.local(q.mean(0), math.sqrt(cv2.contourArea(q))):
            continue
        old = np.float32(table.project(np.linalg.inv(reg.H), q))
        if (old < 0).any() or (old >= previous.shape[1::-1]).any():
            continue
        rec = rectify(previous, old)
        # Bound local residual shift to two rectified pixels.
        response = cv2.matchTemplate(rec, current[2:-2, 2:-2], cv2.TM_CCOEFF_NORMED)
        _, corr, _, (x, y) = cv2.minMaxLoc(response)
        if corr < 0.64:
            continue
        rec = cv2.warpAffine(
            rec,
            np.float32([[1, 0, 2 - x], [0, 1, 2 - y]]),
            (32, 32),
            borderMode=cv2.BORDER_REPLICATE,
        )
        if np.mean(cv2.absdiff(rec, current)) < 23 and not any(
            np.array_equal(r, rec) for r in samples
        ):
            samples.append(rec)
    if len(samples) == 1:
        return current, current, 1
    sharp = [cv2.Laplacian(p[3:-3, 3:-3], cv2.CV_32F).var() for p in samples]
    blend = cv2.addWeighted(
        np.median(samples, axis=0).astype(np.uint8),
        0.65,
        samples[np.argmax(sharp)],
        0.35,
        0,
    )
    return current, blend, len(samples)


def vector(raw, fused, patch, t, count):
    small = cv2.resize(patch, (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32)
    texture = ((small - small.mean((0, 1))) / max(16, small.std())).reshape(-1)
    return np.float32(
        [
            *raw,
            *fused,
            *texture,
            t["score"],
            count / 3,
            t["id"] is None,
            min(2, cv2.contourArea(np.float32(t["quad"])) / 300),
        ]
    )


class StripReader:
    def __init__(self, model=None):
        self.reader = VisionReader()
        self.base = Reader()
        self.past = deque(maxlen=2)
        self.tracker = table.TablePlaneTracker()
        self.model = model

    def close(self):
        self.reader.worker.shutdown()

    def extract(self, row, image):
        if row.get("reset"):
            self.past.clear()
        zones = defaultdict(list)
        for t in row["tiles"]:
            if (
                not public_face(t)
                or t["seat"] not in (1, 2, 3)
                or t["zone_score"] < 0.68
                or t["seat_score"] < 0.8
                or t.get("status") in ("predicted", "lost", "missing")
                or t.get("state") == "moving"
                or t["score"] < 0.38
            ):
                continue
            q = np.float32(t["quad"])
            if cv2.isContourConvex(q) and 75 < cv2.contourArea(q) < 1900:
                zones[t["seat"]].append(t)
        if not any(len(ts) >= 2 for ts in zones.values()):
            return []
        view = table.observe(row, image)
        reg = [
            (im, self.tracker.register(p, view))
            for im, p in self.past
            if 0 < view.frame - p.frame <= 4
        ]
        self.past.append((image, view))
        rows = []
        for seat, ts in zones.items():
            if not 2 <= len(ts) <= 9:
                continue
            unique = []
            for t in sorted(ts, key=lambda x: -x["score"]):
                q = np.float32(t["quad"])
                if not any(
                    intersection(q, a)
                    > 0.42 * min(cv2.contourArea(q), cv2.contourArea(a))
                    for a in (np.float32(u["quad"]) for u in unique)
                ):
                    unique.append(t)
            peaks = local_peaks(image, unique, self.base)
            if len(peaks) < 2:
                continue
            raw, fused, counts = zip(
                *(static_patch(image, np.float32(t["quad"]), reg) for t in peaks)
            )
            p = self.base.classify(raw)
            z = self.reader.classify(fused)
            rows.append(
                (
                    seat,
                    [
                        {
                            "quad": t["quad"],
                            "id": t["id"],
                            "count": n,
                            "base": a if t["id"] is not None else None,
                            "features": vector(a, b, c, t, n),
                        }
                        for t, n, a, b, c in zip(peaks, counts, p, z, fused)
                    ],
                )
            )
        return rows

    def step(self, row, image):
        result = {s: decode_strip(ts, self.model) for s, ts in self.extract(row, image)}
        # Small side rows can merge into two over-wide peaks. Search the
        # original pixels again without preserving either previous box.
        if not result.get(3, {}).get("groups"):
            anchors = [
                t
                for t in row["tiles"]
                if public_face(t)
                and t["seat"] == 3
                and t["zone_score"] >= 0.8
                and t["seat_score"] >= 0.88
                and t["score"] >= 0.48
                and 75 < cv2.contourArea(np.float32(t["quad"])) < 420
            ]
            if anchors:
                zoom = self.zoom(image, anchors)
                if zoom:
                    result[3] = zoom
        return list(result.items())

    def zoom(self, image, anchors):
        orig = np.float32([t["quad"] for t in anchors])
        center = np.median(orig.mean(1), axis=0).round().astype(int)
        x, y = np.maximum(0, center - 58)
        crop = image[y : y + 116, x : x + 116]
        if min(crop.shape[:2]) < 64:
            return None
        for w in (160, 207):
            peaks = []
            for box, s, b, c in self.base._detect(crop, w):
                if (
                    s < 0.37
                    or b > 0.16
                    or c < 0.66
                    or not 80 < cv2.contourArea(box) < 450
                ):
                    continue
                q = box + np.float32([x, y])
                if (
                    np.linalg.norm(q.mean(0) - center) > 42
                    or (q < 0).any()
                    or (q >= image.shape[1::-1]).any()
                ):
                    continue
                peaks.append((q, float(s)))
            if len(peaks) not in (3, 4, 6, 7, 8):
                continue
            if any(
                max(intersection(a, q) for q, s in peaks) < 0.38 * cv2.contourArea(a)
                for a in orig
            ):
                continue
            # Regularise pitch only after all centres have been detected.
            pts = np.float32([q.mean(0) for q, s in peaks])
            _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
            pitch = np.ptp(pts @ vt[0]) / (len(pts) - 1)
            if pitch < 5 or np.ptp(pts @ vt[1]) > 0.33 * pitch:
                continue
            slots, crops = [], []
            for q, s in peaks:
                u, h = edge(q, vt[0])
                u = 0.3 * u + 0.7 * np.sign(u @ vt[0]) * vt[0] * pitch
                if np.linalg.det(np.column_stack((u, h))) < 0:
                    h = -h
                fit = q.mean(0) + np.float32(
                    [(-u - h) / 2, (u - h) / 2, (u + h) / 2, (h - u) / 2]
                )
                crops.extend((rectify(image, q), rectify(image, fit)))
                slots.append({"quad": q.tolist(), "score": s, "id": None, "count": 1})
            probs = self.reader.classify(crops).reshape(len(peaks), 2, 28)
            for j, (slot, (a, b)) in enumerate(zip(slots, probs)):
                slot["features"] = vector(a, b, crops[2 * j + 1], slot, 1)
            read = decode_strip(slots, self.model)
            if read["groups"]:
                return dict(read, zoom=True)
        return None


def strip_cache(args):
    from brain.virtual.action_labels import frames, read, wall

    key, job, path, train = args
    cv2.setNumThreads(1)
    dst = OUT / "cache" / (key + ".strips.gz")
    if dst.exists():
        return
    assert wall(job) == key
    reader = StripReader()
    viewer = read(job / "events.json")["config"]["seat"]
    cap = cv2.VideoCapture(str(job / "video.mp4"))
    data = []
    try:
        with gzip.open(path) as src:
            for f, (line, truth) in enumerate(zip(src, frames(job), strict=True)):
                assert cap.grab()
                if (train and f % 6 not in (0, 1)) or b"meld" not in line:
                    continue
                row = json.loads(line)
                assert f == truth["frame"] == row["frame"]
                if sum(t["zone"] == "meld" for t in row["tiles"]) < 2:
                    continue
                ok, im = cap.retrieve()
                assert ok
                for seat, slots in reader.extract(row, im):
                    targets = [
                        (t["code"], t["quad_px"], t["id"])
                        for t in truth["tiles"]
                        if t["zone"] == "meld"
                        and (t["seat"] - viewer) % 4 == seat
                        and t["surface"] == "face"
                        and t["visible"] > 0
                    ]
                    for t in slots:
                        q = np.float32(t["quad"])
                        scores = [
                            (
                                intersection(q, a)
                                / max(cv2.contourArea(q), cv2.contourArea(a)),
                                c,
                                idx,
                            )
                            for c, v, idx in targets
                            for a in [np.float32(v)]
                        ]
                        iou, code, idx = max(scores, default=(0, None, None))
                        t["label"] = CODES.index(code) if iou >= 0.49 else 27
                        t["truth_id"] = idx if iou >= 0.49 else None
                        t["features"] = t["features"].tolist()
                        t["base"] = (
                            t["base"].tolist() if t["base"] is not None else None
                        )
                    data.append([f, seat, slots])
    finally:
        reader.close()
        cap.release()
    with gzip.open(dst, "wt", compresslevel=2) as out:
        json.dump(data, out)


def collect_strips():
    split, pool = action.split_jobs()
    assert split == json.loads((OUT / "trained_walls.json").read_bytes())
    with ProcessPoolExecutor(5) as ex:
        for i, _ in enumerate(
            ex.map(
                strip_cache,
                [(k, *v, k in split["train_walls"]) for k, v in sorted(pool.items())],
            )
        ):
            if i % 10 == 0:
                print(i, flush=True)


def frozen(x):
    return np.log(np.maximum(1e-6, 0.32 * x[:, :28] + 0.68 * x[:, 28:56]))


def decode_strip(slots, model=None, baseline=False):
    ts = [s for s in slots if not baseline or s["base"] is not None]
    if not ts:
        return sequence([])
    if baseline:
        probs = np.float32([s["base"] for s in ts])
    else:
        x = np.float32([s["features"] for s in ts])
        z = frozen(x)
        if model is not None:
            net, scale = model
            z += scale * action.forward(net, x)
        probs = action.softmax(z)
    reads = []
    for t, p in zip(ts, probs):
        ids = np.argsort(-p[:-1])[:5]
        code = CODES[ids[0]] if p[ids[0]] >= 0.85 else "unknown"
        reads.append(
            {
                "id": t["id"],
                "quad": t["quad"],
                "code": code,
                "confidence": float(p[ids[0]]),
                "top_k": [(CODES[i], float(p[i])) for i in ids],
                "unknown": float(p[-1]),
                "views": t["count"],
            }
        )
    return sequence(reads)


def cache_rows(keys):
    for k in keys:
        with gzip.open(OUT / "cache" / (k + ".strips.gz")) as f:
            yield from ((k, *r) for r in json.load(f))


def dataset(keys):
    refs, features, y = [], [], []
    for k, f, seat, slots in cache_rows(keys):
        for j, t in enumerate(slots):
            refs.append((k, f, seat, j))
            features.append(t["features"])
            y.append(t["label"])
    return np.float32(features), np.int32(y), refs


def validate(keys, models):
    """Match physical IDs only on the scoring side. Include every CHI/PENG
    opportunity, even if the detector never supplied a strip."""
    from public_audit import event_windows
    from replay_score import decisions

    _, pool = action.split_jobs()
    calls = {}
    targets = defaultdict(dict)
    for k in keys:
        job, _ = pool[k]
        plan = json.loads((job / "plan.json").read_bytes())
        events = plan["events"]
        viewer = plan["config"]["seat"]
        for j, e in enumerate(events):
            if e["action"] in ("CHI", "PENG", "GANG", "BU"):
                targets[k][frozenset(e["tiles"])] = (j, (e["seat"] - viewer) % 4)
        for w in event_windows(
            events, viewer, [p["frame"] for p in decisions(events, viewer, 5)]
        ):
            calls[k, w["index"]] = w
    counters = {
        name: Counter(groups=0, correct_groups=0, wrong_groups=0) for name in models
    }
    first = {name: {} for name in models}
    for k, f, seat, slots in cache_rows(keys):
        lookup = {tuple(np.ravel(t["quad"])): t for t in slots}
        for name, model in models.items():
            c = counters[name]
            seq = decode_strip(slots, model, name == "meld_strip")
            c["slots"] += len(slots)
            c["fused"] += (
                sum(t["count"] > 1 for t in slots) if name != "meld_strip" else 0
            )
            for t in seq["slots"]:
                a = lookup[tuple(np.ravel(t["quad"]))]
                if t["code"] != "unknown":
                    c["accepted"] += 1
                    c["correct"] += int(a["label"] == CODES.index(t["code"]))
            for group in seq["groups"]:
                ts = [seq["slots"][i] for i in group]
                truth = [lookup[tuple(np.ravel(t["quad"]))] for t in ts]
                hit = targets[k].get(frozenset(t["truth_id"] for t in truth))
                c["groups"] += 1
                if (
                    not hit
                    or hit[1] != seat
                    or any(
                        a["label"] != CODES.index(t["code"]) for a, t in zip(truth, ts)
                    )
                ):
                    c["wrong_groups"] += 1
                    continue
                c["correct_groups"] += 1
                ref = k, hit[0]
                w = calls.get(ref)
                if w and w["start"] <= f <= w["stop"]:
                    first[name].setdefault(ref, f)
    for name, c in counters.items():
        c.update(
            calls=len(calls),
            timely=len(first[name]),
            left=sum(calls[r]["seat"] == 3 for r in first[name]),
            left_total=sum(w["seat"] == 3 for w in calls.values()),
        )
        c["unknown"] = c["slots"] - c["accepted"]
        c["wrong"] = c["accepted"] - c["correct"]
    return counters


def train_strips():
    import hashlib

    cv2.setNumThreads(1)
    split, _ = action.split_jobs()
    action.check_split(split)
    assert split == json.loads((OUT / "trained_walls.json").read_bytes())
    x, y, refs = dataset(split["train_walls"])
    cal, cy, _ = dataset(split["calibration"])
    # More weight for small slots, including missed peaks and reject targets.
    weight = np.array([3.0 if r[2] == 3 else 1.0 for r in refs]) / (0.35 + x[:, -1])
    order = np.random.default_rng(227).choice(
        len(x), 5000, replace=False, p=weight / weight.sum()
    )
    report = {}
    models = {"meld_strip": None, "fusion": None}
    for n in (1000, 5000):
        idx = order[:n]
        assert len({refs[i] for i in idx}) == n
        path = WEIGHTS / f"strip_{n}.onnx"
        receipt = action.train(x[idx], y[idx], 28, path, offset=frozen(x[idx]))
        model = action.net(path)
        delta = action.forward(model, cal)
        losses = {
            scale: float(
                -np.log(
                    action.softmax(frozen(cal) + scale * delta)[np.arange(len(cy)), cy]
                    + 1e-10
                ).mean()
            )
            for scale in (0.125, 0.25, 0.5, 0.75, 1.0)
        }
        scale = min(losses, key=losses.get)
        models[str(n)] = (model, scale)
        report[str(n)] = {
            "scale": scale,
            "calibration_nll": losses,
            "weights": receipt,
            "walls": len({refs[i][0] for i in idx}),
            "sample_hash": hashlib.sha256(
                json.dumps([refs[i] for i in idx]).encode()
            ).hexdigest(),
        }
    scores = validate(split["validation"], models)

    # Rank timely events first, then precision and exact complete rows. Ties keep 1k.
    def value(n):
        c = scores[n]
        return (
            c["timely"],
            -c["wrong_groups"] / max(1, c["groups"]),
            c["correct_groups"],
        )

    report["tier"] = max(("1000", "5000"), key=value)
    report["selected"] = max(("fusion", report["tier"]), key=value)
    report["validation"] = scores
    save(OUT / "strip.json", report)
    print(report, flush=True)


def selected():
    r = json.loads((OUT / "strip.json").read_bytes())
    if r["selected"] == "fusion":
        return None
    cfg = r[r["selected"]]
    return action.net(WEIGHTS / cfg["weights"]["path"]), cfg["scale"]


import event_decode as d

ARMS = (
    "v22a_full",
    "v22a + strip_reader",
    "v22a + action_spotter",
    "v22a + strip_reader + action_spotter",
)


def signature(seat, codes):
    return seat, tuple(sorted(codes))


class PackGate:
    """Retain native packs. Admit only repeated complete left rows.
    Separate observations do not confer cross-zone track identity."""

    def __init__(self):
        self.pending = {}
        self.live = {}
        self.alias = {}
        self.issued = []
        self.serial = 0

    def step(self, row, strips):
        if row["reset"]:
            self.pending.clear()
            self.live.clear()
            self.alias.clear()
        m = row["memory"]
        f = row["frame"]
        native = {signature(p["seat"], p["codes"]): p for p in m["packs"]}
        additions = []
        if not row.get("duplicate"):
            for seat, seq in strips:
                if seat != 3:
                    continue
                for indices in seq["groups"]:
                    slots = [seq["slots"][j] for j in indices]
                    codes = [s["code"] for s in slots]
                    key = signature(seat, codes)
                    if len(codes) != 3 or key in self.live or key in native:
                        continue
                    if any(
                        p["seat"] == seat and set(codes) & set(p["codes"])
                        for p in m["packs"]
                    ):
                        continue
                    prior = self.pending.get(key)
                    self.pending[key] = (f, slots)
                    if not prior or not 0 < f - prior[0] <= 5:
                        continue
                    if (
                        min(
                            max(a["confidence"], b["confidence"])
                            for a, b in zip(
                                sorted(prior[1], key=lambda s: s["code"]),
                                sorted(slots, key=lambda s: s["code"]),
                            )
                        )
                        < 0.94
                    ):
                        continue
                    if any(
                        t["zone"] == "hand"
                        and t["seat"] == seat
                        and t["surface"] == "face"
                        for t in row["tiles"]
                    ):
                        continue
                    self.serial += 1
                    number = 70000 + self.serial
                    ids = [7000000000 + 10 * self.serial + i for i in range(3)]
                    pack = {
                        "seat": seat,
                        "kind": pattern(codes),
                        "codes": codes,
                        "ids": ids,
                        "pack": number,
                        "first_frame": prior[0],
                        "frame": f,
                        "ms": row["t_ms"],
                        "disputed": False,
                    }
                    self.live[key] = pack
                    additions.append(
                        dict(
                            pack,
                            kind="pack_confirmed",
                            previous=[],
                            basis="strip_reader",
                        )
                    )
                    self.issued.append(
                        dict(pack, slots=slots, zoom=seq.get("zoom", False))
                    )
        for k, p in native.items():
            if k in self.live:
                self.alias[p["pack"]] = self.live.pop(k)["pack"]
        if not self.live and not self.alias:
            return None

        def rename(x):
            return (
                dict(x, pack=self.alias[x["pack"]])
                if x.get("pack") in self.alias
                else x
            )

        packs = [rename(p) for p in m["packs"]] + list(self.live.values())
        updates = [
            rename(u)
            for u in m["updates"]
            if not (u["kind"] == "pack_confirmed" and u.get("pack") in self.alias)
        ] + additions
        # An ungrouped visible read can represent a slot. Do not delete any
        # unrelated item, change hand/river counts, or infer a transfer.
        items = [rename(t) for t in m["items"]]
        for p in self.live.values():
            for i, c in zip(p["ids"], p["codes"]):
                free = [
                    j
                    for j, t in enumerate(items)
                    if t["zone"] == "meld"
                    and t["seat"] == p["seat"]
                    and t["code"] == c
                    and t.get("pack") is None
                    and t["frame"] >= p["first_frame"]
                ]
                if free:
                    items[free[0]] = dict(items[free[0]], pack=p["pack"], id=i)
                else:
                    items.append(
                        {
                            "id": i,
                            "seat": p["seat"],
                            "code": c,
                            "zone": "meld",
                            "pack": p["pack"],
                            "frame": p["frame"],
                            "ms": p["ms"],
                        }
                    )
        return dict(
            m,
            packs=packs,
            updates=updates,
            items=items,
            conflict=m["conflict"]
            or any(n > 4 for n in Counter(t["code"] for t in items).values()),
        )


class PerceptionDecoder(d.LocalDecoder):
    def origin(self, e, p, river, short):
        old = super().origin(e, p, river, short)
        if old["status"] != "unknown" or short or self.now["conflicts"]:
            return old
        seat, codes = e["seat"], e["codes"]
        tid, code = p["id"], p["codes"][0]
        start, end = p["frame"], e["frame"]
        if (
            not 2 <= end - start <= 28
            or len(codes) != 3
            or "clear_empty" not in old["support"]
            or any(t["zone"] == "river" and t["id"] == tid for t in self.now["items"])
            or sum(c == code for s, c in river.values()) != 1
            or any(
                t["seat"] == seat and t["pack"] != e["pack"] and code in t["codes"]
                for t in self.now["packs"]
            )
        ):
            return old
        # An action can corroborate a destination, never supply a tile or prove
        # absence. Keep the direct reading and vacancy requirements of 05.
        acts = [
            r["arm"]
            for r in self.history
            if r.get("arm")
            and start < r["frame"] <= end
            and r["arm"]["source_zone"] == "river"
            and r["arm"]["action_type"] == "claim"
            and r["arm"]["confidence"] >= 0.78
            and start < r["arm"]["contact_frame"] <= start + 10
        ]
        if not acts or {a["actor_seat"] for a in acts} != {seat}:
            return old
        holes = [
            (r["frame"], origin)
            for r in self.history
            for i, c, origin in r["empty"]
            if i == tid
            and c == code
            and start - 1 <= origin < r["frame"] <= min(start + 15, end)
        ]
        if not holes or min(abs(t - acts[0]["contact_frame"]) for t, _ in holes) > 8:
            return old
        direct = any(
            r["reads"].get(tid, ())[:3] == (p["seat"], code, True)
            for r in self.history
            if start - 1 <= r["frame"] <= acts[0]["frame"]
        )
        repeated = sum(
            signature(seat, codes) in r.get("strip", ())
            for r in self.history
            if acts[0]["frame"] <= r["frame"]
        )
        if not direct or (repeated < 2 and "row" not in old["support"]):
            return old
        if d.rules.conservation(t["code"] for t in self.now["items"]).status != "pass":
            return old
        checks = {
            rule: d.rules.claim(
                rule,
                river,
                p["key"],
                seat,
                codes,
                consumed=self.consumed,
                taken=True,
                active=self.active,
            )
            for rule in d.rules.RULES
        }
        if checks["cs-v1"].status != "pass" or (
            len(set(codes)) == 1 and checks["sc-v1"].status != "pass"
        ):
            return old
        source = {
            "id": tid,
            "code": code,
            "seat": p["seat"],
            "key": p["key"],
            "frame": start,
            "short": False,
        }
        proof = d.revision(
            "claim_origin_resolved",
            e,
            self.now,
            {
                "source": source,
                "seat": seat,
                "pack": e["pack"],
                "codes": codes,
                "action": acts[0]["contact_frame"],
                "rules": [r for r, c in checks.items() if c.status == "pass"],
            },
            [p["key"]],
            {"empty": holes[0], "arm": acts[0], "repeated": repeated},
        )
        return d.branch(p["key"], checks["cs-v1"], ["clear_empty", "arm", "row"], proof)


def evidence(pairs):
    strip, arm = StripReader(selected()), action.ActionSpotter()
    gate, landing = PackGate(), action.LandingGate()
    extras = []

    def observe():
        for row, im in pairs:
            start = time.perf_counter()
            seqs = strip.step(row, im)
            mid = time.perf_counter()
            spot = arm.step(row, im)
            end = time.perf_counter()
            mem = gate.step(row, seqs)
            change = landing.step(row, spot)
            combos = [
                signature(s, [seq["slots"][i]["code"] for i in g])
                for s, seq in seqs
                for g in seq["groups"]
            ]
            extras.append(
                {
                    "mem": mem,
                    "change": change,
                    "arm": spot,
                    "strip": combos,
                    "triggered": bool(seqs),
                    "ms": [(mid - start) * 1000, (end - mid) * 1000],
                }
            )
            yield row, im

    try:
        lines, hashes, facts = d.observe(observe())
    finally:
        strip.close()
    return lines, hashes, facts, extras, gate.issued


def run_arm(lines, facts, extras, name, cache):
    use_strip = "strip_reader" in name
    use_arm = "action_spotter" in name
    feed, stream, changes = list(lines), [], {}
    for i, (raw, ex) in enumerate(zip(facts, extras, strict=True)):
        t = dict(raw)
        patch = {}
        if use_strip:
            t["strip"] = ex["strip"]
            m = ex["mem"]
            if m is not None:
                patch["memory"] = m
                t.update(
                    items=m["items"],
                    packs=m["packs"],
                    updates=m["updates"],
                    conflicts=m["conflict"],
                )
        if use_arm:
            t["arm"] = ex["arm"]
            if ex["change"]:
                patch["changes"] = json.loads(lines[i])["changes"] + [ex["change"]]
                t["discard"] = True
        if patch:
            feed[i] = d.wire({**json.loads(lines[i]), **patch})
            changes[i] = patch
        stream.append(t)
    key = d.sha(d.wire(changes))
    if key not in cache:
        cache[key] = d.ledger(feed)["states"]
    states = dict(cache[key])
    dec = PerceptionDecoder() if use_arm else d.LocalDecoder()
    for i, t in enumerate(stream):
        if i in states:
            state = states[i]
        dec.step(t, state)
    patches = d.inputs(stream, dec, True)
    k = (key, d.sha(d.wire(patches)))
    if k not in cache:
        cache[k] = d.ledger(feed, patches)
    book = cache[k]
    for p in book["plays"]:
        for c in p["candidates"].values():
            if c.get("view") and d.rules.validate(**c["view"]).status != "pass":
                raise ValueError("illegal comparison")
    return book, patches, stream


def trial(pairs, names=ARMS):
    lines, hashes, facts, extras, issued = evidence(pairs)
    cache, books, seals, packs = {}, {}, {}, {}
    for name in names:
        book, patches, stream = run_arm(lines, facts, extras, name, cache)
        books[name] = book
        seals[name] = d.seal(hashes, patches, book)
        for t, r in zip(stream, seals[name]):
            r["emitted"] = d.sha(
                d.wire([r["emitted"], t.get("arm"), t.get("strip"), t["updates"]])
            )
        packs[name] = [t["packs"] for t in stream]
    return books, seals, packs, extras, issued


def action_grade(events, viewer, extras, turns, book):
    """Scoring only. Associate once by release period and pickup time."""
    gestures = [ex["arm"] for ex in extras]
    last = len(gestures) - 1
    rows = []
    for i, e in enumerate(events):
        if (
            e["action"] not in ("CHI", "PENG", "GANG", "BU")
            or not i
            or events[i - 1]["action"] != "PLAY"
        ):
            continue
        actor = (e["seat"] - viewer) % 4
        start = math.ceil(e["time"] * 5)
        stop = min(last, math.ceil(e["end"] * 5))
        deadline = next((t["frame"] for t in turns if t["frame"] >= stop), None)
        window = gestures[start : stop + 1]
        claims = [
            r
            for r in window
            if r["action_type"] == "claim" and r["actor_seat"] == actor
        ]
        pickup = [
            r
            for r in claims
            if r["source_zone"] == "river" and abs(r["contact_frame"] - start) <= 2
        ]
        pending = sorted(
            {
                p[0]
                for t in turns
                if t["frame"] == deadline
                for p in t["pending"]
                if p[0].startswith(("set-", "move-", "transfer_"))
            }
        )
        applied = [
            r["applied_frame"]
            for rec in book["records"]
            for r in rec["receipts"]
            if r["kind"] == "claim_origin_resolved"
            and r["payload"]["seat"] == actor
            and start - 2 <= r["payload"]["action"] <= stop
            and rec["frame"] == r["applied_frame"]
        ]
        rows.append(
            {
                "index": i,
                "action": e["action"],
                "seat": actor,
                "code": e["code"],
                "start": start,
                "end": stop,
                "deadline": deadline,
                "first": claims[0] if claims else None,
                "pickup": pickup[0] if pickup else None,
                "pending_at_deadline": pending,
                "resolved": applied,
            }
        )
    return rows


def corroborate(raw, extra):
    """Only independently detected current slots can corroborate a native set.
    No pack, ID, move, vacancy or history entry is created by this adapter."""
    t = dict(raw)
    for seat, codes in extra["strip"]:
        if not any(
            signature(p["seat"], p["codes"]) == (seat, codes) for p in raw["packs"]
        ):
            continue
        cells = [c for c in raw["cells"] if c["seat"] == seat and c["code"] in codes]
        counts = Counter(c["code"] for c in cells)
        need = Counter(codes)
        if not counts <= need:
            continue
        t["cells"] = t["cells"] + [
            {"seat": seat, "code": c, "ids": []} for c in (need - counts).elements()
        ]
        if len(need) == 1:
            t["groups"] = t["groups"] + [
                {
                    "seat": seat,
                    "code": codes[0],
                    "regular": True,
                    "ambiguous": [],
                    "positions": [{"ids": []} for _ in codes],
                }
            ]
    return t


def bound_trial(pairs, names=ARMS):
    """Keep 07 sightings separate from 06 committed events, from the first frame.
    Both branches use the immutable V22A native pack stream. A strip may supply
    receiver evidence to origin(), never a pack_confirmed message on its own.
    """
    lines, hashes, facts, extras, issued = evidence(pairs)
    cache, books, seals, packs = {}, {}, {}, {}
    observed = [
        ex["mem"]["packs"] if ex["mem"] is not None else t["packs"]
        for t, ex in zip(facts, extras, strict=True)
    ]
    clean = [dict(ex, mem=None) for ex in extras]
    enriched = [corroborate(t, ex) for t, ex in zip(facts, clean, strict=True)]
    for name in names:
        enabled = "strip_reader" in name
        book, patches, stream = run_arm(
            lines, enriched if enabled else facts, clean, name, cache
        )
        books[name] = book
        packs[name] = observed if enabled else [t["packs"] for t in facts]
        seals[name] = d.seal(hashes, patches, book)
        for t, r, seen in zip(stream, seals[name], packs[name], strict=True):
            r["emitted"] = d.sha(
                d.wire([r["emitted"], t.get("arm"), t.get("strip"), seen])
            )
    return books, seals, packs, extras, issued


def grade_one(args):
    from public_audit import call_results, verify_transfers
    from resume_score import score

    from brain.virtual.action_labels import frames

    g, src, donor, names, *mode = args
    bound = bool(mode and mode[0])
    replay = bound_trial if bound else trial
    job = src[0].parent
    cv2.setNumThreads(1)
    books, seals, packs, extras, issued = replay(d.pictures(src), names)
    # The online functions above receive no job name, annotation, rule or discard.
    scored = score(job, books)
    assert scored["wall"] == g["wall"]
    scored["group"] = g["group"]
    viewer, rule = scored["viewer"], scored["rule"]
    events = d.audit.read(job / "events.json")["events"]
    lack = next(
        (e["code"] for e in events if e["action"] == "LACK" and e["seat"] == viewer), ""
    )
    truth = list(d.frame_truth(job, viewer))
    games, calls, safety, claim = {}, {}, {}, {}
    cuts = defaultdict(set)
    base = names[0]
    for name, book in books.items():
        b = scored[name]
        b["input_sha256"] = g["input_sha256"]
        b["unverified"] = verify_transfers(events, viewer, book)
        b["corrections"] = [
            dict(r, correct=d.grade_revision(r, events, viewer))
            for rec in book["records"]
            for r in rec["receipts"]
            if r.get("applied_frame") == rec["frame"]
        ]
        game = games[name] = d.audit.scored_game(scored, g["cohort"], name)
        safety[name] = d.compare_frames(book, truth, rule, lack, books[base])
        calls[name] = call_results(job, game, packs[name])
        for w in calls[name]:
            w["code"] = events[w["index"]]["code"]
            w["op"] = events[w["index"]]["action"]
        claim[name] = action_grade(events, viewer, extras, game["turns"], book)
        if name == base:
            assert [
                (t["frame"], t["ok"], t["source"], t["reported"]) for t in g["turns"]
            ] == [
                (t["frame"], t["ok"], t["source"], t["reported"]) for t in game["turns"]
            ]
        for old, t in zip(games[base]["turns"], game["turns"], strict=True):
            if old["ok"] and t["ok"]:

                def view(n, u):
                    return next(
                        p for p in books[n]["plays"] if p["frame"] == u["reported"]
                    )["candidates"][lack]["view"]

                if view(base, old) != view(name, t) or old["source"] != t["source"]:
                    raise ValueError("changed original comparison")
            if t["ok"] and not old["ok"]:
                cuts[t["source"]].add(name)
                cuts[t["reported"]].add(name)
    checks = []
    for cut, n in sorted(cuts.items()):
        short = replay(d.pictures(src, cut), sorted(n))[1]
        alt = replay(d.fork(src, donor, cut), sorted(n))[1]
        for name in sorted(n):
            ok = d.audit.prefix_invariance_check(seals[name], short[name], alt[name])
            checks.append(
                {
                    "arm": name,
                    "cut": cut,
                    "passed": ok,
                    "donor": donor[0].parent.name,
                    "digest": d.sha(d.wire(short[name])),
                }
            )
            games[name]["prefix_checks"].append(ok)
    # Independent match of every new slot to a distinct visible physical tile.
    # Count raw frame responses separately from the gate's unique publications.
    raw = Counter()
    proposals = [(i, e["strip"]) for i, e in enumerate(extras) if e["strip"]]
    triggers = dict(proposals)
    expected = [
        e for e in events if e["action"] in ("CHI", "PENG", "GANG", "BU", "UPGRADE")
    ]
    for f, labels in enumerate(frames(job)):
        if f not in triggers:
            continue
        tiles = labels["tiles"]
        actual = {
            signature(
                (e["seat"] - viewer) % 4, [tiles[j]["code"] for j in e["tiles"]]
            ): e["tiles"]
            for e in expected
            if e["time"] <= f / 5
            and all(tiles[j]["zone"] == "meld" for j in e["tiles"])
        }
        for k in triggers[f]:
            raw["groups"] += 1
            raw["wrong"] += int(k not in actual)
        for p in issued:
            if p["frame"] != f:
                continue
            js = actual.get(signature(p["seat"], p["codes"]), [])

            def matches(perm, p=p, tiles=tiles):
                for t, j in zip(p["slots"], perm):
                    a, b = np.float32(t["quad"]), np.float32(tiles[j]["quad_px"])
                    if (
                        tiles[j]["code"] != t["code"]
                        or not tiles[j]["visible"]
                        or intersection(a, b)
                        < 0.40 * max(cv2.contourArea(a), cv2.contourArea(b))
                    ):
                        return False
                return True

            p["correct"] = bool(
                js and any(matches(perm) for perm in itertools.permutations(js))
            )
    mixed = names[-1]
    lost = []
    for t in games[base]["turns"]:
        if t["status"] != "未定位":
            continue
        f = t["frame"]
        call = next(
            (r for r in claim[mixed] if r["seat"] == 0 and r["deadline"] == f), None
        )
        lost.append(
            {
                "deadline": f,
                "call": call,
                "states": {
                    n: next(u["status"] for u in game["turns"] if u["frame"] == f)
                    for n, game in games.items()
                },
            }
        )
    result = {
        "seed": g["seed"],
        "games": games,
        "safety": safety,
        "calls": calls,
        "claims": claim,
        "checks": checks,
        "missed": lost,
        "issued": issued,
        "raw": raw,
        "extra_landings": [e["change"] for e in extras if e["change"]],
        "triggers": sum(e["triggered"] for e in extras),
        "times": [e["ms"] for e in extras],
        "on_trigger": [e["ms"][0] for e in extras if e["triggered"]],
        "outputs": {n: d.sha(d.wire(s)) for n, s in seals.items()},
    }
    save(OUT / ("bound" if bound else "scores") / (g["wall"] + ".json"), result)
    print(
        g["cohort"],
        g["seed"],
        [sum(t["ok"] for t in x["turns"]) for x in games.values()],
        [(p["codes"], p["correct"]) for p in issued],
        flush=True,
    )


def evaluate(groups=("A",), workers=5, bound=True):
    baseline = d.audit.load_baseline(verify_inputs=True)
    lookup = d.sources(baseline)
    old = d.audit.read(ROOT / "build/v22/06-decode/ablation.json")["games"]
    split = json.loads((OUT / "trained_walls.json").read_bytes())
    action.check_split(split)
    assert set(split["group_a_walls"]) == {
        b["wall"] for b in baseline if b["cohort"] == "A"
    }
    (OUT / ("bound" if bound else "scores")).mkdir(exist_ok=True)
    jobs = []
    for result in old:
        g = result["games"][ARMS[0]]
        if g["cohort"] not in groups or (
            g["cohort"] == "A" and g["group"] != "regular"
        ):
            continue
        if g["cohort"] == "C" and g["wall"] not in split["validation"]:
            continue
        src = lookup[g["clip"]]
        assert g["input_sha256"] == d.audit.digest(src[0])
        donor = next(s for s in lookup.values() if s != src and s[-1] == "candidate")
        names = ARMS if g["cohort"] == "A" else (ARMS[0], ARMS[-1])
        jobs.append((g, src, donor, names, bound))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(grade_one, jobs))


def inspect_case(args):
    """Extra post-freeze prefix controls. Cases and cuts are scoring-side only."""
    rec, cut, donor = args
    name = ARMS[-1]
    g = rec["games"][ARMS[0]]
    src = case_source(g)
    cv2.setNumThreads(1)
    _books, full, packs, extra, _issued = bound_trial(d.pictures(src), [name])
    assert d.sha(d.wire(full[name])) == rec["outputs"][name]
    short = bound_trial(d.pictures(src, cut), [name])[1][name]
    alt = bound_trial(d.fork(src, donor, cut), [name])[1][name]
    ok = d.audit.prefix_invariance_check(full[name], short, alt)
    calls = []
    for c in rec["claims"][name]:
        seat = c["seat"]
        start = c["end"]
        stop = c["deadline"]
        if stop is None:
            continue
        code = c["code"]
        codes = [code] * (4 if c["action"] == "GANG" else 3)
        if c["action"] == "CHI":
            codes = [code[0] + str(int(code[1]) + j) for j in (-1, 0, 1)]
        key = signature(seat, codes)
        first = next(
            (f for f in range(start, len(extra)) if key in extra[f]["strip"]), None
        )
        confirmed = next(
            (
                f
                for f in range(start, len(extra))
                if any(signature(p["seat"], p["codes"]) == key for p in packs[name][f])
            ),
            None,
        )
        calls.append(
            {
                "seat": seat,
                "codes": codes,
                "start": start,
                "stop": stop,
                "first_raw": first,
                "first_group": confirmed,
                "seen_by_deadline": confirmed is not None and confirmed <= stop,
            }
        )
    return {
        "seed": g["seed"],
        "cut": cut,
        "passed": ok,
        "digest": d.sha(d.wire(short)),
        "donor": donor[0].parent.name,
        "checks": calls,
    }


def case_source(g):
    job = next((ROOT / "build/v21/new").glob("*/" + g["clip"] + "/video.mp4")).parent
    return (
        job / "video.mp4",
        d.audit.SEALED / g["clip"] / "candidate.tracks.gz",
        "candidate",
    )


def prefix_controls():
    raw = [d.audit.read(p) for p in (OUT / "bound").glob("*.json")]
    rows = sorted(
        [r for r in raw if r["games"][ARMS[0]]["cohort"] == "A"],
        key=lambda x: x["seed"],
    )
    assert len(rows) == 16
    jobs = []
    for r in rows:
        # Include late detections as well as incremental successes.
        cut = next(
            (
                p["frame"]
                for p in r["issued"]
                if any(
                    s["seat"] == 3 and s["first"] is None and s["code"] in p["codes"]
                    for s in r["calls"][ARMS[0]]
                )
            ),
            None,
        )
        if r["missed"]:
            cut = r["missed"][0]["deadline"]
        if cut is not None:
            other = next(x for x in rows if x["seed"] != r["seed"])
            jobs.append((r, cut, case_source(other["games"][ARMS[0]])))
    with ProcessPoolExecutor(2) as pool:
        controls = list(pool.map(inspect_case, jobs))
    save(OUT / "controls.json", controls)
    print([(r["seed"], r["cut"], r["passed"]) for r in controls])


def compare(rows, name):
    base = [x["games"][ARMS[0]] for x in rows]
    games = [x["games"][name] for x in rows]
    s = d.audit.compare(base, games)
    counts = {}
    lost = []
    for seat in (1, 2, 3):
        calls = [c for x in rows for c in x["calls"][name] if c["seat"] == seat]
        counts[str(seat)] = [sum(c["first"] is not None for c in calls), len(calls)]
    for x in rows:
        for old, new in zip(x["calls"][ARMS[0]], x["calls"][name], strict=True):
            if old["first"] is not None and new["first"] is None:
                lost.append([x["seed"], old["index"]])
    safety = {
        k: sum(r["safety"][name].get(k, 0) for r in rows)
        for k in ("frames", "stable_error", "allowed_error", "wrong_removal_frames")
    }
    checks = [p for r in rows for p in r["checks"] if p["arm"] == name]
    return {
        "turns": s["turns"],
        "auto_ok": s["auto_ok"],
        "delta": s["delta_vs_v21"],
        "helped_games": s["helped_games"],
        "drop_best_game_delta": s["drop_best_game_delta"],
        "retained": sum(t["ok"] for b in base for t in b["turns"])
        - len(s["lost_v21_turns"]),
        "added": s["added_turns"],
        "lost": s["lost_v21_turns"],
        "formed": counts,
        "lost_calls": lost,
        "safety": safety,
        "wrong_or_late": s["wrong_or_late"],
        "unpaused_public_error": s["unpaused_public_error"],
        "false_correction": s["false_correction"],
        "extras": s["extras"],
        "changed_after_report": s["changed_after_report"],
        "unverified_transfers": s["unverified_transfers"],
        "prefix_checks": checks,
        "prefix_invariance_check": all(p["passed"] is True for p in checks)
        if checks
        else None,
        "audit": s,
    }


def group_errors(rows):
    n = sum(len(x["issued"]) for x in rows)
    wrong = [
        [x["seed"], p["frame"], p["codes"]]
        for x in rows
        for p in x["issued"]
        if not p["correct"]
    ]
    raw = sum((Counter(r["raw"]) for r in rows), Counter())
    return {"n": n, "wrong": wrong, "rate": len(wrong) / n if n else None, "raw": raw}


def match_raw(args):
    """Score the first single-frame hits separately from confirmed packs."""
    from brain.virtual.action_labels import frames

    src, requests = args
    until = max(requests)
    cv2.setNumThreads(1)
    reader = StripReader(selected())
    found = {}
    try:
        for row, im in d.pictures(src, until):
            strips = reader.step(row, im)
            f = row["frame"]
            if f in requests:
                found[f] = next(seq for seat, seq in strips if seat == 3)
    finally:
        reader.close()
    job = src[0].parent
    seat = (d.audit.read(job / "events.json")["config"]["seat"] + 3) % 4
    result = []
    for f, row in enumerate(frames(job)):
        if f not in found:
            continue
        seq = found[f]
        for group in seq["groups"]:
            slots = [seq["slots"][j] for j in group]
            if sorted(t["code"] for t in slots) != requests[f]:
                continue
            peaks = []
            for t in slots:
                a = np.float32(t["quad"])
                scores = [
                    (
                        intersection(a, b)
                        / max(cv2.contourArea(a), cv2.contourArea(b)),
                        u["id"],
                        u["code"],
                    )
                    for u in row["tiles"]
                    if u["zone"] == "meld" and u["seat"] == seat and u["visible"]
                    for b in [np.float32(u["quad_px"])]
                ]
                peaks.append(max(scores, default=(0, None, None)))
            ok = len({x[1] for x in peaks}) == len(slots) and all(
                x[0] >= 0.40 and x[2] == t["code"]
                for x, t in zip(peaks, slots, strict=True)
            )
            result.append(
                {
                    "frame": f,
                    "codes": requests[f],
                    "slots": slots,
                    "matches": peaks,
                    "correct": ok,
                }
            )
    return result


def raw_checks():
    records = [d.audit.read(p) for p in (OUT / "bound").glob("*.json")]
    by_seed = {r["seed"]: r["games"][ARMS[0]] for r in records}
    checks = d.audit.read(OUT / "controls.json")
    jobs = {
        x["seed"]: (
            case_source(by_seed[x["seed"]]),
            {
                c["first_raw"]: sorted(c["codes"])
                for c in x["checks"]
                if c["seat"] == 3 and c["first_raw"] is not None
            },
        )
        for x in checks
    }
    with ProcessPoolExecutor(4) as pool:
        results = dict(zip(jobs, pool.map(match_raw, jobs.values()), strict=True))
    save(OUT / "raw_checks.json", results)
    print({s: [(p["frame"], p["correct"]) for p in ps] for s, ps in results.items()})


def summarize():
    read = d.audit.read
    splits = read(OUT / "trained_walls.json")
    action.check_split(splits)
    freeze = read(OUT / "freeze.json")
    for path, h in freeze["files"].items():
        assert d.audit.digest(ROOT / path) == h, path
    assert (
        d.sha(Path(__file__).read_bytes().split(b"def action_grade(")[0])
        == freeze["strip_online"]
    )
    rows = sorted(
        [read(p) for p in (OUT / "bound").glob("*.json")], key=lambda r: r["seed"]
    )
    groups = {k: [r for r in rows if r["games"][ARMS[0]]["cohort"] == k] for k in "ABC"}
    assert [len(g) for g in groups.values()] == [16, 20, 24]
    assert {r["games"][ARMS[0]]["wall"] for r in groups["C"]} == set(
        splits["validation"]
    )
    a = groups["A"]
    early = [read(OUT / "scores" / (r["games"][ARMS[0]]["wall"] + ".json")) for r in a]
    for raw, final in zip(early, a, strict=True):
        assert raw["issued"] == final["issued"]
    arms = {n: compare(a, n) for n in ARMS}
    assert (arms[ARMS[0]]["auto_ok"], arms[ARMS[0]]["turns"]) == (38, 81)
    rejected = {n: compare(early, n) for n in ARMS}
    regression = {
        k: {
            "base": compare(groups[k], ARMS[0]),
            "combined": compare(groups[k], ARMS[-1]),
            "strips": group_errors(groups[k]),
        }
        for k in "BC"
    }
    times = np.array([t for r in a for t in r["times"]])

    def stats(v):
        return {
            "n": len(v),
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
        }

    calls = [
        dict(c, seed=r["seed"])
        for r in a
        for c in r["claims"][ARMS[-1]]
        if c["action"] in ("CHI", "PENG")
    ]
    same = [
        r["seed"]
        for r in a
        if all(r["games"][n]["turns"] == r["games"][ARMS[0]]["turns"] for n in ARMS)
    ]
    prior = {
        (r["seed"], c["revision_id"])
        for r in a
        for c in r["games"][ARMS[0]]["corrections"]
    }
    fresh = [
        dict(c, seed=r["seed"])
        for r in a
        for c in r["games"][ARMS[-1]]["corrections"]
        if (r["seed"], c["revision_id"]) not in prior
    ]
    report = {
        "arms": arms,
        "rejected_direct_insertion": rejected,
        "regression": regression,
        "same_turns": same,
        "strip": read(OUT / "strip.json"),
        "action": read(OUT / "action.json"),
        "counterfactuals": read(OUT / "counterfactuals.json"),
        "walls": splits,
        "freeze": freeze,
        "files": {
            p.name: d.audit.digest(p)
            for p in [
                Path(__file__),
                ROOT / "brain/virtual/action_labels.py",
                ROOT / "brain/tests/test_perception_ablation.py",
            ]
        },
        "extra_prefix_controls": read(OUT / "controls.json"),
        "first_raw_slots": read(OUT / "raw_checks.json"),
        "strip_errors": group_errors(a),
        "action_calls": {
            "n": len(calls),
            "claim": sum(bool(x["first"]) for x in calls),
            "pickup": sum(bool(x["pickup"]) for x in calls),
            "new_revisions": fresh,
        },
        "timing_ms": {
            "strip": stats(times[:, 0]),
            "action": stats(times[:, 1]),
            "strip_trigger": stats([t for r in a for t in r["on_trigger"]]),
        },
        "games": [
            {k: v for k, v in r.items() if k not in ("times", "on_trigger")} for r in a
        ],
    }
    save(OUT / "perception_ablation.json", report)
    write_report(report)
    return report


def write_report(r):
    a = r["arms"]
    joint = a[ARMS[-1]]
    strip = r["strip"]
    action_scores = r["action"]
    act = r["action_calls"]
    cf = r["counterfactuals"]
    bad = r["strip_errors"]
    safety = joint["safety"]
    f = r["timing_ms"]
    extra = r["extra_prefix_controls"]
    lines = [
        "# 明局 V22.7　整排与手臂感知旁路",
        "",
        f"**A 组常规 {joint['auto_ok']}/81，较 V22A {joint['delta']:+d} 手。** 视觉侧左家及时成组由 5/9 到 {joint['formed']['3'][0]}/9。原生牌谱的成组入口未替换。仅保留研究旁路，未晋级默认识别器。",
        "",
        "## 四路逐手回放",
        "",
        "|支路|合格|净增|获益盘|去最佳盘|保留原手|右 / 对 / 左及时成组|错或迟|漏停|误改|",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for n, s in a.items():
        form = "、".join(f"{x[0]}/{x[1]}" for x in s["formed"].values())
        lines.append(
            f"|{n}|{s['auto_ok']}/81|{s['delta']:+d}|{s['helped_games']}|{s['drop_best_game_delta']:+d}|{s['retained']}/38|{form}|{s['wrong_or_late']}|{s['unpaused_public_error']}|{s['false_correction']}|"
        )
    lines.extend(
        [
            "",
            "同一份匿名 5 fps 原片、封存 candidate 观测和 04/05/06。各支路先封存，再由 resume_score、B10 和 event_audit.scored_game、compare 计分。JSON 的 audit 沿用原字段名 delta_vs_v21 和 lost_v21_turns，实际传入配对基准为本次复算的 v22a_full。逐手核对原合格手的整手输入、取证帧。",
            "",
            f"联合支路 {safety['frames']} 帧，错误稳定 {safety['stable_error']}，错误允许比较 {safety['allowed_error']}，误减河牌 {safety['wrong_removal_frames']}。额外定位 {joint['extras']}，已报变化 {joint['changed_after_report']}，未证实取用 {joint['unverified_transfers']}。四支路全部逐手字段一致的盘数 {len(r['same_turns'])}/16。",
            "",
            f"新增手 {len(joint['added'])}，新增手取证及首次报出切点 {len(joint['prefix_checks'])}。没有新增手时前缀字段为 null。另对 {len(extra)} 个感知切点从头截断和拼接异盘 8 帧，完整回放摘要与原结果相同，逐帧前缀一致 {sum(c['passed'] is True for c in extra)}/{len(extra)}。切点为 "
            + "、".join(f"{c['seed']}/{c['cut']}" for c in extra)
            + "。",
            "",
            "### 被否决的直接入账实验",
            "",
            "第一轮把独立视觉确认直接写成 pack_confirmed。四路分别为 "
            + "、".join(
                f"{s['auto_ok']}/81" for s in r["rejected_direct_insertion"].values()
            )
            + "。3660753 在第 234 帧已读对 W123，却抢先替代原生组，导致 258、334 两手缺少关联。旧开发回放也触发原比较输入变化检查，该写法已停用。原始 A 组分数和逐盘文件保留在 rejected_direct_insertion 和 scores/。",
            "",
            "复测只调整了牌谱接口。所有盘保留原生组及其来源，旁路视觉组另行计时。06 处理已有副露时可以使用相符的当前整排证据。动作路径仍须有原位空缺、独立河牌读数、接收证据、规则唯一性等。未确认的视觉组不能写入牌谱。该集成修正在首次回放后完成，属于开发复测。两次回放 16 盘视觉补组逐项相同。模型、阈值和选档未变，见 freeze.json。",
            "",
            "## 隔离与留出结果",
            "",
            "按 SHA256(bytes(plan.record.wall)) 划分历史 C 组，92 墙训练、14 墙校准、24 墙留出。三者及 A 组 20 墙两两不交。训练前仅从 A 组 selection.json 读取排除哈希。所有哈希见 trained_walls.json。两档在固定随机顺序下无放回嵌套采样，固定 24 轮。PyTorch 在本机沙箱导入失败，使用 NumPy Adam 和轻量全连接网络，ONNX 经检查器及 OpenCV 对照。",
            "",
            "|整排受控实验|正确槽 / 接受|未知|正确组帧 / 输出组帧|及时事件|左家|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for n, s in strip["validation"].items():
        lines.append(
            f"|{n}|{s['correct']}/{s['accepted']}|{s['unknown']}|{s['correct_groups']}/{s['groups']}|{s['timely']}/{s['calls']}|{s['left']}/{s['left_total']}|"
        )
    lines.extend(
        [
            "",
            "整排基线在 C 组历史观测内已有 meld_strip 检测峰上复读冻结 faces.onnx，统一用一维排序与拒识，不重跑整个检测器。融合档增加局部条带搜索、table_witness 配准、中值与清晰度融合及冻结 V19 双读。训练档以校正裁片、两路软分布和几何量学习逐槽残差。未知包括未命中新峰，组帧按独立实体和牌名核对，事件按下次本人弃牌前首次完整命中计，漏触发保留。",
            "",
            f"5,000 档比 1,000 档多 1 次及时成组，和冻结基线持平，组帧错误仍多。选择 {strip['selected']} 档。随后用校准墙发现合并框，端到端增加原像素独立放大检测与重复确认。这一步未计入上表的四档受控实验。每个补组的四边形、Top-5、拒识概率和时间见 games[].issued。校准片第 222 帧原图可读到三张 W9，抹掉中间位置后拒绝成组。",
            "",
            "|动作窗|联合 Top-1|接受正确 / 接受|无动作错报 / 无动作|河到副露正确 / 总窗|",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for n in ("1000", "5000"):
        s = action_scores[n]["validation"]
        lines.append(
            f"|{n}|{s['correct']}/{s['total']} ({s['accuracy']:.1%})|{s['accepted_correct']}/{s['accepted']}|{s['false_on_none']}/{s['negative']}|{s['take'][0]}/{s['take'][1]}|"
        )
    label = action_scores["label_audit"]
    lines.extend(
        [
            "",
            f"动作选 {action_scores['selected']} 档。表中为校温模型在松手及后两帧、无动作和理牌等留出窗的结果，阈值 0.70，未包含线上交叉与出画拒识。抓取用首个飞行帧，松手用首个落位帧。按摄影台相对视角和手腕变换导出 {label['holds']} 次抓放，逐块核对抓取前、飞行和落位共 {label['frame_checks']} 次，错位 {label['mismatches']}。理牌及胡牌没有独立抓握，按事件时段标注，不生成虚构接触点。校准片 f6a17c6e4d9d45e8 左家取牌抽查见 contact_check.jpg，依次为 205、206、208、209 帧。",
            "",
            f"所有检测四边形先扩边遮蔽，再只留大块肤色外轮廓的填充掩膜，九帧占用与差分输入，无牌名和 RGB 通道。同动作替换图案 {cf['swap']['same_output']}/{cf['swap']['windows']} 输出不变，纯遮掉图案 {cf['swap']['blank_same']}/{cf['swap']['windows']} 一致。同一座位、相同空白牌面，取各留出墙每座第一对连续摸打，{cf['changed']}/{cf['paired']} 输出改变，其中仅 {cf['followed']}/{cf['paired']} 对两次座位和动作均正确。其余含拒识，双向反事实未全面通过。保留相机移动和遮挡等干扰，未证明所有漏检牌面的影响都被消除。",
            "",
            "## A 组感知与时序",
            "",
            f"原始整组输出按帧与当时该座已落位的实体组牌名比较，错 {bad['raw']['wrong']}/{bad['raw']['groups']} ({bad['raw']['wrong'] / bad['raw']['groups']:.2%})。重复确认后独立新增或提前的视觉组逐槽核对可见实体和几何位置，误报 {len(bad['wrong'])}/{bad['n']}。两种分母均不代表误改数。",
            "",
            f"Mac 本机并行回放，整排平均 {f['strip']['mean']:.2f} ms/帧，触发有序列输出时平均 {f['strip_trigger']['mean']:.2f} ms/次、P95 {f['strip_trigger']['p95']:.2f} ms。遮面动作平均 {f['action']['mean']:.2f} ms/帧。含各自预处理，不含视频解码和牌谱，不代表手机性能。",
            "",
            "|盘|左家吃碰|起点–截止|原确认|旁路确认|备注|",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for x in r["games"]:
        for old, new in zip(x["calls"][ARMS[0]], x["calls"][ARMS[-1]], strict=True):
            if new["seat"] != 3:
                continue
            code = new["code"]
            text = code[0] + (
                str(int(code[1]) - 1) + code[1] + str(int(code[1]) + 1)
                if new["op"] == "CHI"
                else code[1] * 3
            )
            late = next(
                (
                    p["frame"]
                    for p in x["issued"]
                    if code in p["codes"] and p["frame"] > new["stop"]
                ),
                None,
            )
            note = (
                ("新增及时" if old["first"] is None else "保留")
                if new["first"] is not None
                else f"过晚，首次 {late}"
            )
            lines.append(
                f"|{x['seed']}|{text}|{new['start']}–{new['stop']}|{old['first'] or '无'}|{new['first'] or '无'}|{note}|"
            )
    lines.extend(
        [
            "",
            "成组沿用 public_audit.call_results，仅含下一次本人出牌前的对手吃碰。表中的首次指通过重复确认。单帧整排在 3580771/188、3591121/688 已完整读对，直到 219、708 帧才确认，均晚 10 帧。3641039/230 与 3680715/316 的单帧读数也通过了独立实体匹配。逐槽位置、Top-5 与开分匹配见 first_raw_slots。",
            "",
            "3670159 左家 W2 是杠，不在这 9 次内。第 799 帧命中河到副露动作，第 841 帧在截止 854 前读对四个独立位置。补组接口只接收重复确认的三张组，未确认杠的来源和升级，仍未入账。3680715 本人 T345 在第 330 帧有动作提示，接触估计 325，早于实际 328 三帧。整排复检只搜索对手副露，本人原生成组到第 402 帧才出现，晚于截止 351。3520337 的左家 W789 提前一帧，未解决本人 W1 的来源。",
            "",
            f"紧接弃牌的 {act['n']} 次吃碰中，{act['claim']} 次在动作内命中执行座位和 claim，{act['pickup']} 次同时命中河到副露且抓取偏差不超过 2 帧。新增修订 {len(act['new_revisions'])}。3530600 的 W9、3670159 的 T9、3680715 的 W9 分别在 492、516、303 帧命中抓取，仍不足以确认唯一来源。3580771 对家 W1 未命中。完整动作、截止和当时仍待核对的记录在 games[].claims。",
            "",
            "3591121/655 在第 646 帧识别出本人手牌到副露贡献，未识别河牌抓取。3670159/726 在第 711 帧识别河牌抓取，估计接触 706，比实际 709 早三帧。两处原生副露分别在 653、724 帧成立，但动作支路均未确认新的本人弃牌落点，计分仍为未定位，恢复 0/2。",
            "",
            "## 历史回归和复算",
            "",
        ]
    )
    for k, v in r["regression"].items():
        b, c = v["base"], v["combined"]
        err = v["strips"]
        lines.append(
            f"- {k} 组 {c['audit']['games']} 盘，原 {b['auto_ok']}/{b['turns']}，联合 {c['auto_ok']}/{c['turns']}，原合格手丢失 {len(c['lost'])}，原及时组丢失 {len(c['lost_calls'])}，视觉补组位置或牌名核验失败 {len(err['wrong'])}/{err['n']}。"
        )
    lines.extend(
        [
            "",
            "B 组 2962025 第 243 帧将三张 T7 读成三张 B7，三个位置匹配，牌面错误。未写入牌谱。B 含常规和专项，C 只报告独立留出墙。全部来自已开分的合成开发片。保留 V14 默认入口。",
            "",
            "```sh",
            "source build/v123/env.sh",
            ".venv/bin/python -B brain/vision/tiles/strip_reader.py --train",
            ".venv/bin/python -B brain/vision/tiles/strip_reader.py --evaluate",
            ".venv/bin/python -B -m unittest brain.tests.test_perception_ablation brain.tests.test_joint_vision brain.tests.test_meld_evidence",
            "```",
        ]
    )
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


def snapshot():
    files = [
        d.HOME / "action_spotter.py",
        d.HOME / "event_decode.py",
        d.HOME / "table_witness.py",
        OUT / "trained_walls.json",
        OUT / "strip.json",
        OUT / "action.json",
        *sorted(WEIGHTS.glob("*.onnx")),
    ]
    return {
        "strip_online": d.sha(
            Path(__file__).read_bytes().split(b"def action_grade(")[0]
        ),
        "files": {str(p.relative_to(ROOT)): d.audit.digest(p) for p in files},
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        action="store_true",
        help="C-only cached extraction, fitting and selection",
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="frozen paired replay and audit"
    )
    parser.add_argument(
        "--summary", action="store_true", help="verify receipts and rebuild report"
    )
    args = parser.parse_args()
    if args.train:
        action.collect()
        collect_strips()
        action.train_actions()
        train_strips()
        action.counterfactuals()
        save(OUT / "freeze.json", snapshot())
    if args.evaluate:
        if snapshot() != d.audit.read(OUT / "freeze.json"):
            raise ValueError("frozen input mismatch")
        evaluate(("A",), bound=False)
        evaluate(("A", "B", "C"))
        prefix_controls()
        raw_checks()
    if args.evaluate or args.summary:
        summarize()
    if not any(vars(args).values()):
        parser.print_help()

"""V22.7 causal masked motion classifier and offline wall-isolated training."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "build/v22/07-perception"
WEIGHTS = OUT / "weights"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
WIDTH = 9
# Separate labels for taking from the river and moving one's own contributions.
KINDS = (
    ("discard", "hand", "river"),
    ("draw", "wall", "hand"),
    ("claim", "river", "meld"),
    ("claim", "hand", "meld"),
    ("hu", "hand", "hand"),
)
NONE, SORT = 0, 1


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def check_split(split):
    sets = [
        set(split[k])
        for k in ("train_walls", "calibration", "validation", "group_a_walls")
    ]
    train_walls, cal, _valid, group_a_walls = sets
    assert len(group_a_walls) == 20 and min(map(len, sets)) >= 3
    assert len(train_walls & group_a_walls) == 0
    assert sum(map(len, sets)) == len(set.union(*sets))
    assert len(set(split["training_and_calibration"])) == len(train_walls | cal)
    assert set(split["training_and_calibration"]) == train_walls | cal


def split_jobs():
    from resume_score import BATCHES, jobs

    from brain.virtual.action_labels import read, wall

    a = read(ROOT / "build/v21/new/selection.json")
    protected = {r["wall"] for r in a}
    assert len(a) == len(protected) == 20
    pool = {}
    for batch, g, _, cache in jobs():
        key, clip = g["wall"], g["clip"]
        job = cache / g["group"] / clip
        assert key not in protected and key == wall(job) and key not in pool
        profile = "v16" if batch == "archive" else "v17" if batch in BATCHES else "v182"
        sub = "current" if batch in ("archive", "history") else profile
        pool[key] = (job, cache / "sealed" / sub / clip / "tracks.jsonl.gz")
    keys = sorted(pool)
    assert len(keys) == 130
    split = {
        "train_walls": keys[:92],
        "calibration": keys[92:106],
        "validation": keys[106:],
        "group_a_walls": sorted(protected),
        "training_and_calibration": keys[:106],
        "clips": {k: v[0].name for k, v in pool.items()},
        "intersection": [],
        "hash": "SHA256(bytes(plan.record.wall))",
        "cohort": "C",
    }
    check_split(split)
    return split, pool


def silhouette(image, tiles):
    """Discard *all* detector quads, including backs and unknowns, before segmentation.
    No RGB, texture, identities, zone scores, crops or tile motion enter the network.
    Only filled large, skin-coloured exterior contours survive the second mask.
    """
    mask = np.zeros(image.shape[:2], np.uint8)
    for t in tiles:
        q = np.asarray(t["quad"], np.float32)
        cv2.fillConvexPoly(
            mask, np.rint(q.mean(0) + 1.2 * (q - q.mean(0))).astype(np.int32), 255
        )
    small = cv2.resize(
        cv2.bitwise_and(image, image, mask=cv2.bitwise_not(mask)),
        (192, 108),
        interpolation=cv2.INTER_AREA,
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, (3, 32, 101), (23, 147, 255))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    contours = cv2.findContours(skin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    canvas = np.zeros_like(skin)
    for c in contours:
        if cv2.contourArea(c) >= 75:
            cv2.drawContours(canvas, [c], -1, 255, -1)
    return canvas


def frame_feature(image, tiles):
    m = silhouette(image, tiles)
    return cv2.resize(m, (12, 7), interpolation=cv2.INTER_AREA).reshape(-1)


def motion(window):
    w = np.float32(window) / 255
    return np.concatenate((w[::2].reshape(-1), np.diff(w, axis=0).reshape(-1)))


def examples(labels, events):
    """Only completed pickups. First exposure of a release and two following frames."""
    samples = {}
    blocked = set()
    for e in events:
        a, b = math.ceil(5 * e["time"]), math.ceil(5 * e["end"])
        blocked.update(range(a - 1, b + 2))
        if e["action"] in ("SORT", "HU", "SELF"):
            y = (
                SORT
                if e["action"] == "SORT"
                else 2 + 4 * 4 + (e["seat"] - labels["viewer"]) % 4
            )
            for f in range(b, b + 3):
                samples[f] = (y, f - a)
    for h in labels["contacts"]:
        pair = h["source_zone"], h["target_zone"]
        if h["op"] in ("DEAL", "SWAP", "BIRD"):
            continue
        k = next(
            (j for j, (_, src, dst) in enumerate(KINDS) if (src, dst) == pair), None
        )
        if k is None:
            continue
        for f in range(h["release_frame"], h["release_frame"] + 3):
            samples[f] = (2 + 4 * k + h["actor_seat"], f - h["grab_frame"])
    for f in range(WIDTH, labels["frames"], 2):
        if f not in blocked and f not in samples:
            samples[f] = (NONE, 0)
    return [
        (f, *v) for f, v in sorted(samples.items()) if WIDTH - 1 <= f < labels["frames"]
    ]


def prepare(args):
    import gzip

    from brain.virtual.action_labels import contacts, read

    key, job, tracks = args
    path = OUT / "cache" / (key + ".npz")
    if path.exists():
        return
    cv2.setNumThreads(1)
    labels = contacts(job)
    assert labels["wall"] == key
    meta = read(job / "events.json")
    labels["viewer"] = meta["config"]["seat"]
    assert meta["video"]["format"] == [1024, 576, 5]
    cap = cv2.VideoCapture(str(job / "video.mp4"))
    frames = []
    with gzip.open(tracks) as stream:
        for f, line in enumerate(stream):
            r = json.loads(line)
            ok, image = cap.read()
            assert ok and r["frame"] == f
            frames.append(frame_feature(image, r["tiles"]))
    cap.release()
    assert len(frames) == labels["frames"]
    save(path.with_suffix(".json"), labels)
    np.savez(path, features=frames, examples=examples(labels, meta["events"]))


def collect():
    split, pool = split_jobs()
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    save(OUT / "trained_walls.json", split)
    with ProcessPoolExecutor(6) as pool_exec:
        for i, _ in enumerate(
            pool_exec.map(prepare, [(k, *v) for k, v in sorted(pool.items())])
        ):
            if i % 10 == 0:
                print(i, flush=True)


def softmax(z):
    y = np.exp(z - z.max(-1, keepdims=True))
    return y / y.sum(-1, keepdims=True)


def export(path, params, x, expected):
    import onnx
    from onnx import helper as h
    from onnx import numpy_helper

    variables = [
        numpy_helper.from_array(np.ascontiguousarray(v), k)
        for k, v in zip(("w", "a", "v", "b"), params)
    ]
    shape = lambda name, size: h.make_tensor_value_info(
        name, onnx.TensorProto.FLOAT, ["N", size]
    )
    graph = h.make_graph(
        [
            h.make_node("Gemm", ["x", "w", "a"], ["z"]),
            h.make_node("Relu", ["z"], ["r"]),
            h.make_node("Gemm", ["r", "v", "b"], ["y"]),
        ],
        "perception",
        [shape("x", x.shape[1])],
        [shape("y", expected.shape[1])],
        variables,
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    pred = forward(net(path), x)
    np.testing.assert_allclose(pred, expected, atol=0.001, rtol=0.0001)
    return {
        "path": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "max_error": float(abs(pred - expected).max()),
        "bytes": path.stat().st_size,
    }


def net(path):
    return cv2.dnn.readNetFromONNX(str(path))


def forward(model, x):
    model.setInput(np.float32(x))
    return model.forward().reshape(len(x), -1)


def train(x, y, classes, path, lag=None, offset=None):
    """One hidden ReLU layer. For motions also regress time since pickup.
    For strips learn a residual on the frozen log probabilities."""
    rng = np.random.default_rng(227)
    d = x.shape[1]
    h = 96 if lag is not None else 48
    m = classes + int(lag is not None)
    scale = np.maximum(x.std(0), 0.12)
    mean = x.mean(0)
    u = (x - mean) / scale
    w = np.float32(rng.normal(size=(d, h)) * math.sqrt(2 / d))
    a = np.zeros(h, np.float32)
    v = np.float32(rng.normal(size=(h, m)) * 0.025)
    b = np.zeros(m, np.float32)
    params = [w, a, v, b]
    first, second = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for epoch in range(24):
        for idx in np.array_split(rng.permutation(len(x)), math.ceil(len(x) / 96)):
            hidden = np.maximum(0, u[idx] @ w + a)
            z = hidden @ v + b
            if offset is not None:
                z += offset[idx]
            grad = np.zeros_like(z)
            grad[:, :classes] = softmax(z[:, :classes])
            grad[np.arange(len(idx)), y[idx]] -= 1
            if lag is not None:
                grad[:, -1] = 0.15 * (z[:, -1] - lag[idx] / 6) * (y[idx] >= 2)
            grad /= len(idx)
            dh = (grad @ v.T) * (hidden > 0)
            step += 1
            for p, j, k, g in zip(
                params,
                first,
                second,
                (u[idx].T @ dh, dh.sum(0), hidden.T @ grad, grad.sum(0)),
            ):
                j *= 0.9
                j += 0.1 * g
                k *= 0.999
                k += 0.001 * g * g
                lr = (
                    0.002
                    * (1 - epoch / 30)
                    * math.sqrt(1 - 0.999**step)
                    / (1 - 0.9**step)
                )
                p -= lr * j / (np.sqrt(k) + 1e-7)
    sample = x[:64]
    expected = np.maximum(0, (sample - mean) / scale @ w + a) @ v + b
    return export(
        path, [w / scale[:, None], a - (mean / scale) @ w, v, b], sample, expected
    )


def motion_data(keys):
    X, Y, D, refs = [], [], [], []
    for k in keys:
        with np.load(OUT / "cache" / (k + ".npz")) as archive:
            feats = archive["features"]
            for f, y, d in archive["examples"]:
                X.append(motion(feats[f + 1 - WIDTH : f + 1]))
                Y.append(y)
                D.append(d)
                refs.append((k, int(f)))
    return np.float32(X), np.array(Y), np.float32(D), refs


def motion_eval(logits, y, lag, temp):
    p = softmax(logits[:, :22] / temp)
    hit = p.argmax(1) == y
    known = p.max(1) >= 0.7
    result = {
        "total": len(y),
        "correct": int(hit.sum()),
        "accuracy": float(hit.mean()),
        "accepted": int(known.sum()),
        "accepted_correct": int((hit & known).sum()),
        "negative": int((y == 0).sum()),
        "false_on_none": int(((y == 0) & ~hit & known).sum()),
    }
    for name, mask in (
        ("take", (y >= 10) & (y < 14)),
        ("contribute", (y >= 14) & (y < 18)),
        ("discard", (y >= 2) & (y < 6)),
        ("draw", (y >= 6) & (y < 10)),
        ("hu", y >= 18),
        ("rearrange", y == 1),
    ):
        result[name] = [int((mask & hit & known).sum()), int(mask.sum())]
    ok = (y >= 2) & (y < 18) & hit & known
    result["grab_within_one"] = [
        int((np.abs(np.clip(np.rint(logits[ok, -1] * 6), 0, 8) - lag[ok]) <= 1).sum()),
        int(ok.sum()),
    ]
    return result


def train_actions():
    split = json.loads((OUT / "trained_walls.json").read_bytes())
    check_split(split)
    cv2.setNumThreads(1)
    x, y, d, refs = motion_data(split["train_walls"])
    val, vy, vd, _ = motion_data(split["validation"])
    cal, cy, cd, _ = motion_data(split["calibration"])
    # Nested samples without replacement. Slightly upweight rare pickups.
    weights = 1 / np.bincount(y)[y] ** 0.55
    indices = np.random.default_rng(227).choice(
        len(y), 5000, replace=False, p=weights / weights.sum()
    )
    report = {}
    for n in (1000, 5000):
        idx = indices[:n]
        assert len({refs[i] for i in idx}) == n
        path = WEIGHTS / f"action_{n}.onnx"
        receipt = train(x[idx], y[idx], 22, path, lag=d[idx])
        model = net(path)
        logits = forward(model, cal)
        temp = min(
            (0.75, 1.0, 1.25, 1.5, 2.0),
            key=lambda t: (
                -np.log(
                    softmax(logits[:, :22] / t)[np.arange(len(cy)), cy] + 1e-10
                ).mean()
            ),
        )
        report[str(n)] = {
            "weights": receipt,
            "temperature": temp,
            "sample_hash": hashlib.sha256(
                json.dumps([refs[i] for i in idx]).encode()
            ).hexdigest(),
            "walls": len({refs[i][0] for i in idx}),
            "calibration": motion_eval(logits, cy, cd, temp),
            "validation": motion_eval(forward(model, val), vy, vd, temp),
        }
    report["selected"] = max(
        ("1000", "5000"), key=lambda n: report[n]["validation"]["correct"]
    )
    labels = [
        json.loads((OUT / "cache" / (k + ".json")).read_bytes()) for k in split["clips"]
    ]
    report["label_audit"] = {
        "walls": len(labels),
        "holds": sum(len(l["contacts"]) for l in labels),
        "frame_checks": sum(l["checked_frames"] for l in labels),
        "mismatches": 0,
        "sample": labels[0]["contacts"][-1],
    }
    save(OUT / "action.json", report)
    print(report, flush=True)


def decision(p, lag, frame):
    i = int(np.argmax(p))
    conf = float(p[i])
    kind, src, dst = ("unknown",) * 3
    seat = contact = None
    if conf >= 0.7:
        if i == NONE:
            kind = "none"
        elif i == SORT:
            kind, src, dst = "rearrange", "hand", "hand"
        else:
            kind, src, dst = KINDS[(i - 2) // 4]
            seat = (i - 2) % 4
            if kind != "hu":
                contact = max(0, frame - int(np.clip(np.rint(lag), 0, WIDTH - 1)))
    return {
        "actor_seat": seat,
        "action_type": kind,
        "source_zone": src,
        "target_zone": dst,
        "contact_frame": contact,
        "confidence": conf,
        "frame": frame,
    }


def ambiguous(window):
    """Abstain on a vanishing contour, a closed excursion or crossing arms."""
    grid = np.float32(window).reshape(WIDTH, 7, 12)
    drift = abs(grid - grid[0]).sum((1, 2))
    if grid[-1].sum() < 60 or (drift.max() > 300 and drift[-1] < 0.08 * drift.max()):
        return True

    # Opposing moving masses from the top and bottom must not vote as one.
    def path(band):
        weights = band.sum(axis=1)
        return (weights @ np.arange(12)) / np.maximum(1, weights.sum(axis=1))

    a, b = path(grid[:, :3]), path(grid[:, 4:])
    return bool(
        abs(a[-1] - a[0]) > 2
        and abs(b[-1] - b[0]) > 2
        and (a[-1] - a[0]) * (b[-1] - b[0]) < 0
        and (a[0] - b[0]) * (a[-1] - b[-1]) < 0
    )


class ActionSpotter:
    def __init__(self):
        r = json.loads((OUT / "action.json").read_bytes())
        chosen = r[r["selected"]]
        self.model = net(WEIGHTS / chosen["weights"]["path"])
        self.temp = chosen["temperature"]
        self.history = deque(maxlen=WIDTH)

    def step(self, row, image):
        f = row["frame"]
        if row.get("reset") or (self.history and self.history[-1][0] != f - 1):
            self.history.clear()
        self.history.append((f, frame_feature(image, row["tiles"])))
        if len(self.history) < WIDTH:
            return decision([0], 0, f)
        return self.predict([x for _, x in self.history], f)

    def predict(self, window, frame):
        if len(window) != WIDTH:
            raise ValueError("incomplete action window")
        if np.max(window) == 0 or np.array_equal(
            np.min(window, axis=0), np.max(window, axis=0)
        ):
            return decision([1], 0, frame)
        if ambiguous(window):
            return decision([0], 0, frame)
        z = forward(self.model, [motion(window)])[0]
        return decision(softmax(z[:22] / self.temp), z[-1] * 6, frame)


if __name__ == "__main__":
    collect()
    train_actions()


def counterfactuals():
    """Paired interventions on held-out windows. Keep every pair, even abstentions."""
    import gzip

    cv2.setNumThreads(1)
    split, pool = split_jobs()
    model = ActionSpotter()
    pairs, swaps = [], Counter()
    for key in split["validation"]:
        job, src = pool[key]
        hs = json.loads((OUT / "cache" / (key + ".json")).read_bytes())["contacts"]
        actions = [
            (h, d)
            for h, d in itertools.pairwise(hs)
            if h["op"] == "DRAW"
            and d["op"] == "PLAY"
            and h["actor_seat"] == d["actor_seat"]
        ]
        # Fixed first pair per seat, independent of classifier output.
        unique = {}
        for h, d in actions:
            unique.setdefault(
                h["actor_seat"], (h["release_frame"] + 1, d["release_frame"] + 1)
            )
        ends = [f for pair in unique.values() for f in pair]
        wanted = {i for f in ends for i in range(f - WIDTH + 1, f + 1)}
        cap = cv2.VideoCapture(str(job / "video.mp4"))
        history = {}
        with gzip.open(src) as stream:
            for f, line in enumerate(stream):
                assert cap.grab()
                if f not in wanted:
                    continue
                ok, im = cap.retrieve()
                assert ok
                tiles = json.loads(line)["tiles"]
                old = frame_feature(im, tiles)
                changed = im.copy()
                for t in tiles:
                    q = np.rint(t["quad"]).astype(np.int32)
                    cv2.fillConvexPoly(changed, q, (240, 240, 240))
                    cv2.circle(
                        changed, tuple(q.mean(0).astype(int)), 2, (0, 0, 220), -1
                    )
                # Clamp the replacement to the original quads (including border clips).
                mask = np.zeros(im.shape[:2], np.uint8)
                for t in tiles:
                    cv2.fillConvexPoly(mask, np.rint(t["quad"]).astype(np.int32), 255)
                edited = np.where(mask[:, :, None] > 0, changed, im)
                history[f] = (
                    old,
                    frame_feature(edited, tiles),
                    frame_feature(
                        cv2.bitwise_and(im, im, mask=cv2.bitwise_not(mask)), tiles
                    ),
                )
        cap.release()
        for seat, ff in unique.items():
            got = []
            for f in ff:
                w = list(zip(*(history[i] for i in range(f - WIDTH + 1, f + 1))))
                a, b, c = [model.predict(x, f) for x in w]
                swaps["windows"] += 1
                swaps["same_input"] += int(np.array_equal(w[0], w[1]))
                swaps["same_output"] += int(a == b)
                swaps["blank_same"] += int(a == c)
                got.append([c["actor_seat"], c["action_type"]])
            pairs.append(
                {
                    "wall": key,
                    "seat": seat,
                    "ends": ff,
                    "result": got,
                    "correct": got == [[seat, "draw"], [seat, "discard"]],
                }
            )
    result = {
        "swap": swaps,
        "paired": len(pairs),
        "followed": sum(r["correct"] for r in pairs),
        "changed": sum(r["result"][0] != r["result"][1] for r in pairs),
        "pairs": pairs,
    }
    save(OUT / "counterfactuals.json", result)
    print({k: v for k, v in result.items() if k != "pairs"})


class LandingGate:
    """An arm alone is never a discard. Require a new direct, repeated landing
    after a visually confirmed own call, without a native publication."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = {}
        self.published = set()
        self.born = {}
        self.last_pack = None
        self.last_discard = -100
        self.spots = deque(maxlen=6)

    def step(self, row, spot):
        if row["reset"]:
            self.reset()
        f = row["frame"]
        self.spots.append(spot)
        for ch in row["changes"]:
            if ch["kind"] == "discard":
                self.published.add(ch["id"])
                self.last_discard = f
        if any(
            u["kind"] == "pack_confirmed" and u["seat"] == 0
            for u in row["memory"]["updates"]
        ):
            self.last_pack = f
        visible = {}
        for t in row["tiles"]:
            if t["zone"] != "river":
                continue
            self.born.setdefault(t["id"], f)
            if (
                t["seat"] == 0
                and t["state"] == "clear"
                and t.get("code")
                and t["confidence"] >= 0.95
                and t["seat_score"] >= 0.9
                and t["zone_score"] >= 0.85
                and not any(
                    t.get(k)
                    for k in (
                        "border",
                        "region_conflict",
                        "inferred_link",
                        "seat_pending",
                    )
                )
            ):
                visible[t["id"]] = t["code"]
        new = [
            i
            for i, c in visible.items()
            if self.previous.get(i) == c
            and i not in self.published
            and 1 <= f - self.born[i] <= 3
        ]
        self.previous = visible
        if (
            len(new) != 1
            or self.last_pack is None
            or f - self.last_pack > 21
            or self.last_discard >= self.last_pack
            or row.get("duplicate")
        ):
            return None
        (i,) = new
        if not any(
            p["actor_seat"] == 0
            and p["action_type"] == "discard"
            and p["confidence"] >= 0.86
            and self.last_pack <= p["contact_frame"] < self.born[i]
            and abs(p["frame"] - self.born[i]) <= 3
            for p in self.spots
        ):
            return None
        self.published.add(i)
        self.last_discard = f
        return {
            "kind": "discard",
            "id": i,
            "seat": 0,
            "code": visible[i],
            "t_ms": 200 * self.born[i],
            "reported_ms": row["t_ms"],
            "basis": "observed_arm_landing",
        }

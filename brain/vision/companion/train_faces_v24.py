"""Wave C3 face training and shared host-side data/export utilities.

Run from the project root, directly or with -m. Imports of the training
framework are lazy so extraction workers and split checks stay CPU-only.
All inputs are BGR, normalized by vision_v24.normalize_bgr, never RGB.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from brain.vision.companion import vision_v24 as vision
from brain.vision.tiles.features import CODES

ROOT = Path(__file__).resolve().parents[3]
V07 = ROOT / "build/v07/main"
SPLIT = ROOT / "build/v22/07-perception/trained_walls.json"
SELECTION = ROOT / "brain/evidence/vision-v23/holdout/selection.json"
ACTIONS = {"DRAW", "CHI", "PENG", "GANG", "PLAY", "BU", "UPGRADE"}
BUCKETS = ("clean", "occluded", "small", "hard_reject")
ZONES = ("hand", "river", "meld", "other")
LABEL = {code: i for i, code in enumerate(CODES)}
PATCH = np.dtype([("image", "u1", (48, 48, 3)), ("label", "u1"),
                  ("bucket", "u1"), ("zone", "u1")])


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def locked_metadata():
    """Pinned public *selection* metadata only. Never open the locked tree."""
    if SELECTION.is_symlink() or digest(SELECTION) != (
            "2008ed036358d77008152655de0c8f978d23ab9f59b7b257dbf994fd7a2f90af"):
        raise ValueError("archived selection drift")
    return [{k: r[k] for k in ("clip", "wall", "group", "slot")}
            for r in json.loads(SELECTION.read_bytes())]


def load_splits():
    """C1 unlocked projection, like eval_runner.games, including Sichuan.

    manifest.load_manifest() itself opens locked videos/settings. Use the
    same C1 source map, V22 partition and archived exclusion IDs instead.
    """
    from brain.vision.companion import manifest

    split = json.loads(SPLIT.read_bytes())
    v07 = json.loads((V07 / "manifest.json").read_bytes())
    walls = dict(train_walls=split["train_walls"], calibration_walls=split["calibration"],
                 v07_train=[r["wall"] for r in v07["walls"] if r["split"] == "train"])
    baseline = manifest.event_audit.read(manifest.BASELINE)["by_wall"]
    train_cal = set(walls["train_walls"] + walls["calibration_walls"])
    a, b, c = ({w for w, row in baseline.items() if row["cohort"] == k} for k in "ABC")
    held = set(split["validation"])
    dev = {w for w in a | b | held if baseline[w]["rule"] == "cs-v1"}
    blind = locked_metadata()
    if (len(baseline) != 170 or (len(a), len(b), len(c), len(held)) != (20, 20, 130, 24)
            or a != set(split["group_a_walls"]) or c != train_cal | held
            or train_cal != set(split["training_and_calibration"]) or len(dev) != 36
            or len({r["wall"] for r in blind if r["slot"] % 2 == 0}) != 10):
        raise ValueError("C1/V22 partition drift")
    vision.validate_partitions(walls, a | b | held | {r["wall"] for r in blind})
    sources = manifest.v23_trials.d.sources([baseline[w] for w in sorted(train_cal)])
    jobs = {}
    for w in sorted(train_cal):
        row = baseline[w]
        clip = split["clips"][w]
        video = sources[clip][0]
        folder = video.parent
        if (clip != row["clip"] or folder.name != clip or video.resolve() != video
                or not video.is_relative_to(ROOT / "build") or video.is_relative_to(manifest.BLIND)):
            raise ValueError("redirected video source")
        labels = folder / "frames.jsonl"
        if not labels.is_file():
            labels = folder / "frames.jsonl.gz"
        for p in (video, labels, folder / "events.json", folder / "record.json"):
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"missing or redirected training input: {p}")
        record = json.loads((folder / "record.json").read_bytes())
        if hashlib.sha256(bytes(record["wall"])).hexdigest() != w:
            raise ValueError("record wall mismatch")
        jobs[w] = dict(wall=w, video=video, labels=labels, viewer=row["viewer"],
                       sha256=row["observations"]["input_sha256"],
                       calibration=w in walls["calibration_walls"])
    return walls, jobs


def stills(walls):
    from brain.vision.tiles import dataset

    seen = Counter()
    for row in dataset.rows(V07, "train"):
        if row["wall"] not in walls["v07_train"]:
            raise ValueError("unapproved v07 still")
        seen[row["wall"]] += 1
        yield dataset.pixels(V07, row), row
    if seen != Counter({w: 18 for w in walls["v07_train"]}):
        raise ValueError("incomplete v07 train bank")


def events(job):
    data = json.loads(job["video"].with_name("events.json").read_bytes())
    if (data["game_id"] != job["wall"][:16] or data["config"]["seat"] != job["viewer"]
            or data["video"]["format"] != [1024, 576, 5] or data["source_start"] != 0):
        raise ValueError("event/video metadata drift")
    return data["video"]["frames"], [e for e in data["events"] if e["action"] in ACTIONS]


def video_samples(job, count, selected):
    """One sequential pass. Skip expensive color conversion and JSON on unused frames."""
    path = job["video"]
    cap = cv2.VideoCapture(str(path))
    try:
        if (not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count
                or abs(cap.get(cv2.CAP_PROP_FPS) - 5) > .05 or not selected):
            raise ValueError(f"invalid video: {path}")
        opener = gzip.open if job["labels"].suffix == ".gz" else open
        with opener(job["labels"], "rb") as rows:
            for f in range(max(selected) + 1):
                line = rows.readline()
                if not line or not cap.grab():
                    raise ValueError(f"short video/labels: {path} at {f}")
                if f not in selected:
                    continue
                ok, im = cap.retrieve()
                row = json.loads(line)
                if (not ok or im.shape != (576, 1024, 3) or row["frame"] != f
                        or abs(row["t_ms"] - f * 200) > 1 or len(row["tiles"]) != 108):
                    raise ValueError(f"misaligned training frame: {path} at {f}")
                yield f, im, row["tiles"]
    finally:
        cap.release()


def options(name, steps, batch):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(f"build/companion/weights/{name}.onnx"))
    parser.add_argument("--cache", type=Path, default=Path(f"build/companion/data/{name}"))
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument("--batch", type=int, default=batch)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.steps = 50
        args.batch = min(args.batch, batch // 3)
        if args.out.name == name + ".onnx":
            args.out = args.out.with_name(name + ".smoke.onnx")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if min(args.batch, args.steps, args.workers) < 1 or args.out.suffix != ".onnx":
        parser.error("expected positive steps, batch and workers, and .onnx output")
    args.cache /= f"{name}-r1-{args.seed}-{'smoke' if args.smoke else 'full'}"
    return args


def cache_task(task):
    worker, job, folder, seed, smoke = task
    cv2.setNumThreads(1)
    wall = job["wall"]
    dest = folder / wall
    stamp = dest / "receipt.json"
    key = dict(wall=wall, calibration=job["calibration"], video=job["sha256"],
               labels=digest(job["labels"]), events=digest(job["video"].with_name("events.json")),
               worker=worker.__name__, seed=seed, smoke=smoke)
    if stamp.is_file():
        receipt = json.loads(stamp.read_bytes())
        if (receipt["key"] != key or any(Path(name).name != name or digest(dest / name) != sha
                                        for name, sha in receipt["files"].items())):
            raise ValueError(f"stale or damaged cache: {dest}")
        return dest
    if digest(job["video"]) != job["sha256"]:
        raise ValueError(f"video hash drift: {wall}")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp) / wall
        staging.mkdir()
        worker(job, staging, random.Random(seed ^ int(wall[:16], 16)), smoke)
        files = {p.name: digest(p) for p in staging.iterdir()}
        (staging / stamp.name).write_text(json.dumps(dict(key=key, files=files)))
        staging.rename(dest)
    return dest


def prepare_cache(args, jobs, worker):
    args.cache.mkdir(parents=True, exist_ok=True)
    keys = sorted(jobs)
    if args.smoke:
        keys = [k for k in keys if not jobs[k]["calibration"]][:5] + [
            k for k in keys if jobs[k]["calibration"]]
    tasks = [(worker, jobs[k], args.cache, args.seed, args.smoke) for k in keys]
    banks = {False: [], True: []}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, path in enumerate(pool.map(cache_task, tasks), 1):
            banks[jobs[path.name]["calibration"]].append(path)
            if i % 10 == 0 or i == len(tasks):
                print(f"{worker.__name__}: {i}/{len(tasks)} walls", flush=True)
    return banks[False], banks[True]


def prefetch(make_batch, steps, workers):
    """Bounded deterministic CPU pipeline. No accelerator state in workers."""
    from collections import deque

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for i in range(steps):
            pending.append(pool.submit(make_batch, i))
            if len(pending) >= workers + 1:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def setup(args):
    import torch

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Run on the host with build/v123/env.sh sourced.")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    print(args.device, args.steps, args.batch, args.out, flush=True)
    return torch.device(args.device)


def train_steps(net, args, device, make_batch, objective, evaluate=None):
    import torch

    net.to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.003, total_steps=args.steps,
                                                pct_start=.1 if args.steps > 10 else .3)
    start = time.monotonic()
    best, state, best_step = -math.inf, None, args.steps
    net.train()
    batches = prefetch(make_batch, args.steps, args.workers)
    for step, (images, labels) in enumerate(batches, 1):
        x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float()
        x = (x - 127.5) / 127.5
        y = torch.from_numpy(labels).to(device)
        opt.zero_grad(set_to_none=True)
        loss = objective(net(x), y)
        loss.backward()
        opt.step()
        sched.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError("nonfinite loss")
            print(f"{step}/{args.steps} loss={value:.5f} elapsed={time.monotonic()-start:.1f}s",
                  flush=True)
        if evaluate and (step % max(1, args.steps // 4) == 0 or step == args.steps):
            net.eval()
            with torch.no_grad():
                score = evaluate(net)
            if score > best:
                state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best, best_step = score, step
            net.train()
    if state is not None:
        net.load_state_dict(state)
    net.eval()
    return best_step


def export_checked(net, args, name, walls, metrics, **fields):
    """Do not publish either file until both actual OpenCV forward passes pass."""
    import onnx
    import torch

    face = name == "faces_v24"
    shapes = ([(1, 3, 48, 48), (16, 3, 48, 48)] if face else
              [(1, 3, 576, 1024), (2, 3, 320, 320)])
    axes = {"pixels": {0: "batch"}, "scores": {0: "batch"}}
    if not face:
        axes["pixels"].update({2: "height", 3: "width"})
        axes["scores"].update({2: "grid_height", 3: "grid_width"})
    net.eval().to(device="cpu", memory_format=torch.contiguous_format)
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp, torch.no_grad():
        model = Path(tmp) / path.name
        sample = torch.rand(shapes[1]) * 2 - 1
        torch.onnx.export(net, sample, str(model), input_names=["pixels"], output_names=["scores"],
                          opset_version=17, dynamo=False, dynamic_axes=axes)
        graph = onnx.load(model)
        # Some legacy exporters alias identical BN constants via Identity.
        constants = {v.name: v for v in graph.graph.initializer}
        for node in list(graph.graph.node):
            if node.op_type == "Identity" and node.input[0] in constants:
                alias = graph.graph.initializer.add()
                alias.CopyFrom(constants[node.input[0]])
                alias.name = node.output[0]
                constants[alias.name] = alias
                graph.graph.node.remove(node)
        ops = {node.op_type for node in graph.graph.node}
        allowed = {"Conv", "BatchNormalization", "Relu", "Add", "Constant"}
        allowed.update({"AveragePool", "Sigmoid", "Mul", "Flatten", "Gemm"} if face
                       else {"Resize"})
        if ops - allowed:
            raise ValueError(f"unexpected operators: {ops - allowed}")
        onnx.checker.check_model(graph)
        onnx.save(graph, model)
        runtime = cv2.dnn.readNetFromONNX(str(model))
        errors = {}
        for shape in shapes:
            x = torch.rand(shape) * 2 - 1
            expected = net(x).numpy()
            runtime.setInput(x.numpy())
            actual = runtime.forward()
            target = (shape[0], 28) if face else (shape[0], 11, shape[2]//4, shape[3]//4)
            if actual.shape != target or expected.shape != target:
                raise ValueError(f"invalid output {actual.shape}, {expected.shape} vs {target}")
            error = float(np.abs(actual - expected).max())
            if not error < 5e-4:
                raise ValueError(f"OpenCV error {error} for {shape}")
            errors[str(shape)] = error
        meta = dict(model=name, sha256=digest(model), smoke=args.smoke,
                    bytes=model.stat().st_size, parameters=sum(p.numel() for p in net.parameters()),
                    opset=17, operators=sorted(ops), opencv=cv2.__version__, max_err=max(errors.values()),
                    errors=errors, steps=args.steps, batch=args.batch, seed=args.seed,
                    calibration=metrics, **walls, **fields)
        receipt = model.with_suffix(".meta.json")
        receipt.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        os.replace(model, path)
        os.replace(receipt, path.with_suffix(".meta.json"))
    print(path, errors, metrics, flush=True)


def FacesV24():
    """Construct the 3.20M-parameter fixed-spatial SE classifier."""
    from torch import nn

    class ResSE(nn.Module):
        def __init__(self, a, b, stride, hw):
            super().__init__()
            # Dense first convolution mixes both groups. Grouping just conv2
            # keeps all requested stage widths within the ~13 MB budget.
            self.conv = nn.Sequential(
                nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                nn.Conv2d(b, b, 3, padding=1, groups=2, bias=False), nn.BatchNorm2d(b))
            self.se = nn.Sequential(
                nn.AvgPool2d(hw), nn.Conv2d(b, b//4, 1), nn.ReLU(),
                nn.Conv2d(b//4, b, 1), nn.Sigmoid())
            self.skip = (nn.Identity() if a == b and stride == 1 else nn.Sequential(
                nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b)))
            self.relu = nn.ReLU()

        def forward(self, x):
            y = self.conv(x)
            return self.relu(self.skip(x) + y * self.se(y))

    return nn.Sequential(
        nn.Conv2d(3, 48, 3, padding=1, bias=False), nn.BatchNorm2d(48), nn.ReLU(),
        ResSE(48, 64, 2, 24), ResSE(64, 64, 1, 24),
        ResSE(64, 128, 2, 12), ResSE(128, 128, 1, 12),
        ResSE(128, 192, 2, 6), ResSE(192, 192, 1, 6),
        ResSE(192, 256, 2, 3), ResSE(256, 256, 1, 3),
        nn.AvgPool2d(3), nn.Flatten(1), nn.Dropout(.15), nn.Linear(256, 28))


def bucket(tile, area):
    # Face thresholds are counts of visible studio samples out of 80.
    v = tile["visible"]
    if tile["surface"] == "back" or (tile["surface"] == "face" and v < 22):
        return "hard_reject"
    if tile["surface"] != "face" or tile.get("code") not in LABEL:
        return None
    if v >= 76 and area >= 160:
        return "clean"
    if 35 <= v < 76 and area >= 140:
        return "occluded"
    if v >= 55 and 80 <= area < 160:
        return "small"
    return None


def face_frames(n, actions):
    frames = set(range(0, n, 2))
    for e in actions:
        frames.update(range(max(0, round(5 * e["time"]) - 4),
                            min(n, round(5 * e["end"]) + 5)))
    return frames


def extract_patches(job, folder, rng, smoke):
    """Stratified per-wall reservoirs. Warp only samples admitted to the bank."""
    n, actions = events(job)
    selected = face_frames(n, actions)
    if smoke:
        selected = set(rng.sample(sorted(selected), min(24, len(selected))))
    limits = (600, 240, 160, 180) if job["calibration"] else (2100, 780, 420, 720)
    if smoke:
        limits = (100, 60, 40, 60)
    counts, bank = Counter(), defaultdict(list)

    def offer(kind, zone, label, q, source="actual"):
        z = ZONES.index(zone) if zone in ZONES else 3
        k = BUCKETS.index(kind)
        key = (k, z if k != 3 else source)
        cap = max(1, limits[k] // 4)
        counts[key] += 1
        samples = bank[key]
        idx = len(samples) if len(samples) < cap else rng.randrange(counts[key])
        if idx >= cap:
            return
        record = (vision.rectify_48(im, q), label, k, z)
        if idx == len(samples):
            samples.append(record)
        else:
            samples[idx] = record

    for _, im, tiles in video_samples(job, n, selected):
        # Subsample the many redundant backs before doing any polygon work.
        backs, foreground, clean = [], [], []
        for t in tiles:
            if t["surface"] == "back":
                if t["visible"] >= 22:
                    backs.append(t)
                continue
            if t["surface"] != "face" or not t["in_frame"]:
                continue
            q = np.float32(t["quad_px"])
            area = cv2.contourArea(q)
            if area < 60 or not cv2.isContourConvex(q):
                continue
            kind = bucket(t, area)
            if kind is None:
                continue
            if kind == "hard_reject":
                # A completely hidden plane can project onto a different
                # legible face. Do not label that face as a negative.
                if t["visible"] and t["in_frame"] >= 22:
                    offer(kind, t["zone"], 27, q, "hidden")
            else:
                offer(kind, t["zone"], LABEL[t["code"]], q)
                foreground.append(q)
                if kind == "clean":
                    clean.append(q)
        if backs:
            t = rng.choice(backs)
            q = np.float32(t["quad_px"])
            if cv2.contourArea(q) >= 60 and cv2.isContourConvex(q):
                offer("hard_reject", t["zone"], 27, q, "back")
        if clean:
            q = rng.choice(clean)
            edge = q[rng.choice((1, 3))] - q[0]
            offset = edge * rng.choice((-1, 1)) * rng.uniform(.45, .65)
            offer("hard_reject", "other", 27, q + offset, "shift")
        if rng.random() < .4:
            x, y = rng.randrange(28, 996), rng.randrange(28, 548)
            box = (vision.CORNERS - 23.5) * rng.uniform(.4, 1.05) + np.float32([x, y])
            if all(cv2.intersectConvexConvex(box, q)[0] <= 0 for q in foreground):
                offer("hard_reject", "other", 27, box, "background")
    records = [r for samples in bank.values() for r in samples]
    if not records:
        raise ValueError("empty face cache")
    np.save(folder / "patches.npy", np.array(records, dtype=PATCH), allow_pickle=False)


def auxiliary(walls):
    patches, glyphs = [], []
    for im, row in stills(walls):
        for t in row["objects"]:
            # v07 masks the codes of less visible faces. Never guess them.
            if t["surface"] == "face" and t["visible"] >= 40 and t["code"] in LABEL:
                patches.append((vision.rectify_48(im, t["quad"]), LABEL[t["code"]]))
    for style in ("faces", "ocean"):
        for i, code in enumerate(CODES):
            path = ROOT / "build/virtual" / style / (code + ".png")
            im = cv2.imread(str(path))
            if im is None:
                raise FileNotFoundError(path)
            glyphs.append((cv2.resize(im, (48, 48), interpolation=cv2.INTER_AREA), i))
    return patches, glyphs


def lighting(im, rng):
    size = im.shape[0]
    if rng.random() < .28:
        im = cv2.GaussianBlur(im, (5, 5), rng.uniform(.35, 1.3))
    if rng.random() < .2:
        n = rng.choice((3, 5, 7, 9))
        kernel = np.zeros((n, n), np.float32)
        a = rng.uniform(0, math.pi)
        dx, dy = round(math.cos(a)*n/2), round(math.sin(a)*n/2)
        mid = n//2
        cv2.line(kernel, (mid-dx, mid-dy), (mid+dx, mid+dy), 1)
        im = cv2.filter2D(im, -1, kernel / kernel.sum())
    im = cv2.convertScaleAbs(im, alpha=rng.uniform(.72, 1.23), beta=rng.uniform(-18, 24))
    if rng.random() < .16:
        strip = np.zeros_like(im)
        k = int(size * rng.uniform(.03, .16))
        v = rng.randint(40, 130)
        cv2.line(strip, (rng.randrange(size), 0), (rng.randrange(size), size), (v, v, v), k)
        im = cv2.add(im, cv2.GaussianBlur(strip, (0, 0), max(1., k * .3)))
    return im


def augment(im, rng, jitter, clean):
    quad = ((vision.CORNERS - 23.5) * rng.uniform(.91, 1.08) + 23.5 + jitter)
    quad = np.roll(quad, rng.randrange(4), axis=0)
    im = vision.rectify_48(im, quad)
    if clean and rng.random() < .30:
        depth = round(48 * rng.uniform(.15, .40))
        point = (rng.randrange(48), 0)
        if rng.random() < .5:
            point = point[::-1]
        # The patch rotates independently. Vary which image border is covered.
        if rng.random() < .5:
            point = (47-point[0], 47-point[1])
        color = rng.choice(((99, 127, 178), (130, 166, 209), (80, 110, 150)))
        cv2.ellipse(im, point, (depth, depth), 0, 0, 360, color, -1, cv2.LINE_AA)
    return lighting(im, rng)


def face_batches(args, training, extra):
    still, glyph = extra
    # Keep a compact index, not a second copy of the image bank.
    groups = defaultdict(list)
    for bank in training:
        for k in range(4):
            for zone in range(4):
                idx = np.flatnonzero((bank["bucket"] == k) & (bank["zone"] == zone))
                if len(idx):
                    groups[k].append((bank, idx))
    # Tiny smoke subsamples can miss the rare small bucket. Only smoke
    # may use a clean video crop for that part of the sampler.
    if args.smoke and not groups[2]:
        groups[2] = groups[0]
    if not all(groups[k] for k in range(4)):
        raise ValueError("incomplete training buckets")

    def batch(step):
        rng = random.Random(args.seed + step)
        noise = np.random.default_rng(args.seed + step).normal(
            0, 1.35, (args.batch, 4, 2)).astype(np.float32)
        x, y = np.empty((args.batch, 48, 48, 3), np.uint8), np.empty(args.batch, np.int64)
        for j in range(args.batch):
            u = (j + rng.random()) / args.batch
            if .75 <= u < .85:
                im, label = rng.choice(still if rng.random() < .75 else glyph)
                clean = True
            else:
                k = 0 if u < .4 else 1 if u < .65 else 2 if u < .75 else 3
                bank, idx = rng.choice(groups[k])
                r = bank[rng.choice(idx)]
                im, label, clean = r["image"], r["label"], k == 0
            x[j], y[j] = augment(im, rng, noise[j], clean), label
        return x, y
    return batch


def fit_temperature(logits, y):
    """Convex NLL in inverse temperature. Bisection on its monotone derivative."""
    z = np.asarray(logits, np.float64)
    actual = z[np.arange(len(z)), y]
    lo, hi = .01, 100.
    for _ in range(36):
        beta = (lo + hi) / 2
        p = vision.probabilities(z, 1 / beta)
        if ((p * z).sum(1) - actual).mean() < 0:
            lo = beta
        else:
            hi = beta
    return 2 / (lo + hi)


def face_metrics(logits, data, temperature):
    p = vision.probabilities(logits, temperature)
    pred, confidence = p.argmax(1), p.max(1)
    ok = pred == data["label"]
    wrong = (~ok) & (pred != vision.REJECT)
    metrics = {}
    for i, name in enumerate(("clean", "occluded", "small", "reject")):
        group = data["bucket"] == i
        metrics[name + "_n"] = int(group.sum())
        metrics[name + "_acc"] = float(ok[group].mean()) if group.any() else None
    # Conditional error among accepted face predictions, including false
    # accepts of negatives. Explicit denominators avoid hiding low coverage.
    for cut in (90, 95):
        mask = (confidence >= cut / 100) & (pred != vision.REJECT)
        metrics[f"accepted_at_{cut}"] = int(mask.sum())
        metrics[f"wrong_face_at_{cut}"] = float(wrong[mask].mean()) if mask.any() else None
    bins = np.minimum(14, (confidence*15).astype(int))
    metrics["ece"] = float(np.abs(np.bincount(bins, weights=confidence-ok)).sum()/len(ok))
    metrics["nll"] = float(-np.log(p[np.arange(len(ok)), data["label"]].clip(1e-30)).mean())
    return metrics


def train(args):
    import torch
    from torch.nn import functional as F

    device = setup(args)
    walls, jobs = load_splits()
    paths, cal_paths = prepare_cache(args, jobs, extract_patches)
    training = [np.load(p / "patches.npy", mmap_mode="r") for p in paths]
    cal = np.concatenate([np.load(p / "patches.npy") for p in cal_paths])
    make_batch = face_batches(args, training, auxiliary(walls))
    net = FacesV24()
    # A fixed per-wall subsample for checkpoint selection, all cached
    # calibration patches for the final NLL fit and reliability statistics.
    subset = cal[::4] if not args.smoke else cal

    @torch.no_grad()
    def logits(model, data):
        parts = []
        for start in range(0, len(data), 48):
            crops = data["image"][start:start+48]
            x = torch.from_numpy(vision.rotation_batch(crops)).to(device)
            parts.append(vision.average_logits(model(x).cpu().numpy(), len(crops)))
        return np.concatenate(parts)

    def evaluate(model):
        z = logits(model, subset)
        m = face_metrics(z, subset, fit_temperature(z, subset["label"]))
        print("calibration subset", m, flush=True)
        return sum(weight * (m[k] or 0) for k, weight in (
            ("clean_acc", .25), ("occluded_acc", .4), ("small_acc", .2), ("reject_acc", .15),
            ("wrong_face_at_90", -.5), ("wrong_face_at_95", -1.)))

    best = train_steps(net, args, device, make_batch,
                       lambda z, y: F.cross_entropy(z, y, label_smoothing=.02), evaluate)
    z = logits(net, cal)
    temp = fit_temperature(z, cal["label"])
    metrics = face_metrics(z, cal, temp)
    export_checked(net, args, "faces_v24", walls, metrics, temperature=temp, input_size=48,
                   best_step=best, sampled_train_walls=[p.name for p in paths],
                   train_patches=sum(map(len, training)))


if __name__ == "__main__":
    train(options("faces_v24", 4000, 192))

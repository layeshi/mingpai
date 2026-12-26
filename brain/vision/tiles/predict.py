"""V02/V03. Offline image and video inference. Only the pixels enter the models."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from features import CODES, normalize, rectify

WEIGHTS = Path(__file__).resolve().parent / "weights"
THRESHOLD = 0.50
ACCEPT = 0.88


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def intersection(a, b):
    return max(0.0, cv2.intersectConvexConvex(a, b)[0])


def proposals(output, threshold):
    p = sigmoid(output[0])
    peak = (p == cv2.dilate(p, np.ones((3, 3), np.uint8))) & (p >= threshold)
    y, x = np.where(peak)
    ids = np.argsort(-p[y, x])[:240]
    keep = []
    for i in ids:
        r = output[:, y[i], x[i]]
        q = r[1:9].reshape(4, 2) * 24 + np.float32([(x[i] + 0.5) * 4, (y[i] + 0.5) * 4])
        area = cv2.contourArea(q)
        if not cv2.isContourConvex(q) or area < 90:
            continue
        if any(
            abs(x[i] - j) < 10
            and abs(y[i] - k) < 10
            and intersection(q, quad) > 0.56 * min(area, size)
            for j, k, quad, size, *_ in keep
        ):
            continue
        keep.append((x[i], y[i], q, area, p[y[i], x[i]], *sigmoid(r[9:11])))
    return keep


class Reader:
    def __init__(
        self,
        finder=WEIGHTS / "finder.onnx",
        faces=WEIGHTS / "faces.onnx",
        threshold=THRESHOLD,
        accept=ACCEPT,
    ):
        self.finder = cv2.dnn.readNetFromONNX(str(finder))
        self.faces = cv2.dnn.readNetFromONNX(str(faces))
        self.threshold = threshold
        self.accept = accept

    def classify(self, crops):
        x = normalize(crops)
        # The detector supplies cyclic corners. Average logits across all possible origins.
        self.faces.setInput(
            np.concatenate([np.rot90(x, i, axes=(2, 3)) for i in range(4)])
        )
        z = self.faces.forward().reshape(4, len(x), -1).mean(0)
        scores = np.exp(z - z.max(1, keepdims=True))
        return scores / scores.sum(1, keepdims=True)

    def _detect(self, im, width):
        scale = width / max(im.shape[:2])
        small = cv2.resize(
            im,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        sh, sw = small.shape[:2]
        small = cv2.copyMakeBorder(small, 0, -sh % 8, 0, -sw % 8, cv2.BORDER_REPLICATE)
        self.finder.setInput(
            cv2.dnn.blobFromImage(small, 1 / 127.5, mean=(127.5, 127.5, 127.5))
        )
        pred = self.finder.forward()[0]
        candidates = []
        for _, _, q, area, score, back, clear in proposals(pred, 0.32):
            candidates.append((q / scale, score, back, clear))
        return candidates

    def _fused(self, im):
        # Independent scales reduce endpoint jitter on strongly foreshortened tiles.
        raw = self._detect(im, 1152)
        rotate = self._detect(cv2.rotate(im, cv2.ROTATE_180), 1056)
        edge = np.float32(im.shape[:2][::-1]) - 1
        raw.extend((edge - q, s, b, c) for q, s, b, c in rotate)
        raw.sort(key=lambda r: -r[1])
        used = set()
        centers = np.float32([r[0].mean(0) for r in raw])
        for i, (q, s, b, c) in enumerate(raw):
            if i in used or s < self.threshold:
                continue
            size = cv2.contourArea(q)
            idx = np.where(((centers - centers[i]) ** 2).sum(1) < size * 0.3)[0]
            for j in idx:
                if j <= i or j in used:
                    continue
                r, s2, b2, c2 = raw[j]
                if intersection(q, r) < 0.5 * min(size, cv2.contourArea(r)):
                    continue
                used.add(j)
                r = min(
                    (np.roll(r, n, axis=0) for n in range(4)),
                    key=lambda x: np.sum((x - q) ** 2),
                )
                weight = s2**2 / (s**2 + s2**2)
                q = q + (r - q) * weight
                b = b + (b2 - b) * weight
                c = c + (c2 - c) * weight
            yield q, cv2.contourArea(q), s, b, c

    def read(self, im):
        h, w = im.shape[:2]
        items = []
        patches = []
        indices = []
        for q, area, score, back, clear in self._fused(im):
            if np.any(q.mean(0) < 0) or np.any(q.mean(0) > [w, h]):
                continue
            # The glyph is inset from the plastic edge. A cut through that inset
            # still requires abstention; a minor border clip needs stronger evidence.
            clipped = bool((q < 0).any() or (q >= [w, h]).any())
            core = q.mean(0) + 0.90 * (q - q.mean(0))
            edge = bool((core < 0).any() or (core >= [w, h]).any())
            state = "truncated" if edge else ("occluded" if clear < 0.55 else "clear")
            surface = "back" if back >= 0.5 else "face"
            if surface == "face" and state == "clear":
                if area < 200:
                    state = "small"
                else:
                    indices.append(len(items))
                    patches.append(rectify(im, q))
            items.append(
                {
                    "quad": q.astype(float).round(2).tolist(),
                    "score": round(float(score), 4),
                    "surface": surface,
                    "border": clipped,
                    "state": state,
                    "code": None,
                    "confidence": None,
                }
            )
        if patches:
            for idx, p in zip(indices, self.classify(patches)):
                k = int(np.argmax(p))
                item = items[idx]
                item["confidence"] = round(float(p[k]), 4)
                minimum = max(0.96, self.accept) if item["border"] else self.accept
                if k == 27 or p[k] < minimum:
                    item["state"] = "uncertain"
                else:
                    item["code"] = CODES[k]
        return items


def frames(path, interval, limit):
    if interval < 1 or limit < 0:
        raise ValueError("采样间隔或上限无效")
    if not path.is_file():
        raise ValueError("请提供本地图片或录像")
    if cv2.haveImageReader(str(path)):
        im = cv2.imread(str(path))
        if im is None:
            raise ValueError("图片无法解码")
        yield 0, 0.0, im
        return
    stream = cv2.VideoCapture(str(path))
    try:
        if not stream.isOpened():
            raise ValueError("录像无法解码")
        total = round(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        i = 0
        while not limit or i < limit * interval:
            if not stream.grab():
                if not i or total > i:
                    raise ValueError(f"录像在第 {i} 帧中断")
                break
            if i % interval == 0:
                ok, im = stream.retrieve()
                if not ok:
                    raise ValueError("帧解码失败")
                yield i, round(stream.get(cv2.CAP_PROP_POS_MSEC), 3), im
            i += 1
    finally:
        stream.release()


def run(reader, path, out, interval=1, limit=0):
    for i, t, im in frames(path, interval, limit):
        row = {
            "frame": i,
            "t_ms": t,
            "size": list(im.shape[:2][::-1]),
            "tiles": reader.read(im),
        }
        print(
            json.dumps(row, separators=(",", ":"), allow_nan=False),
            file=out,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("-o", "--output", type=Path)
    p.add_argument("--interval", type=int, default=1)
    p.add_argument(
        "--limit", type=int, default=0, help="maximum sampled frames (0 = all)"
    )
    a = p.parse_args()
    cv2.setNumThreads(4)
    reader = Reader()
    if a.output:
        with a.output.open("x") as out:
            run(reader, a.input, out, a.interval, a.limit)
    else:
        run(reader, a.input, sys.stdout, a.interval, a.limit)

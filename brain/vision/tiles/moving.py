"""Supplementary in-hand proposals. They never provide a tile name or a discard."""

from pathlib import Path

import cv2
import numpy as np
from predict import intersection, proposals

MOTION_WEIGHTS = Path(__file__).resolve().parent / "weights/motion.onnx"


class Moving:
    def __init__(self, path=MOTION_WEIGHTS):
        self.model = cv2.dnn.readNetFromONNX(str(path))

    def candidates(self, im):
        scale = 1152 / max(im.shape[:2])
        small = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        h, w = small.shape[:2]
        small = cv2.copyMakeBorder(small, 0, -h % 8, 0, -w % 8, cv2.BORDER_REPLICATE)
        self.model.setInput(
            cv2.dnn.blobFromImage(small, 1 / 127.5, mean=(127.5, 127.5, 127.5))
        )
        return [
            {
                "quad": (q / scale).astype(float).round(2).tolist(),
                "score": round(float(score), 4),
                "surface": "back" if b >= 0.5 else "face",
                "code": None,
                "confidence": None,
                "state": "carried",
                "border": bool((q < 0).any() or (q >= [w, h]).any()),
                "prob": [0.0] * 13 + [1.0],
                "xy": [0.0, 0.0],
            }
            for _, _, q, _, score, b, _ in proposals(self.model.forward()[0], 0.20)[:4]
        ]

    @staticmethod
    def combine(det, candidates, minimum=0.45):
        output = det.copy()
        for t in candidates:
            if t["score"] < minimum:
                continue
            q = np.float32(t["quad"])
            if any(
                intersection(q, np.float32(o["quad"]))
                > 0.22 * min(cv2.contourArea(q), cv2.contourArea(np.float32(o["quad"])))
                for o in output
            ):
                continue
            output.append(t)
            break
        return output

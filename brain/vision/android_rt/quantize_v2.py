"""Improved leak-free INT8 QOperator PTQ (still strictly on 14 frozen calibration_walls).

Improvements over v1 MinMax PTQ:
1. Calibrate finder_v24 at real deployment resolutions (1024x576 & 896x512, not raw 1280x720).
2. Exclude input stem (/stem/stem.0/stem.0.0/Conv) and final 2 head convs
   (/head/head.1/head.1.0/Conv, /head/head.2/Conv) in finder_v24 (~3% FLOPs, protects heatmap/corner precision).
3. Compare Percentile (99.99%) vs Entropy calibration on 40-frame parity before testing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/Users/mac/images/projects/AI-glass")
for extra in (
    ROOT,
    ROOT / "build/antigravity-vision/repo",
    ROOT / "build/companion/v13/bench-env",
    ROOT / "build/lab/lib/python3.12/site-packages",
    ROOT / "build/v123/onnx",
    ROOT / "build/external-env/lib/python3.12/site-packages",
):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from brain.vision.companion import manifest, vision_v24 as v


class ListReader(CalibrationDataReader):
    def __init__(self, input_name: str, arrays: list[np.ndarray]):
        self.input_name = input_name
        self._iter = iter([{input_name: a} for a in arrays])

    def get_next(self):
        return next(self._iter, None)


def sample_cal_finder(n_frames: int = 56):
    meta_finder = json.loads((ROOT / "build/companion/weights/finder_v24.meta.json").read_bytes())
    cal_walls = set(meta_finder["calibration_walls"])
    m = manifest.load_manifest(include_blind_paths=False)
    cal_games = [g for g in m["TRAIN_CAL_VISION"] if g["wall"] in cal_walls]
    assert len(cal_games) == 14

    finder_inputs = []
    per_game = max(1, (n_frames + len(cal_games) - 1) // len(cal_games))
    for gi, g in enumerate(cal_games):
        cap = cv2.VideoCapture(str(g["video_path"]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        picks = np.linspace(max(10, int(n * 0.15)), max(11, int(n * 0.92)), per_game, dtype=int)
        for pi, f_idx in enumerate(sorted(set(int(x) for x in picks))):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, im = cap.read()
            if not ok:
                continue
            # Alternate real 1024x576 and 896x512 inputs (exact aspect + pad_to_16)
            w_t = 1024 if (gi + pi) % 2 == 0 else 896
            h_t = round(im.shape[0] * w_t / im.shape[1])
            rz = cv2.resize(im, (w_t, h_t), interpolation=cv2.INTER_AREA)
            ph = (-h_t) % 16
            if ph:
                rz = cv2.copyMakeBorder(rz, 0, ph, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            finder_inputs.append(v.normalize_bgr(rz[None]))
        cap.release()
    print(f"Collected {len(finder_inputs)} resized finder cal frames from 14 calibration_walls", flush=True)
    return finder_inputs


def check_finder_40(qpath: Path):
    base = ROOT / "build/phone-cs2.a4lIzz/vision"
    m = json.loads((base / "manifest.json").read_bytes())
    th = json.loads((ROOT / "build/companion/weights/finder_v24.meta.json").read_bytes())["threshold"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(qpath), opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    max_abs = 0.0
    iou_m, tot_a, tot_b, max_c = 0, 0, 0, 0.0
    for tag, z in m["samples"].items():
        if z["net"] != "finder_v24":
            continue
        x = np.fromfile(base / "inputs" / f"{tag}.bin", np.float32).reshape(z["shape"])
        got = sess.run(z["names"], {in_name: x})
        ex = [np.load(base / f"{tag}.npz")[k] for k in z["names"]]
        max_abs = max(max_abs, float(np.max(np.abs(got[0] - ex[0]))))
        a = v.decode_proposals(ex[0][0], th, z["shape"][-1:-3:-1])
        b = v.decode_proposals(got[0][0], th, z["shape"][-1:-3:-1])
        tot_a += len(a)
        tot_b += len(b)
        used = set()
        for qa, _, ba, _ in a:
            aa = cv2.contourArea(qa)
            bj, bi = None, 0.0
            for j, (qb, _, bb, _) in enumerate(b):
                if j in used or (ba < 0.5) != (bb < 0.5):
                    continue
                inter = cv2.intersectConvexConvex(qa, qb)[0]
                iou = inter / max(1e-6, aa + cv2.contourArea(qb) - inter)
                if iou > bi:
                    bi, bj = iou, j
            if bj is not None and bi >= 0.5:
                used.add(bj)
                iou_m += 1
                qb = b[bj][0]
                dists = np.linalg.norm(qa[:, None] - qb, axis=-1)
                err = min(dists[np.arange(4), (np.arange(4) + k) % 4].mean() for k in range(4))
                max_c = max(max_c, err)
    print(f"{qpath.name:36s}: max_abs={max_abs:.4f} iou={iou_m}/{tot_a} pred={tot_b} max_c={max_c:.3f}px", flush=True)


def main():
    out_dir = ROOT / "build/antigravity-vision/outputs/models_int8_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = sample_cal_finder(56)
    src = ROOT / "build/companion/weights/finder_v24.onnx"
    in_name = onnx.load(str(src)).graph.input[0].name

    excl = ["/stem/stem.0/stem.0.0/Conv", "/head/head.1/head.1.0/Conv", "/head/head.2/Conv"]
    for tag, method, extra in [
        ("minmax_excl3", CalibrationMethod.MinMax, {"ActivationSymmetric": False, "WeightSymmetric": True}),
        ("pct9999_excl3", CalibrationMethod.Percentile, {"ActivationSymmetric": False, "WeightSymmetric": True, "CalibPercentile": 99.99}),
    ]:
        dst = out_dir / f"finder_v24_{tag}.onnx"
        quantize_static(
            model_input=str(src),
            model_output=str(dst),
            calibration_data_reader=ListReader(in_name, cal),
            quant_format=QuantFormat.QOperator,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=method,
            nodes_to_exclude=excl,
            extra_options=extra,
        )
        check_finder_40(dst)


if __name__ == "__main__":
    main()

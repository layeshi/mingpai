"""Static INT8 QDQ (and FP16) post-training quantization using strictly calibration walls.

Never reads dev, regression, or blind clips. Calibrates exclusively on frames
sampled from the frozen calibration_walls recorded in finder_v24.meta.json /
faces_v24.meta.json.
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


def sample_calibration_data(max_frames: int = 40, max_face_batches: int = 48):
    meta_finder = json.loads((ROOT / "build/companion/weights/finder_v24.meta.json").read_bytes())
    cal_walls = set(meta_finder["calibration_walls"])
    m = manifest.load_manifest(include_blind_paths=False)
    cal_games = [g for g in m["TRAIN_CAL_VISION"] if g["wall"] in cal_walls]
    assert len(cal_games) == len(cal_walls) == 14, f"expected 14 cal walls, got {len(cal_games)}"

    finder_inputs = []
    face_crops = []
    # Run baseline FP32 finder on calibration frames to collect realistic face crops
    finder_net = v.FinderV24Net(ROOT / "build/companion/weights/finder_v24.onnx")
    cv2.setNumThreads(2)

    frames_per_game = max(1, (max_frames + len(cal_games) - 1) // len(cal_games))
    for g in cal_games:
        cap = cv2.VideoCapture(str(g["video_path"]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Spread evenly across gameplay (skip blank intro)
        picks = np.linspace(max(10, int(n * 0.2)), max(11, int(n * 0.9)), frames_per_game, dtype=int)
        for f_idx in sorted(set(int(x) for x in picks)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, im = cap.read()
            if not ok:
                continue
            blob = v.normalize_bgr(im[None])
            finder_inputs.append(blob)
            if len(face_crops) < max_face_batches * 16:
                for q, _score, back, _clear in finder_net.detect(im):
                    if back < 0.5:
                        face_crops.append(v.rectify_48(im, q))
            if len(finder_inputs) >= max_frames:
                break
        cap.release()
        if len(finder_inputs) >= max_frames:
            break

    # Build 16-crop batches for faces_v24 calibration (including rotations)
    face_inputs = []
    for i in range(0, min(len(face_crops), max_face_batches * 4), 4):
        part = face_crops[i : i + 4]
        if len(part) == 4:
            face_inputs.append(v.rotation_batch(part))  # shape (16, 3, 48, 48)

    print(f"Collected {len(finder_inputs)} finder cal frames, {len(face_inputs)} face cal batches (x16)", flush=True)
    return finder_inputs, face_inputs


def quantize_one(
    src_path: Path,
    dst_path: Path,
    cal_arrays: list[np.ndarray],
    exclude_nodes: list[str],
    *,
    method=CalibrationMethod.MinMax,
):
    model = onnx.load(str(src_path))
    in_name = model.graph.input[0].name
    reader = ListReader(in_name, cal_arrays)
    # Use U8 activations + S8 per-channel weights (QDQ) -> native XNNPACK ARM64 fast path!
    quantize_static(
        model_input=str(src_path),
        model_output=str(dst_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=method,
        nodes_to_exclude=exclude_nodes,
        extra_options={
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
        },
    )
    print(
        f"Quantized {src_path.name} ({src_path.stat().st_size/1e6:.2f}MB) -> "
        f"{dst_path.name} ({dst_path.stat().st_size/1e6:.2f}MB)",
        flush=True,
    )


def quick_parity_check(out_dir: Path):
    """Compare FP32 vs INT8 QDQ on the 40 saved Android test inputs (read-only check)."""
    base = ROOT / "build/phone-cs2.a4lIzz/vision"
    m = json.loads((base / "manifest.json").read_bytes())
    th = json.loads((ROOT / "build/companion/weights/finder_v24.meta.json").read_bytes())["threshold"]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4

    for net_name in ("finder_v24", "faces_v24"):
        qpath = out_dir / f"{net_name}_int8.onnx"
        sess = ort.InferenceSession(str(qpath), opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        total, matched, max_corner = 0, 0, 0.0
        for tag, z in m["samples"].items():
            if z["net"] != net_name:
                continue
            x = np.fromfile(base / "inputs" / f"{tag}.bin", np.float32).reshape(z["shape"])
            got = sess.run(z["names"], {in_name: x})
            exp = np.load(base / f"{tag}.npz")
            ex = [exp[k] for k in z["names"]]
            if net_name == "finder_v24":
                a = v.decode_proposals(ex[0][0], th, z["shape"][-1:-3:-1])
                b = v.decode_proposals(got[0][0], th, z["shape"][-1:-3:-1])
                total += 1
                if len(a) == len(b):
                    # Match nearest proposals
                    ok = True
                    for pa, pb in zip(a, b):
                        d = float(np.max(np.abs(pa[0] - pb[0])))
                        max_corner = max(max_corner, d)
                        if d > 2.0 or (pa[2] < 0.5) != (pb[2] < 0.5):
                            ok = False
                    matched += int(ok)
            else:
                c_ex = v.average_logits(ex[0], ex[0].shape[0] // 4).argmax(1)
                c_gt = v.average_logits(got[0], got[0].shape[0] // 4).argmax(1)
                total += len(c_ex)
                matched += int((c_ex == c_gt).sum())
        if net_name == "finder_v24":
            print(f"[INT8 parity] finder_v24: exact_count_and_surface={matched}/{total}, max_corner_diff={max_corner:.2f}px")
        else:
            print(f"[INT8 parity] faces_v24: argmax_match={matched}/{total} ({matched/max(1,total)*100:.2f}%)")


def main():
    out_dir = ROOT / "build/antigravity-vision/outputs/models_int8"
    out_dir.mkdir(parents=True, exist_ok=True)
    finder_cal, face_cal = sample_calibration_data(max_frames=36, max_face_batches=48)
    quantize_one(
        ROOT / "build/companion/weights/finder_v24.onnx",
        out_dir / "finder_v24_int8.onnx",
        finder_cal,
        exclude_nodes=["/head/head.2/Conv"],
        method=CalibrationMethod.MinMax,
    )
    quantize_one(
        ROOT / "build/companion/weights/faces_v24.onnx",
        out_dir / "faces_v24_int8.onnx",
        face_cal,
        exclude_nodes=["/14/Gemm"],
        method=CalibrationMethod.MinMax,
    )
    quick_parity_check(out_dir)


if __name__ == "__main__":
    main()

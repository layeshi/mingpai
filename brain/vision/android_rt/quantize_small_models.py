"""Leak-free static INT8 QOperator quantization for action_v23 and strip_v23.

Calibrates strictly on real frames sampled from TRAIN_CAL_CS (never DEV_CS,
regression, or blind). Verifies exact 40-frame argmax parity vs Mac FP32.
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

from brain.vision.companion import manifest
from brain.vision.companion.engine import CompanionEngine
from brain.vision.android_rt.optimized_vision import OptConfig, run_optimized_stream
from brain.vision.android_rt.mps_runner import OnnxMpsNet


class ListReader(CalibrationDataReader):
    def __init__(self, input_name: str, arrays: list[np.ndarray]):
        self.input_name = input_name
        self._iter = iter([{input_name: a} for a in arrays])

    def get_next(self):
        return next(self._iter, None)


def collect_train_cal_inputs(max_action: int = 80, max_strip: int = 60):
    m = manifest.load_manifest(include_blind_paths=False)
    train_games = m["TRAIN_CAL_CS"][:4]
    act_inputs, str_inputs = [], []

    actual_read = cv2.dnn.readNetFromONNX

    class Tap:
        def __init__(self, path):
            self.net = actual_read(path)
            self.name = Path(path).stem
            self.x = None

        def setInput(self, x):
            self.x = x.copy()
            return self.net.setInput(x)

        def forward(self, *args):
            if self.name == "action_v23" and len(act_inputs) < max_action:
                act_inputs.append(self.x.astype(np.float32))
            elif self.name == "strip_v23" and len(str_inputs) < max_strip:
                str_inputs.append(self.x.astype(np.float32))
            return self.net.forward(*args)

    mps_cache = {}
    def get_mps(p):
        if p not in mps_cache:
            mps_cache[p] = OnnxMpsNet(p, device="mps")
        return mps_cache[p]

    cv2.dnn.readNetFromONNX = Tap
    try:
        cv2.setNumThreads(2)
        for g in train_games:
            eng = CompanionEngine()
            cfg = OptConfig(name="cal", finder_width=1024, adaptive_rot=True, rot_thresh=0.992)
            for _ in run_optimized_stream(
                Path(g["video_path"]), ROOT / "build/companion/weights", eng, cfg,
                finder_backend=get_mps, faces_backend=get_mps
            ):
                if len(act_inputs) >= max_action and len(str_inputs) >= max_strip:
                    break
            if len(act_inputs) >= max_action and len(str_inputs) >= max_strip:
                break
    finally:
        cv2.dnn.readNetFromONNX = actual_read

    print(f"Collected {len(act_inputs)} action_v23 and {len(str_inputs)} strip_v23 cal inputs from TRAIN_CAL_CS", flush=True)
    return act_inputs, str_inputs


def check_parity(out_dir: Path):
    base = ROOT / "build/phone-cs2.a4lIzz/vision"
    m = json.loads((base / "manifest.json").read_bytes())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2

    for net_name in ("action_v23", "strip_v23"):
        qpath = out_dir / f"{net_name}_int8qop.onnx"
        sess = ort.InferenceSession(str(qpath), opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        matched, total, max_abs = 0, 0, 0.0
        for tag, z in m["samples"].items():
            if z["net"] != net_name:
                continue
            x = np.fromfile(base / "inputs" / f"{tag}.bin", np.float32).reshape(z["shape"])
            got = sess.run(z["names"], {in_name: x})
            ex = [np.load(base / f"{tag}.npz")[k] for k in z["names"]]
            max_abs = max(max_abs, max(float(np.max(np.abs(a - b))) for a, b in zip(got, ex)))
            if net_name == "action_v23":
                t = [a.argmax() for a in ex[:4]] + [int(np.clip(np.rint(ex[4].item() * 8), 0, 8))]
                d = [a.argmax() for a in got[:4]] + [int(np.clip(np.rint(got[4].item() * 8), 0, 8))]
            else:
                t = [ex[0].argmax(), *ex[1].reshape(4, -1).argmax(1)]
                d = [got[0].argmax(), *got[1].reshape(4, -1).argmax(1)]
            matched += int(np.sum(np.array(t) == np.array(d)))
            total += len(t)
        print(f"[INT8 QOp parity] {net_name:12s}: matched={matched}/{total} max_abs={max_abs:.5f} size={qpath.stat().st_size/1e6:.2f}MB", flush=True)


def main():
    out_dir = ROOT / "build/antigravity-vision/outputs/models_int8"
    act_cal, str_cal = collect_train_cal_inputs(80, 60)

    for net_name, cal in [("action_v23", act_cal), ("strip_v23", str_cal)]:
        src = ROOT / "build/v23/weights" / f"{net_name}.onnx"
        dst = out_dir / f"{net_name}_int8qop.onnx"
        model = onnx.load(str(src))
        in_name = model.graph.input[0].name
        # Exclude final linear output heads (Gemm/MatMul) to preserve exact classification logits
        excl = [n.name for n in model.graph.node if n.op_type in ("Gemm", "MatMul")]
        print(f"{net_name}: excluding {len(excl)} linear heads: {excl}", flush=True)
        quantize_static(
            model_input=str(src),
            model_output=str(dst),
            calibration_data_reader=ListReader(in_name, cal),
            quant_format=QuantFormat.QOperator,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=excl,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
    check_parity(out_dir)


if __name__ == "__main__":
    main()

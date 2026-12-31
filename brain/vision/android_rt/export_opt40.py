"""Capture real optimized-pipeline FP32 tensors for the exact 40 Android benchmark frames.

Runs the causal optimized vision stream from frame 0 through motion-247 and
table-149, saving every model invocation (input .bin, reference .npz, order.txt,
manifest.json) during motion 228-247 and table 130-149 so the Android device can
execute and verify the exact optimized workload head-to-head against the baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/Users/mac/images/projects/AI-glass")
REPO = ROOT / "build/antigravity-vision/repo"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT))

from brain.vision.companion.engine import CompanionEngine
from brain.vision.companion_viewer import source
from brain.vision.android_rt.optimized_vision import OptConfig, run_optimized_stream
from brain.vision.android_rt.run_ablation import PRESETS


def capture(preset_name: str, out_dir: Path, threads: int = 2):
    cv2.setNumThreads(threads)
    cfg = PRESETS[preset_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    inp_dir = out_dir / "inputs"
    inp_dir.mkdir(exist_ok=True)

    actual_read = cv2.dnn.readNetFromONNX
    expected_nets = {"finder_v24", "faces_v24", "action_v23", "strip_v23"}
    state = {"frame": None, "take": False, "calls": [], "meta": {}, "frames": []}

    class Recorder:
        def __init__(self, path):
            self.net = actual_read(path)
            self.name = Path(path).stem
            assert self.name in expected_nets, f"unexpected net {self.name}"
            self.x = None

        def setInput(self, x):
            self.x = x
            return self.net.setInput(x)

        def forward(self, *args):
            out = self.net.forward(*args)
            if state["take"]:
                names = list(args[0]) if args else self.net.getUnconnectedOutLayersNames()
                res = list(out) if args else [out]
                tag = f"o{len(state['meta']):03d}"
                np.ascontiguousarray(self.x, dtype="<f4").tofile(inp_dir / f"{tag}.bin")
                np.savez(out_dir / f"{tag}.npz", **dict(zip(names, res, strict=True)))
                # Record whether faces_v24 call is 1-rot or 4-rot? Just check raw argmax per crop!
                state["meta"][tag] = dict(
                    net=self.name,
                    shape=list(self.x.shape),
                    names=list(names),
                    frame=state["frame"],
                    rotations=1,  # per-row exact argmax check for arbitrary optimized batches
                )
                state["calls"].append(tag)
            return out

    cv2.dnn.readNetFromONNX = Recorder
    try:
        weights = ROOT / "build/companion/weights"
        for clip_key, selected in [("motion", set(range(228, 248))), ("table", set(range(130, 150)))]:
            engine = CompanionEngine()
            # Re-bind action/strip inside engine so Recorder wraps them too
            stream = run_optimized_stream(
                source.video(clip_key), weights, engine, cfg, stop=max(selected)
            )
            for row, cstat, _ in stream:
                pass
    finally:
        cv2.dnn.readNetFromONNX = actual_read


def capture_clean(preset_name: str, out_dir: Path, threads: int = 2):
    """Frame-synchronized capture hooking before each frame's step."""
    cv2.setNumThreads(threads)
    cfg = PRESETS[preset_name]
    out_dir.mkdir(parents=True, exist_ok=True)
    inp_dir = out_dir / "inputs"
    inp_dir.mkdir(exist_ok=True)

    actual_read = cv2.dnn.readNetFromONNX
    expected_nets = {"finder_v24", "faces_v24", "action_v23", "strip_v23"}
    state = {"frame": None, "take": False, "calls": [], "meta": {}, "frames": []}

    class Recorder:
        def __init__(self, path):
            self.net = actual_read(path)
            self.name = Path(path).stem
            assert self.name in expected_nets, f"unexpected net {self.name}"
            self.x = None

        def setInput(self, x):
            self.x = x
            return self.net.setInput(x)

        def forward(self, *args):
            out = self.net.forward(*args)
            if state["take"]:
                names = list(args[0]) if args else self.net.getUnconnectedOutLayersNames()
                res = list(out) if args else [out]
                tag = f"o{len(state['meta']):03d}"
                np.ascontiguousarray(self.x, dtype="<f4").tofile(inp_dir / f"{tag}.bin")
                np.savez(out_dir / f"{tag}.npz", **dict(zip(names, res, strict=True)))
                state["meta"][tag] = dict(
                    net=self.name,
                    shape=list(self.x.shape),
                    names=list(names),
                    frame=state["frame"],
                    rotations=1,
                )
                state["calls"].append(tag)
            return out

    # Hook v._frames so state['take'] flips BEFORE processing frame i!
    from brain.vision.companion import vision_v24 as v
    from brain.vision.android_rt.mps_runner import OnnxMpsNet
    orig_frames = v._frames

    class MpsRecorder(OnnxMpsNet):
        def __init__(self, path):
            super().__init__(path, device="mps")
            self.name = Path(path).stem
        def forward(self, out_names=None):
            out = super().forward(out_names)
            if state["take"]:
                names = list(out_names) if out_names else self.getUnconnectedOutLayersNames()
                res = list(out) if out_names else [out]
                tag = f"o{len(state['meta']):03d}"
                np.ascontiguousarray(self._x, dtype="<f4").tofile(inp_dir / f"{tag}.bin")
                np.savez(out_dir / f"{tag}.npz", **dict(zip(names, res, strict=True)))
                state["meta"][tag] = dict(
                    net=self.name,
                    shape=list(self._x.shape),
                    names=list(names),
                    frame=state["frame"],
                    rotations=1,
                )
                state["calls"].append(tag)
            return out

    cv2.dnn.readNetFromONNX = Recorder
    try:
        weights = ROOT / "build/companion/weights"
        for clip_key, selected in [("motion", set(range(228, 248))), ("table", set(range(130, 150)))]:
            def wrapped_frames(path, stop, _ck=clip_key, _sel=selected):
                for i, im, ms in orig_frames(path, stop):
                    state["frame"] = f"{_ck}-{i}"
                    state["take"] = i in _sel
                    state["calls"] = []
                    yield i, im, ms
                    if state["take"]:
                        state["frames"].append([state["frame"], list(state["calls"])])
            v._frames = wrapped_frames
            engine = CompanionEngine()
            for _row, _cstat, _im in run_optimized_stream(
                source.video(clip_key), weights, engine, cfg, stop=max(selected),
                finder_backend=MpsRecorder, faces_backend=MpsRecorder,
            ):
                pass
    finally:
        v._frames = orig_frames
        cv2.dnn.readNetFromONNX = actual_read

    # Build order.txt with 3 warmup iterations per unique (net, shape) + all 40 frames
    meta = state["meta"]
    plan_lines = {}
    for tag, info in meta.items():
        sh = info["shape"]
        nms = info["names"]
        plan_lines[tag] = f"{tag} {info['net']} {len(sh)} " + " ".join(map(str, sh)) + f" {len(nms)} " + " ".join(nms)

    warm_tags = {}
    for _fr, ids in state["frames"]:
        for tag in ids:
            key = (meta[tag]["net"], tuple(meta[tag]["shape"]))
            warm_tags.setdefault(key, tag)

    with (inp_dir / "order.txt").open("w") as f:
        for _ in range(3):
            for tag in warm_tags.values():
                print("warm", plan_lines[tag], file=f)
        for fr, ids in state["frames"]:
            for tag in ids:
                print(fr, plan_lines[tag], file=f)

    manifest_out = {
        "preset": preset_name,
        "samples": meta,
        "frames": state["frames"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2))
    print(f"Captured {preset_name}: {len(state['frames'])} frames, {len(meta)} total model calls -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(PRESETS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    capture_clean(args.preset, args.out)

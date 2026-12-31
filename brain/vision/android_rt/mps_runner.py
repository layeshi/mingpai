"""Exact FP32 ONNX graph executor on Apple Silicon MPS (for fast Mac-side ablation).

Executes the exact frozen ONNX graph (Conv, Relu, Add, Resize, AveragePool,
Sigmoid, Mul, Flatten, Gemm, Constant) in float32 on PyTorch MPS so 46-game
accuracy ablations finish in minutes with <1e-5 parity vs OpenCV DNN, without
contending with CPU background tasks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/mac/images/projects/AI-glass")
for extra in (ROOT / "build/lab/lib/python3.12/site-packages", ROOT / "build/v123/onnx"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import onnx
from onnx import numpy_helper
import torch
import torch.nn.functional as F


def _attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == onnx.AttributeProto.INT:
                return int(a.i)
            if a.type == onnx.AttributeProto.INTS:
                return [int(x) for x in a.ints]
            if a.type == onnx.AttributeProto.FLOAT:
                return float(a.f)
            if a.type == onnx.AttributeProto.STRING:
                return a.s.decode()
            if a.type == onnx.AttributeProto.TENSOR:
                return numpy_helper.to_array(a.t)
    return default


class OnnxMpsNet:
    """Drop-in OpenCV DNN-compatible wrapper executing an ONNX CNN on PyTorch MPS."""

    def __init__(self, path: str | Path, device: str = "mps"):
        self.device = torch.device(device if (device != "mps" or torch.backends.mps.is_available()) else "cpu")
        model = onnx.load(str(path))
        self.graph = model.graph
        self.in_name = self.graph.input[0].name
        self.out_names = [o.name for o in self.graph.output]
        self.consts: dict[str, torch.Tensor | np.ndarray] = {}
        for init in self.graph.initializer:
            arr = numpy_helper.to_array(init)
            if arr.dtype == np.float32:
                self.consts[init.name] = torch.from_numpy(arr.copy()).to(self.device)
            else:
                self.consts[init.name] = arr.copy()
        self.nodes = list(self.graph.node)
        for n in self.nodes:
            if n.op_type == "Constant":
                arr = _attr(n, "value")
                if arr.dtype == np.float32:
                    self.consts[n.output[0]] = torch.from_numpy(arr.copy()).to(self.device)
                else:
                    self.consts[n.output[0]] = arr.copy()
        self._x = None

    def setInput(self, x: np.ndarray):
        self._x = x

    def getUnconnectedOutLayersNames(self):
        return list(self.out_names)

    def forward(self, out_names=None):
        with torch.no_grad():
            x_np = np.ascontiguousarray(self._x, np.float32)
            real_b = x_np.shape[0]
            # Pad small variable batch sizes for 48x48 faces to avoid MPS shader recompilation
            pad_b = real_b
            if x_np.ndim == 4 and x_np.shape[2:] == (48, 48) and real_b <= 64:
                for bucket in (4, 8, 16, 32, 64):
                    if real_b <= bucket:
                        pad_b = bucket
                        break
                if pad_b != real_b:
                    buf = np.zeros((pad_b, *x_np.shape[1:]), np.float32)
                    buf[:real_b] = x_np
                    x_np = buf
            env = dict(self.consts)
            env[self.in_name] = torch.from_numpy(x_np).to(self.device)
            for n in self.nodes:
                op = n.op_type
                if op == "Constant":
                    continue
                if op == "Conv":
                    x = env[n.input[0]]
                    w = env[n.input[1]]
                    b = env[n.input[2]] if len(n.input) > 2 and n.input[2] else None
                    strides = tuple(_attr(n, "strides", [1, 1]))
                    pads = _attr(n, "pads", [0, 0, 0, 0])
                    dilations = tuple(_attr(n, "dilations", [1, 1]))
                    group = _attr(n, "group", 1)
                    if pads[0] == pads[2] and pads[1] == pads[3]:
                        y = F.conv2d(x, w, b, stride=strides, padding=(pads[0], pads[1]), dilation=dilations, groups=group)
                    else:
                        x = F.pad(x, (pads[1], pads[3], pads[0], pads[2]))
                        y = F.conv2d(x, w, b, stride=strides, padding=0, dilation=dilations, groups=group)
                    env[n.output[0]] = y
                elif op == "Relu":
                    env[n.output[0]] = F.relu(env[n.input[0]])
                elif op == "Add":
                    env[n.output[0]] = env[n.input[0]] + env[n.input[1]]
                elif op == "Mul":
                    env[n.output[0]] = env[n.input[0]] * env[n.input[1]]
                elif op == "Sigmoid":
                    env[n.output[0]] = torch.sigmoid(env[n.input[0]])
                elif op == "Resize":
                    x = env[n.input[0]]
                    mode = _attr(n, "mode", "nearest")
                    scales = env[n.input[2]]
                    if isinstance(scales, torch.Tensor):
                        scales = scales.detach().cpu().numpy()
                    sf = (float(scales[2]), float(scales[3]))
                    env[n.output[0]] = F.interpolate(x, scale_factor=sf, mode=mode)
                elif op == "AveragePool":
                    x = env[n.input[0]]
                    ks = tuple(_attr(n, "kernel_shape"))
                    st = tuple(_attr(n, "strides", list(ks)))
                    pads = _attr(n, "pads", [0, 0, 0, 0])
                    env[n.output[0]] = F.avg_pool2d(x, kernel_size=ks, stride=st, padding=(pads[0], pads[1]))
                elif op == "Flatten":
                    axis = _attr(n, "axis", 1)
                    env[n.output[0]] = torch.flatten(env[n.input[0]], start_dim=axis)
                elif op == "Gemm":
                    a, b = env[n.input[0]], env[n.input[1]]
                    if _attr(n, "transA", 0):
                        a = a.T
                    if _attr(n, "transB", 0):
                        b = b.T
                    y = a @ b
                    if len(n.input) > 2 and n.input[2]:
                        y = y + env[n.input[2]]
                    env[n.output[0]] = y
                else:
                    raise NotImplementedError(f"Unsupported ONNX op: {op}")
            if out_names is None:
                return env[self.out_names[0]].detach().cpu().numpy()[:real_b]
            return [env[k].detach().cpu().numpy()[:real_b] for k in out_names]

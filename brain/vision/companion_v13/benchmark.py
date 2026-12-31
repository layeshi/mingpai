"""Opt-in detector comparison on unlocked clips only. No default runtime changes."""
import argparse
import json
from zipfile import ZipFile

import cv2
import numpy as np

from brain.vision.companion_viewer import source
from brain.vision.companion_viewer.presenter import Presenter
from brain.vision.companion.recovery import RecoveryEngine
from brain.vision.companion.kongs import KongEngine


class OrtNet:
    """Small OpenCV-style interface, keeping V24 preprocessing and decoding unchanged."""

    def __init__(self, path, *, coreml=False, fixed_faces=False, fixed_finder=False):
        import onnxruntime as rt

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 2 if coreml else 8
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        if coreml:
            options = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndNeuralEngine"}
            if fixed_faces:
                opts.add_free_dimension_override_by_name("batch", 64)
            if fixed_finder:
                for name, size in (("batch", 1), ("height", 576), ("width", 1024)):
                    opts.add_free_dimension_override_by_name(name, size)
            if fixed_faces or fixed_finder:
                options.update(MLComputeUnits="ALL", RequireStaticInputShapes="1")
            providers.insert(0, ("CoreMLExecutionProvider", options))
        self.session = rt.InferenceSession(path, opts, providers=providers)
        if coreml and "CoreMLExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("CoreML execution provider unavailable")
        self.name = self.session.get_inputs()[0].name

    def setInput(self, image):
        self.image = image

    def forward(self):
        return self.session.run(None, {self.name: self.image})[0]


def coreml_net(path):
    return OrtNet(path, coreml=True)


class StaticFinder(OrtNet):
    """Run full studio frames at native resolution and keep variable-size strip proposals intact."""
    def __init__(self, path):
        super().__init__(path, coreml=True, fixed_finder=True)
        self.shape = (1, 3, 576, 1024)
        if tuple(self.session.get_inputs()[0].shape) != self.shape:
            raise ValueError("unexpected V24 finder shape")
        self.path = path
        self.variable = None

    def forward(self):
        if self.image.shape == self.shape:
            return super().forward()
        if self.variable is None:
            self.variable = coreml_net(self.path)
        self.variable.setInput(self.image)
        return self.variable.forward()


class StaticFaces(OrtNet):
    """16 faces × four rotations. Only pad the independent batch axis."""

    def __init__(self, path):
        super().__init__(path, coreml=True, fixed_faces=True)
        if self.session.get_inputs()[0].shape != [64, 3, 48, 48]:
            raise ValueError("unexpected V24 face shape")
        self.image = np.empty((64, 3, 48, 48), np.float32)

    def setInput(self, image):
        if (image.shape[1:] != (3, 48, 48) or image.dtype != np.float32
                or len(image) not in range(4, 65, 4)):
            raise ValueError("expected four rotations of 1 to 16 faces")
        self.count = len(image)
        self.image[:self.count] = image
        self.image[self.count:] = 0

    def forward(self):
        return super().forward()[:self.count]


BACKENDS = {"opencv": {}, "ort": dict(finder_backend=OrtNet),
            "coreml": dict(finder_backend=coreml_net, faces_backend=coreml_net),
            "coreml-static": dict(finder_backend=coreml_net, faces_backend=StaticFaces),
            "coreml-grip": dict(finder_backend=coreml_net, faces_backend=StaticFaces, watch_grip=True)}
BACKENDS["coreml-recovery"] = dict(BACKENDS["coreml-grip"], engine_factory=RecoveryEngine)
BACKENDS["coreml-fixed"] = dict(BACKENDS["coreml-recovery"], finder_backend=StaticFinder)
BACKENDS["coreml-kongs"] = dict(BACKENDS["coreml-fixed"], engine_factory=KongEngine)


def compare(key, backend):
    _, pipeline = source.live_pipeline(source.video(key), **BACKENDS[backend])
    actual = [row for row, _ in pipeline]
    with ZipFile(source.archive(key)) as z:
        reference = json.loads(z.read("track.json"))
    for path in (source.video(key), *source.inputs()):
        if source.digest(path) != reference["files"][str(path.relative_to(source.ROOT))]:
            raise ValueError(f"cache dependency mismatch: {path.name}")
    a, b = Presenter(), Presenter()
    changes = {key: [] for key in ("tip", "events", "board", "visible", "locked")}
    for i, (x, y) in enumerate(zip(reference["rows"], actual, strict=True)):
        before, after = a.step(x), b.step(y)
        for field in changes:
            if before[field] != after[field]:
                changes[field].append(i)
    ms = np.array([r["ms"] for r in actual])
    return dict(clip=key, backend=backend, frames=len(actual), changed_frames=changes,
                mean_ms=round(float(ms.mean()), 2), p95_ms=round(float(np.percentile(ms, 95)), 2),
                over_200=int((ms > 200).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", choices=source.CLIPS, action="append")
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for key in args.clip or source.CLIPS:
        print(json.dumps(compare(key, args.backend)), flush=True)

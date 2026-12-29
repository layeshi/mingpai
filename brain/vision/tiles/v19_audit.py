"""Recreate the original training batches without updating parameters.

Check every 2x2 determinant against the explicit area, including on systems
where the linear algebra backend signals invalid values for finite batches.
"""

import argparse
import hashlib
import json
import random
import warnings
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import onnx
from dataset import pixels, rows
from features import CODES, normalize, rectify
from predict import WEIGHTS
from train_faces import glyphs, simulate
from train_finder import example, prepare
from train_v19 import shift


def check(root, ink, record):
    meta = json.loads(record.read_text())
    cv2.setNumThreads(1)
    rng = random.Random(meta["seed"])
    gen = np.random.default_rng(meta["seed"])
    train = list(rows(root, "train"))
    data = [prepare(pixels(root, r), r) for r in train]
    source = [
        (CODES.index(t["code"]), rectify(im, t["quad"]))
        for r, (im, *_) in zip(train, data, strict=True)
        for t in r["objects"]
        if t["code"] and t["visible"] >= 76
    ]
    extra = [
        (
            i,
            cv2.resize(
                cv2.imread(str(ink / (c + ".png"))),
                (64, 64),
                interpolation=cv2.INTER_AREA,
            ),
        )
        for i, c in enumerate(CODES)
    ]
    base = glyphs() + extra * 2
    assert sorted({r["wall"] for r in train}) == meta["walls"]
    assert (len(data), len(source), len(base)) == (
        meta["images"],
        meta["patches"],
        meta["glyphs"],
    )
    result = {
        "face_samples": 0,
        "detector_samples": 0,
        "determinants": 0,
        "warnings": 0,
        "tensors": 0,
    }
    for model, info in meta["models"].items():
        file = WEIGHTS / "v19" / (model + ".onnx")
        assert info["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
        network = onnx.load(file)
        onnx.checker.check_model(network)
        for node in network.graph.initializer:
            assert np.isfinite(onnx.numpy_helper.to_array(node)).all()
            result["tensors"] += 1
    for _ in range(meta["models"]["faces"]["steps"]):
        imgs, y = zip(
            *(
                simulate(base, source if rng.random() < 0.78 else [], rng, gen)
                for _ in range(96)
            )
        )
        x = normalize([shift(im, rng) for im in imgs])
        x += gen.standard_normal(x.shape, dtype=np.float32) * rng.uniform(0.01, 0.22)
        assert min(y) >= 0 and max(y) <= 27 and np.isfinite(x).all()
        result["face_samples"] += len(x)
    original = np.linalg.det

    def measured(a):
        assert np.isfinite(a).all()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            det = original(a)
        result["warnings"] += len(caught)
        result["determinants"] += len(det)
        v = a.astype(np.float64)
        explicit = v[:, 0, 0] * v[:, 1, 1] - v[:, 0, 1] * v[:, 1, 0]
        assert np.isfinite(det).all()
        np.testing.assert_allclose(det, explicit, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(np.abs(det) >= 230, np.abs(explicit) >= 230)
        return det

    with patch.object(np.linalg, "det", measured):
        for _ in range(meta["models"]["finder"]["steps"]):
            images, y = zip(*(example(data, rng) for _ in range(10)))
            x = np.stack([shift(im, rng) for im in images])
            assert np.isfinite(x).all() and np.isfinite(np.stack(y)).all()
            result["detector_samples"] += len(x)
    return {**result, "all_finite": True, "all_area_cuts_equal": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "ink", "record", "out"):
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    result = check(args.root, args.ink, args.record)
    print(result)
    args.out.write_text(json.dumps(result, indent=2) + "\n")

"""C3 contracts. All model calls are in-memory doubles, no accelerator required."""
import ast
from copy import deepcopy
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from brain.vision.companion import train_faces_v24 as faces
from brain.vision.companion import train_finder_v24 as finder
from brain.vision.companion import vision_v24 as v
from brain.vision.companion.engine import CompanionEngine


def box(x, y, w=24, h=24):
    return np.float32([[x, y], [x+w, y], [x+w, y+h], [x, y+h]])


def peak(out, quad, logit=5, *, cell=None, back=-5, clear=5):
    x, y = (quad.mean(0) // 4).astype(int) if cell is None else cell
    out[0, y, x] = logit
    out[1:9, y, x] = ((quad - [4*x+2, 4*y+2])/24).reshape(-1)
    out[9:, y, x] = back, clear


class DNN:
    def __init__(self, compute):
        self.compute = compute
        self.calls = []

    def setInput(self, x):
        self.calls.append(x)

    def forward(self):
        return self.compute(self.calls[-1])


def detector(compute, **kwargs):
    with patch.object(v, "verify_weight_receipt", return_value={"threshold": .42}), \
            patch.object(cv2.dnn, "readNetFromONNX", return_value=DNN(compute)):
        return v.FinderV24Net("finder_v24.onnx", **kwargs)


class Classifier:
    def classify(self, crops):
        p = np.zeros((len(crops), 28))
        p[:, v.CODES.index("T7")] = .996
        p[:, 27] = .004
        return p


class InputLayout(unittest.TestCase):
    def test_single_image_matches_original_float32_normalization(self):
        image = np.arange(256 * 9, dtype=np.uint8).reshape(1, 3, 256, 3)
        for x in (image, image[:, :, ::-1], np.repeat(image, 2, axis=0)):
            expected = ((x.astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2)
            actual = v.normalize_bgr(x)
            self.assertTrue(actual.flags.c_contiguous)
            np.testing.assert_array_equal(actual, expected)


class SplitAndReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.walls, cls.jobs = faces.load_splits()

    def test_syntax_and_deployment_imports(self):
        for m in (faces, finder, v):
            source = Path(m.__file__).read_text()
            tree = ast.parse(source)
            compile(tree, m.__file__, "exec")
            if m is v:
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        self.assertFalse(any(n.name.startswith("torch") for n in node.names))
                    if isinstance(node, ast.ImportFrom):
                        self.assertFalse((node.module or "").startswith("torch"))

    def test_frozen_membership_and_exclusions(self):
        self.assertIs(finder.common.load_splits, faces.load_splits)
        frozen = json.loads(faces.SPLIT.read_bytes())
        v07 = json.loads((faces.V07 / "manifest.json").read_bytes())
        self.assertEqual(self.walls["train_walls"], frozen["train_walls"])
        self.assertEqual(self.walls["calibration_walls"], frozen["calibration"])
        self.assertEqual(self.walls["v07_train"], [r["wall"] for r in v07["walls"]
                                                   if r["split"] == "train"])
        self.assertEqual([len(self.walls[k]) for k in v.PARTITIONS], [92, 14, 20])
        seen = set().union(*self.walls.values())
        self.assertEqual(len(seen), 126)
        self.assertEqual(set(self.jobs), seen - set(self.walls["v07_train"]))
        self.assertEqual({w for w, j in self.jobs.items() if j["calibration"]},
                         set(frozen["calibration"]))
        from brain.vision.companion import manifest
        baseline = json.loads(manifest.BASELINE.read_bytes())["by_wall"]
        dev = {w for w, g in baseline.items() if g["rule"] == "cs-v1" and
               (g["cohort"] in ("A", "B") or w in frozen["validation"])}
        locked = {r["wall"] for r in faces.locked_metadata() if r["slot"] % 2 == 0}
        self.assertEqual((len(dev), len(locked)), (36, 10))
        self.assertFalse(seen & (dev | locked))
        for bad in (dev, locked, {self.walls["v07_train"][0]}):
            changed = deepcopy(self.walls)
            changed["train_walls"][0] = next(iter(bad))
            with self.assertRaises(ValueError):
                v.validate_partitions(changed)
        with self.assertRaisesRegex(ValueError, "overlap"):
            v.validate_partitions(self.walls, {self.walls["calibration_walls"][0]})

    def test_receipt_fails_before_loading(self):
        payload = b"test ONNX contents"
        good = dict(self.walls, model="faces_v24", smoke=False, input_size=48, temperature=1.4,
                    sha256=hashlib.sha256(payload).hexdigest())
        path = Path("test.onnx")

        def check(meta):
            def read(p, mode):
                self.assertEqual(mode, "rb")
                return io.BytesIO(payload if p == path else json.dumps(meta).encode())
            with patch.object(Path, "open", read):
                return v.verify_weight_receipt(path, "faces_v24")

        self.assertEqual(check(good), good)
        for change in (dict(sha256="0"*64), dict(smoke=True), dict(smoke=0),
                       dict(model="finder_v24"), dict(temperature=0), dict(temperature=np.nan),
                       dict(input_size=32), dict(calibration_walls=[]), dict(v07_train=[]),
                       dict(sampled_train_walls=good["train_walls"][:5])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(dict(good, **change))
        changed = deepcopy(good)
        a, b = changed["train_walls"], changed["calibration_walls"]
        a[0], b[0] = b[0], a[0]
        with self.assertRaises(ValueError):
            check(changed)


class FaceContracts(unittest.TestCase):
    def test_rectification_and_bgr(self):
        y, x = np.mgrid[:70, :80]
        image = np.uint8(np.stack((x, y, np.full_like(x, 255)), -1))
        crop = v.rectify_48(image, box(8, 9, 47, 47))
        np.testing.assert_array_equal(crop, image[9:57, 8:56])
        clip = v.rectify_48(image, box(-5, -8, 47, 47))
        np.testing.assert_array_equal(clip[0, 0], image[0, 0])
        np.testing.assert_array_equal(clip[-1, -1], image[39, 42])
        batch = v.normalize_bgr([crop, clip])
        self.assertEqual(batch.shape, (2, 3, 48, 48))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(batch.flags.c_contiguous)
        np.testing.assert_allclose(batch[0, :, 0, 0], (np.float32([8, 9, 255])-127.5)/127.5)
        np.testing.assert_allclose(batch[1, :, 0, 0], [-1, -1, 1])

    def test_rotation_mean_logits_before_temperature(self):
        crops = np.random.default_rng(123).integers(0, 256, (3, 48, 48, 3), dtype=np.uint8)

        def compute(x):
            out = np.zeros((len(x), 28), np.float32)
            out[:, 1] = x[:, 0, 0, 0] * 12
            out[:, -1] = 3
            return out
        stub = DNN(compute)
        with patch.object(v, "verify_weight_receipt", return_value={"temperature": 2}), \
                patch.object(cv2.dnn, "readNetFromONNX", return_value=stub):
            net = v.FacesV24Net("faces_v24.onnx", chunk=2)
        probs = net.classify(crops)
        self.assertEqual(probs.shape, (3, 28))
        self.assertEqual(len(v.CODES), 27)
        np.testing.assert_allclose(probs.sum(1), 1)
        self.assertEqual(net.last_stats["crops"], 3)
        self.assertEqual(net.last_stats["batches"], 2)
        self.assertGreaterEqual(net.last_stats["ms"], 0.)
        expected = np.mean([compute(v.normalize_bgr(np.rot90(crops, i, (1, 2))))
                            for i in range(4)], 0)
        p = np.exp(expected.astype(float) / 2)
        np.testing.assert_allclose(probs, p/p.sum(1, keepdims=True))
        self.assertEqual(net.classify([]).shape, (0, 28))
        with self.assertRaises(ValueError):
            v.average_logits(np.zeros((4, 27)), 1)

    def test_visibility_boundaries_and_event_sampling(self):
        for visible, area, expected in [(76, 160, "clean"), (75, 160, "occluded"),
                                        (35, 140, "occluded"), (34, 140, None),
                                        (55, 80, "small"), (21, 500, "hard_reject"),
                                        (22, 500, None), (80, 79, None)]:
            self.assertEqual(faces.bucket(dict(visible=visible, surface="face", code="T7"),
                                          area), expected)
        self.assertEqual(faces.bucket(dict(visible=80, surface="back"), 500), "hard_reject")
        samples = faces.face_frames(30, [dict(time=2.2, end=2.8)])
        self.assertEqual(samples, set(range(0, 30, 2)) | set(range(7, 19)))

    def test_temperature_and_accepted_errors(self):
        data = np.zeros(4, dtype=faces.PATCH)
        data["label"] = [0, 0, 1, 27]
        data["bucket"] = np.arange(4)
        z = np.zeros((4, 28))
        z[:, 0] = 12
        m = faces.face_metrics(z, data, 1.)
        self.assertEqual(m["wrong_face_at_95"], .5)
        self.assertEqual(m["reject_acc"], 0.)
        temp = faces.fit_temperature(z, data["label"])
        self.assertAlmostEqual(temp, 12 / np.log(27), places=5)
        self.assertLess(faces.face_metrics(z, data, temp)["nll"], m["nll"])

    def test_balanced_reproducible_batches_leave_bank_unchanged(self):
        bank = np.zeros(4, dtype=faces.PATCH)
        bank["bucket"] = np.arange(4)
        bank["label"] = [0, 1, 2, 27]
        bank["image"] = 137
        extra = [(bank["image"][0], 3)]
        sampler = faces.face_batches(SimpleNamespace(seed=21, batch=100, smoke=False),
                                     [bank], (extra, extra))
        x, y = sampler(1)
        self.assertEqual(x.shape, (100, 48, 48, 3))
        self.assertEqual(x.dtype, np.uint8)
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(np.bincount(y)[[0, 1, 2, 3, 27]].tolist(), [40, 25, 10, 10, 15])
        np.testing.assert_array_equal(x, sampler(1)[0])
        self.assertTrue((bank["image"] == 137).all())


class DetectorContracts(unittest.TestCase):
    def test_padding_unscale_convexity_nms_and_padding_center(self):
        def compute(x):
            self.assertEqual(x.shape, (1, 3, 64, 96))
            np.testing.assert_array_equal(x[:, :, -1], x[:, :, 49])
            out = np.full((11, 16, 24), -15, np.float32)
            peak(out, box(20, 8), 7)
            peak(out, box(22, 9), 5, cell=(11, 5))
            peak(out, box(55, 5)[[0, 2, 1, 3]])
            peak(out, box(52, 50, 10, 10))
            peak(out, box(6, 35, 5, 5))
            return out[None]
        net = detector(compute)
        im = np.zeros((100, 192, 3), np.uint8)
        im[-2:] = 255
        [(q, score, back, clear)] = net._detect(im, 96)
        np.testing.assert_allclose(q, box(40, 16, 48, 48), atol=1e-5)
        self.assertTrue(score > .99 and back < .01 and clear > .99)

    def test_flip_and_lower_band_deduplication(self):
        image = np.zeros((576, 1024, 3), np.uint8)
        q, other = box(500, 450), box(540, 450)

        def compute(x):
            h, w = x.shape[2:]
            out = np.full((11, h//4, w//4), -15, np.float32)
            if w == 1536:
                for candidate in (q, other):
                    peak(out, (candidate - np.float32([0, 322])) * np.float32([1.5, 381/254]))
            elif len(net.net.calls) == 2:
                peak(out, np.float32([1023, 575])-q)
            else:
                peak(out, q, 7)
            return out[None]
        net = detector(compute, fast_single_pass=False, hand_zoom=True)
        tiles = net.read(image, Classifier())
        self.assertEqual(net.last_stats["passes"], 3)
        self.assertEqual(len(tiles), 2)
        np.testing.assert_allclose(tiles[1]["quad"], other, atol=.01)
        self.assertEqual(tiles[1]["code"], "T7")
        self.assertEqual(len(tiles[0]["probs"]), 28)
        net.fast_single_pass = True
        net.min_hand = 1
        net.net.calls.clear()
        self.assertEqual(len(net.detect(image)), 1)
        self.assertEqual(net.last_stats["passes"], 1)
        with patch.object(net, "_detect", side_effect=[[(box(-2, 480), .9, 0, 1)], []]):
            net.detect(image)
            self.assertTrue(net.last_stats["zoomed"])

    def test_states_keep_probabilities_including_reject(self):
        net = detector(None)
        candidates = [(box(10, 10), .9, 0, .4), (box(50, 10, 10, 10), .9, 0, 1),
                      (box(90, 10), .9, 0, 1), (box(130, 10), .9, 1, 1),
                      (box(-10, 70), .9, 0, 1)]
        p = Classifier().classify([0]*4)
        p[2] = np.eye(28)[27]
        with patch.object(net, "detect", return_value=candidates):
            tiles = net.read(np.zeros((100, 160, 3), np.uint8), SimpleNamespace(classify=lambda _: p))
        self.assertEqual([t["state"] for t in tiles],
                         ["occluded", "small", "uncertain", "clear", "truncated"])
        self.assertNotIn("probs", tiles[3])
        for t in tiles:
            self.assertIsNone(t["code"])
            if t["surface"] == "face":
                self.assertAlmostEqual(sum(t["probs"]), 1.)
        self.assertEqual(tiles[2]["probs"][-1], 1.)

    def test_training_targets_and_threshold_sweep(self):
        q = np.stack([box(12, 12, 12, 12), box(40, 40, 10, 10)[::-1], box(65, 65)])
        y = finder.targets(q, np.float32([0, 1, 0]), np.float32([.22, .72, .21]))
        self.assertEqual(y.shape, (80, 80, 11))
        self.assertEqual(y[4, 4, 0], 1.)
        self.assertEqual(y[4, 4, 10], 0.)
        self.assertEqual(y[19, 19, 0], 0.)
        np.testing.assert_allclose(y[11, 11, 9:], [1., 1.])
        np.testing.assert_allclose(y[11, 11, 1:9].reshape(4, 2)*24 + 46, q[1, ::-1])
        frame = finder.prepare(None, [[q[0], 0, 60, "viewer"], [q[1], 1, 80, "landing"]])
        pairs = finder.match_frame(frame, [(q[0], .8, 0, 1), (np.roll(q[1, ::-1], 1, 0), .44, 1, 1),
                                           (q[2], .4, 0, 1)])
        cut, report = finder.sweep([pairs])
        self.assertEqual(cut, .42)
        self.assertEqual(report[cut]["overall_f1"], 1.)
        self.assertEqual(report[cut]["mean_corner_err_px"], 0.)
        self.assertEqual(report[.48]["river_recall"], 0.)
        chosen = finder.select_frames(340, [dict(action="DRAW", seat=0, end=5)], 0, random.Random(8))
        self.assertEqual(len(chosen), 28)
        self.assertTrue(chosen <= set(range(340)))
        empty = finder.prepare(None, [])
        self.assertEqual(finder.match_frame(empty, []), ([], []))


class Streams(unittest.TestCase):
    def setUp(self):
        self.im = np.random.default_rng(1).integers(0, 256, (576, 1024, 3), dtype=np.uint8)
        self.reads = 0

    def frames(self, path, stop):
        for i in range(3 if stop is None else stop+1):
            self.reads += 1
            yield i, self.im, i*200

    def test_capture_consumes_only_prefix_and_closes_on_short_video(self):
        times = iter((0, 200, 200))
        def get(prop):
            if prop == cv2.CAP_PROP_POS_MSEC:
                return next(times)
            return {cv2.CAP_PROP_FPS: 5, cv2.CAP_PROP_FRAME_COUNT: 8}[prop]
        with patch.object(cv2, "VideoCapture") as capture:
            cap = capture.return_value
            cap.get.side_effect = get
            cap.read.side_effect = [(True, self.im)] * 3 + [(False, None)]
            self.assertEqual([ms for _, _, ms in v._frames("video", 2)], [0, 200, 400])
            self.assertEqual(cap.read.call_count, 3)
            cap.release.assert_called_once()
            with self.assertRaisesRegex(ValueError, "short video"):
                list(v._frames("video", None))
            self.assertEqual(cap.release.call_count, 2)

    def test_cached_prefix_and_posterior(self):
        tiles = [dict(id=i, quad=box(400+i*36, 450).tolist(), zone="hand", seat=0,
                      surface="face", state=state, code="W1", confidence=.99)
                 for i, state in enumerate(("clear", "small", "uncertain", "occluded"))]
        row = dict(frame=0, t_ms=0, size=[1024, 576], tiles=tiles, memory={"stale": True})
        data = json.dumps(row).encode() + b"\nINVALID FUTURE ROW\n"
        engine = CompanionEngine(strip=False, action=False)
        engine.vision.reader = object()
        with patch.object(v, "_frames", self.frames), patch.object(gzip, "open", return_value=io.BytesIO(data)):
            [(i, image, enhanced)] = v.rescore_tracks_stream("video", "tracks.gz", Classifier(), stop=0)
        self.assertNotIn("memory", enhanced)
        self.assertEqual(self.reads, 1)
        self.assertTrue(all(len(t["probs"]) == 28 for t in enhanced["tiles"]))
        engine.step(i, image, enhanced)
        self.assertEqual([pool.code for pool in engine.vision.pools], ["T7"]*4)
        self.assertFalse(engine.vision.stats["soft_crops"])
        with self.assertRaises(ValueError):
            v.rescore_frame(1, image, row, Classifier())
        with patch.object(v, "_frames", self.frames), patch.object(gzip, "open", return_value=io.BytesIO(b"")):
            with self.assertRaisesRegex(ValueError, "missing tracks"):
                list(v.rescore_tracks_stream("video", "tracks.gz", Classifier()))

    def test_raw_pixels_actual_layout_tracker_and_engine(self):
        def compute(x):
            out = np.full((11, 144, 256), -16, np.float32)
            for i in range(6):
                peak(out, box(380+33*i, 450, 30, 43))
            return out[None]
        net = detector(compute)
        engine = CompanionEngine(strip=False, action=False)
        with patch.object(v, "_frames", self.frames), patch.object(gzip, "open", side_effect=AssertionError), \
                patch.object(cv2.dnn, "readNetFromONNX", side_effect=AssertionError):
            stream = v.raw_video_stream("video", net, Classifier(), stop=1, engine=engine)
            for expected, (i, im, row) in enumerate(stream):
                self.assertEqual(i, expected)
                self.assertEqual(self.reads, i+1)
                self.assertEqual(len(row["tiles"]), 6)
                self.assertEqual(row["tiles"][0]["zone"], "hand")
                self.assertEqual(len(row["tiles"][0]["probs"]), 28)
                engine.step(i, im, row)
                self.assertEqual(engine.vision.pools[0].code, "T7")
                self.assertEqual(engine.last, i)
        self.assertEqual(self.reads, 2)
        self.assertIs(engine.vision.reader, net)
        self.assertEqual(len(engine.vision.pools[0].samples), 2)


if __name__ == "__main__":
    unittest.main()

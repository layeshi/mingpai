"""V01–V03. Run with the local OpenCV runtime. No network, Blender or training needed."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1] / "vision/tiles"
sys.path.insert(0, str(HERE))
import dataset
from evaluate import match, score, stress, summary
from features import CODES, rectify
from predict import Reader, frames, run

SQUARE = [[8, 8], [28, 8], [28, 28], [8, 28]]


class Labels(unittest.TestCase):
    def test_grouping_is_by_wall_not_filename_or_rule(self):
        wall = list(range(27)) * 4
        key = dataset.wall_id(wall)
        self.assertEqual(
            dataset.split(key), dataset.split(dataset.wall_id(wall.copy()))
        )
        self.assertNotEqual(key, dataset.wall_id(wall[::-1]))
        with self.assertRaises(ValueError):
            dataset.wall_id(wall[:-1])
        with tempfile.TemporaryDirectory() as d:
            group = next(s for s in dataset.SPLITS if s != dataset.split(key))
            root = Path(d)
            (root / (group + ".jsonl")).write_text(
                json.dumps({"wall": key, "split": group})
            )
            with self.assertRaises(ValueError):
                list(dataset.rows(root, group))

    def test_back_and_unclear_identities_do_not_escape(self):
        objects = [
            {
                "id": i,
                "code": CODES[i % 27],
                "visible": 0,
                "in_frame": 0,
                "surface": "face",
                "quad_px": SQUARE,
            }
            for i in range(108)
        ]
        for i in range(5):
            objects[i].update(visible=80, in_frame=80)
        objects[1]["surface"] = "back"
        objects[2]["visible"] = 63
        objects[3]["visible"] = objects[3]["in_frame"] = 79
        objects[4]["surface"] = "edge"
        ann = dataset.annotate(objects, list(range(27)) * 4, [40, 40])
        self.assertEqual([o["code"] for o in ann], ["W1", None, None, None])
        self.assertTrue(all("id" not in o and "seat" not in o for o in ann))
        with self.assertRaises(ValueError):
            dataset.annotate(objects[1:], list(range(27)) * 4, [40, 40])
        objects[6]["code"] = "W1"
        with self.assertRaises(ValueError):
            dataset.annotate(objects, list(range(27)) * 4, [40, 40])

    def test_scoring_unknown_wrong_duplicates_and_unmatched(self):
        truth = [
            {
                "code": "T1",
                "surface": "face",
                "quad": SQUARE,
                "inside": 80,
                "visible": 80,
                "clear": True,
            }
        ]
        p = {"code": "T2", "surface": "face", "quad": SQUARE, "state": "clear"}
        counts, _, _ = score(truth, [p, p.copy()])
        self.assertEqual(
            (counts["matched"], counts["wrong"], counts["unmatched_named"]), (1, 1, 1)
        )
        self.assertEqual(summary(counts)["classified_per_match"], 0)
        p.update(code=None, state="uncertain")
        counts, _, _ = score(truth, [p])
        self.assertEqual(counts["rejected"], 1)
        self.assertIsNone(summary(counts)["accuracy_when_named"])
        self.assertEqual(score(truth, [])[0]["miss"], 1)
        self.assertEqual(match([], []), {})

    def test_rotation_transform_and_malformed_inputs(self):
        im = np.zeros((48, 80, 3), np.uint8)
        im[8:29, 8:29] = [8, 25, 155]
        q, obs = stress(im, [{"quad": SQUARE}], "rotate")
        np.testing.assert_array_equal(rectify(im, SQUARE), rectify(q, obs[0]["quad"]))
        with self.assertRaises(ValueError):
            next(frames(Path("https://example.invalid/v.mp4"), 1, 0))
        with self.assertRaises(ValueError):
            next(frames(HERE / "web/example.jpg", 0, 1))


class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(4)
        cls.net = Reader()

    def test_nothing_on_blank(self):
        for color in [(36, 103, 66), (248, 248, 245), (5, 5, 10)]:
            self.assertEqual(
                self.net.read(np.full((384, 640, 3), color, dtype=np.uint8)), []
            )

    def test_clipped_border_requires_stronger_evidence(self):
        class Border(Reader):
            def _fused(self, im):
                for left in (-1, -1, -8):
                    q = np.float32(
                        [[left, 10], [left + 40, 10], [left + 40, 60], [left, 60]]
                    )
                    yield q, 2000, 0.85, 0.1, 0.99

            def classify(self, crops):
                scores = np.zeros((len(crops), 28))
                scores[:, 0] = [0.94, 0.98]
                return scores

        reader = Border()
        results = reader.read(np.full((90, 100, 3), 215, dtype=np.uint8))
        self.assertEqual([t["code"] for t in results], [None, "W1", None])
        self.assertEqual(
            [t["state"] for t in results], ["uncertain", "clear", "truncated"]
        )
        self.assertTrue(all(t["border"] for t in results))

    def test_prediction_is_pixel_only(self):
        path = HERE / "web/example.jpg"
        data = path.read_bytes()
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "renamed.jpg"
            target.write_bytes(data)
            (target.parent / "record.json").write_text("invalid")
            (target.parent / "frames.jsonl").write_text("invalid")
            (target.parent / "plan.json").write_text("invalid")
            a, b = io.StringIO(), io.StringIO()
            run(self.net, path, a)
            run(self.net, target, b)
            self.assertEqual(a.getvalue(), b.getvalue())
            row = json.loads(a.getvalue())
            self.assertEqual(row["size"], [1152, 648])
            self.assertGreaterEqual(sum(bool(o["code"]) for o in row["tiles"]), 15)
            self.assertTrue(any(o["surface"] == "back" for o in row["tiles"]))
            for t in row["tiles"]:
                self.assertEqual(np.shape(t["quad"]), (4, 2))
                self.assertTrue(t["code"] is None or t["code"] in CODES)
                if t["surface"] == "back" or t["state"] != "clear":
                    self.assertIsNone(t["code"])

    def test_video_order_interval_limit(self):
        with tempfile.TemporaryDirectory() as d:
            video = Path(d) / "seq.avi"
            out = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180)
            )
            for i in range(6):
                out.write(np.full((180, 320, 3), i * 15, dtype=np.uint8))
            out.release()
            result = io.StringIO()
            run(self.net, video, result, 2, 2)
            self.assertEqual(
                [json.loads(l)["frame"] for l in result.getvalue().splitlines()], [0, 2]
            )


if __name__ == "__main__":
    unittest.main()

"""V23.2 offline contracts. PyTorch is optional for all data/label tests."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from brain.vision.tiles import train_v23_action as action
from brain.vision.tiles import train_v23_strip as strip

torch = strip.torch


def walls(first, n):
    return [f"{i:064x}" for i in range(first, first + n)]


class WallContracts(unittest.TestCase):
    def setUp(self):
        self.a, self.b = walls(500, 20), walls(600, 20)
        self.split = {
            "train_walls": walls(0, 92),
            "calibration": walls(92, 14),
            "validation": walls(106, 24),
            "training_and_calibration": walls(0, 106),
            "group_a_walls": self.a,
        }

    def test_protected_walls_fail_before_reading_cache_or_video(self):
        strip.check_split(self.split, self.a, self.b)
        for protected in (self.a, self.b):
            for part in strip.PARTS:
                with self.subTest(part=part, wall=protected[0]):
                    split = copy.deepcopy(self.split)
                    split[part][0] = protected[0]
                    split["training_and_calibration"] = (
                        split["train_walls"] + split["calibration"]
                    )
                    with self.assertRaises(ValueError):
                        strip.check_split(split, self.a, self.b)
                    with (
                        patch.object(strip.labels, "read", return_value=split),
                        patch.object(strip, "protected", side_effect=[self.a, self.b]),
                        patch.object(strip.action_spotter, "split_jobs") as jobs,
                        self.assertRaises(ValueError),
                    ):
                        strip.verified_jobs()
                    jobs.assert_not_called()
            with self.assertRaises(ValueError):
                strip.check_split(self.split, self.a, self.b, [protected[0]])

    def test_no_overlap_between_partitions(self):
        for key in (self.split["calibration"][0], self.split["validation"][0]):
            with self.assertRaises(ValueError):
                strip.check_split(self.split, self.a, self.b, [key])
        self.split["validation"][1] = self.split["train_walls"][0]
        with self.assertRaises(ValueError):
            strip.check_split(self.split, self.a, self.b)

    @unittest.skipUnless(strip.SPLIT.exists(), "requires local frozen C jobs")
    def test_live_split_recomputed_from_plans(self):
        split, pool, _ = strip.verified_jobs()
        actual = {strip.labels.wall(job) for job, _ in pool.values()}
        self.assertEqual(len(actual), 130)
        self.assertEqual(actual, set().union(*(split[p] for p in strip.PARTS)))
        for name in ("holdout/games.json.gz", "recent.json.gz"):
            self.assertFalse(actual.intersection(strip.protected(strip.ARCHIVE / name)))


class StripContracts(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(7).integers(
            0, 256, (80, 160, 3), dtype=np.uint8
        )
        q = np.float32([[10, 5], [22, 10], [18, 26], [6, 21]])
        self.quads = np.float32([q + [12 * i, 5 * i] for i in range(8)])

    def test_upright_perspective_and_bounds(self):
        for n in (1, 2, 3, 4, 6, 7, 8):
            x = strip.strip_tensor(self.image, self.quads[:n])
            self.assertEqual(x.shape, (6, 48, 144))
            np.testing.assert_array_equal(x[:3], x[3:])
            self.assertTrue(np.all(x[:, :, n * 36 :] == 112))
        for bad in (
            self.quads[:3] - 20,
            self.quads[:3] + 150,
            self.quads[:3] * 0,
            self.quads[[0, 1, 5]],
            self.quads[:3][::-1],
            self.quads[:3] * np.nan,
        ):
            with self.assertRaises(ValueError):
                strip.strip_tensor(self.image, bad)

    def test_missing_middle_never_infers_a_pong(self):
        x = strip.strip_tensor(self.image, self.quads[:3])
        erased, y = strip.missing_slots(x, [6, 6, 6, 27])
        self.assertEqual(y, [strip.PARTIAL, 6, 27, 6, 27])
        self.assertTrue(np.all(erased[:, :, 36:72] == 112))
        np.testing.assert_array_equal(erased[:, :, 72:], x[:, :, 72:])
        self.assertFalse(np.array_equal(x, erased))
        self.assertEqual(
            strip.augment(erased, np.random.default_rng(1)).shape, strip.SHAPE
        )
        for p, expected in zip(strip.PARTS, (4, 1, 1)):
            self.assertEqual(strip.StripTask.expand({"small": True}, p), expected)

    def test_timing_is_per_event_and_missing_is_a_joint_test(self):
        y = np.array([[2, 6, 6, 6, 27]] * 2 + [[1, 6, 27, 6, 27]])
        row = {"key": "wall", "kind": "PENG", "event": 5, "small": True, "timely": True}
        data = SimpleNamespace(
            y=y,
            rows=[row, row, {**row, "kind": "missing_middle"}],
            audit={"wall": {"left": [5, 6], "small_left": [5]}},
        )
        logits = [np.eye(5)[y[:, 0]], np.eye(28)[y[:, 1:]]]
        m = strip.strip_metrics(logits, data)
        self.assertEqual(m["left_timely"], [1, 2])
        self.assertEqual(m["left_small_timely"], [1, 1])
        self.assertEqual(m["missing_middle_reject"]["rate"], 1.0)
        logits[1][-1, 1, 6] = 2
        self.assertEqual(
            strip.strip_metrics(logits, data)["missing_middle_reject"]["rate"], 0.0
        )


class ActionContracts(unittest.TestCase):
    def test_ink_replacement_cannot_change_any_channel(self):
        tiles = [
            {"quad": [[50, 30], [97, 24], [104, 70], [54, 76]]},
            {"quad": [[-5, 0], [19, 2], [21, 29], [-6, 31]]},
        ]
        rows = [{"tiles": tiles} for _ in range(9)]
        original, changed = [], []
        for i in range(9):
            image = np.zeros((108, 192, 3), np.uint8)
            image[18:65, 120 + i : 159 + i] = (128, 154, 196)
            edit = image.copy()
            for t in tiles:
                cv2.fillConvexPoly(edit, np.int32(t["quad"]), (120, 150, 195))
            cv2.putText(
                edit, str(i), (58, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 250), 3
            )
            original.append(image)
            changed.append(edit)
        a = action.action_tensor(original, rows)
        b = action.action_tensor(changed, rows)
        self.assertEqual(a.shape, (30, 64, 96))
        self.assertEqual(float(np.abs(a.astype(float) - b).max()), 0.0)
        self.assertGreater(int(a[:9].sum()), 0)
        self.assertGreater(int(a[9:17].sum()), 0)
        np.testing.assert_array_equal(a[-4:].sum(0), np.full((64, 96), 255))
        with self.assertRaises(ValueError):
            action.action_tensor(changed[:-1], rows[:-1])

    def test_missed_detection_only_redacts(self):
        im = np.zeros((108, 192, 3), np.uint8)
        row = {"tiles": []}
        q = [[31, 20], [105, 20], [105, 70], [31, 70]]
        edit = im.copy()
        cv2.fillConvexPoly(edit, np.int32(q), (125, 155, 200))
        self.assertTrue(action.frame_masks(edit, row).any())
        self.assertFalse(action.frame_masks(edit, row, [q]).any())

    def test_contacts_preserve_source_and_seat(self):
        contacts = [
            {
                "op": op,
                "source_zone": source,
                "target_zone": target,
                "actor_seat": 3,
                "grab_frame": f - 4,
                "release_frame": f,
            }
            for op, source, target, f in (
                ("DRAW", "wall", "hand", 12),
                ("PLAY", "hand", "river", 21),
                ("PENG", "river", "meld", 30),
                ("PENG", "hand", "meld", 39),
            )
        ]
        targets = action.action_targets(
            {"frames": 52, "contacts": contacts},
            {"config": {"seat": 1}, "events": []},
            False,
        )
        self.assertEqual(targets[13][0], [3, 4, 4, 1, 5])
        self.assertEqual(targets[22][0], [3, 1, 1, 2, 5])
        self.assertEqual(targets[30][0], [3, 2, 2, 3, 4])
        self.assertEqual(targets[39][0], [3, 3, 1, 3, 4])
        self.assertEqual(action.paired_contacts(contacts), {3: (13, 22)})

    def test_counterfactual_pair_counts_abstentions_and_checks_all_heads(self):
        x = np.zeros((6, *action.ActionTask.cache_shape), np.uint8)
        x[3:, 0, 0, 0] = 255
        pair = {"seat": 3, "ends": [17, 26], "indices": [[0, 1, 2], [3, 4, 5]]}
        data = SimpleNamespace(images={"w": x}, audit={"w": {"pairs": [pair]}})
        calibration = {
            "temperatures": dict.fromkeys(action.HEADS[:4], 1.0),
            "threshold": 0.5,
        }

        def outputs(kind):
            src, dst = action.ROUTES[kind]
            return [
                np.eye(n)[[i]] * 12.0
                for n, i in zip((5, 7, 5, 5, 1), (3, kind, src, dst, 0))
            ]

        with patch.object(cv2.dnn, "readNetFromONNX") as reader:
            forward = reader.return_value.forward
            forward.side_effect = [outputs(4)] * 3 + [outputs(1)] * 3
            result = action.ActionTask.counterfactuals("test", data, calibration)
            self.assertEqual(result["followed"], 1)
            self.assertEqual(result["same_input"], 2)
            forward.side_effect = [outputs(4)] * 3 + [outputs(0)] * 3
            result = action.ActionTask.counterfactuals("test", data, calibration)
            self.assertEqual(result["followed"], 0)
            self.assertEqual(result["paired"], 1)
            different = outputs(4)
            different[-1][0, 0] += 1.0
            forward.side_effect = [outputs(4), outputs(4), different]
            with self.assertRaisesRegex(ValueError, "face swap"):
                action.ActionTask.counterfactuals("test", data, calibration)

    def test_calibration_ties_and_hard_negatives(self):
        z = np.linspace(0, 1, 100)
        z[-4:] = 1.0
        threshold = action.rejection_threshold(z, np.ones(100, bool))
        self.assertLess((z >= threshold).mean(), 0.03)
        logits = np.array([[4.0, -1.0], [-1.0, 4.0]])
        self.assertLess(strip.temperature(logits, np.array([0, 1])), 1.0)
        self.assertGreater(strip.temperature(logits, np.array([1, 0])), 1.0)
        x = np.random.default_rng(23).integers(
            0, 256, action.ActionTask.cache_shape, dtype=np.uint8
        )
        returned = action.hard_negative(x, "return")
        np.testing.assert_array_equal(returned[:2], returned[-2:])
        passed = action.hard_negative(x, "pass")
        np.testing.assert_array_equal(passed[::2], x[::2])
        self.assertTrue((passed[1::2] == x[1]).all())


@unittest.skipIf(torch is None, "host PyTorch and ONNX required")
class HostTraining(unittest.TestCase):
    def exercise(self, task, y, expected, parameters):
        torch.manual_seed(23)
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model = task.model().to(device)
        self.assertEqual(sum(p.numel() for p in model.parameters()), parameters)
        data = SimpleNamespace(y=np.int64(y), rows=[{"kind": "test"} for _ in y])
        batch = np.random.default_rng(7).random((len(y), *task.shape), dtype=np.float32)
        out = model(torch.from_numpy(batch).to(device))
        self.assertEqual([tuple(t.shape) for t in out], expected)
        loss = task.criterion(data, device)(
            out, torch.tensor(y, device=device), torch.arange(len(y), device=device)
        )
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all().item())
        torch.optim.AdamW(model.parameters(), lr=0.001).step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.onnx"
            result = strip.export_onnx(model, path, task.heads, batch)
            self.assertLessEqual(path.stat().st_size, 5_000_000)
            self.assertLess(result["max_error"], 5e-4)
            self.assertEqual(set(result["errors"]), set(task.heads))
            json.dumps(result, allow_nan=False)

    def test_strip_forward_backward_and_opencv(self):
        self.exercise(
            strip.StripTask,
            [[2, 3, 3, 3, 27], [1, 6, 27, 6, 27]],
            [(2, 5), (2, 4, 28)],
            522785,
        )

    def test_action_forward_backward_and_opencv(self):
        self.exercise(
            action.ActionTask,
            [action.NONE, [3, 4, 4, 1, 5]],
            [(2, 5), (2, 7), (2, 5), (2, 5), (2, 1)],
            1066519,
        )


if __name__ == "__main__":
    unittest.main()

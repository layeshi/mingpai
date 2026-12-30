import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from soft_faces import CODES, SoftEvidencePool, SoftFaces, TrackFaces, temperature_scale


def two_faces(p):
    v = np.zeros(28)
    v[:2] = p, 1 - p
    return v


def view(n):
    # The same glyph under progressively different exposures.
    im = np.full((32, 32, 3), 64 + 20 * n, np.uint8)
    im[5:23, 10:13] -= 50
    return im


class SoftFacesTests(unittest.TestCase):
    def test_temperature_includes_reject(self):
        x = np.arange(28) / 378
        for temp in (0.25, 1, 1.5, 100):
            p = temperature_scale([x, x[::-1]], temp)
            np.testing.assert_allclose(p.sum(axis=1), 1)
            self.assertTrue((p >= 0).all())
            self.assertEqual(p[0, 0], 0.0)
            self.assertEqual(p[0].argmax(), 27)
        np.testing.assert_allclose(temperature_scale(x), x)
        self.assertLess(temperature_scale(x, 2)[27], x[27])
        for bad in (np.ones(27), np.zeros(28), -x, [np.nan] * 28):
            with self.assertRaises(ValueError):
                temperature_scale(bad)
        for temp in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                temperature_scale(x, temp)

    def test_twenty_static_wrong_frames_cannot_create_certainty(self):
        pool = SoftEvidencePool()
        first = pool.add(two_faces(0.21), view(1), frame=0)
        for n in range(1, 20):
            vote = pool.add(two_faces(0.21), view(1).copy(), frame=n)
            np.testing.assert_array_equal(vote.probabilities, first.probabilities)
            self.assertIsNone(vote.code)
        self.assertEqual(vote.distinct, 1)
        for im in (view(1) + 1, np.rot90(view(1)), view(1) - 2):
            self.assertEqual(pool.add(two_faces(0.21), im).distinct, 1)

    def test_independent_weak_reads_converge_and_are_bounded(self):
        pool = SoftEvidencePool()
        for n in range(8):
            vote = pool.add(two_faces(0.65), view(n), frame=n)
        self.assertEqual(vote.code, "W1")
        self.assertGreater(vote.confidence, 0.95)
        self.assertLessEqual(vote.weight, 5.5)
        self.assertEqual(pool.add(two_faces(0.65), view(1), frame=9).weight, vote.weight)

    def test_disagreement_veto_including_reject(self):
        pool = SoftEvidencePool()
        for n in range(6):
            result = pool.add(two_faces(0.99 if n % 2 else 0.01), view(n))
        self.assertTrue(result.conflict)
        self.assertIsNone(result.code)
        pool = SoftEvidencePool()
        for n in range(5):
            result = pool.add(np.eye(28)[-1], view(n))
        self.assertIsNone(result.code)
        self.assertEqual(result.probabilities.argmax(), 27)

    def test_real_frozen_reader_arbitrary_sizes_and_quality(self):
        model = SoftFaces(temperature=1.5, top_k=4)
        self.addCleanup(model.close)
        sample = model.read(view(1)[3:, :24])
        self.assertEqual(set(sample.faces), set(CODES))
        self.assertAlmostEqual(sum(sample.faces.values()) + sample.reject, 1.0)
        self.assertEqual(len(sample.top_k), 4)
        self.assertLessEqual(sample.entropy, np.log2(28))
        self.assertGreater(sample.entropy, 0)
        self.assertLess(model.read(view(1), area=64).quality, sample.quality)
        self.assertEqual(model.read(np.zeros((22, 33), np.uint8)).quality, 0)
        np.testing.assert_allclose(sample.probabilities, temperature_scale(sample.raw, 1.5))

    def test_same_timestamp_and_track_break(self):
        pool = SoftEvidencePool()
        pool.add(two_faces(0.99), view(0), frame=1)
        self.assertEqual(pool.add(two_faces(0.99), view(2), frame=1).distinct, 1)

        class Fixed:
            def classify(self, crops):
                return [two_faces(0.95)] * len(crops)

        tracks = TrackFaces(SoftFaces(reader=Fixed()))
        t = {
            "id": 1,
            "zone": "hand",
            "seat": 0,
            "surface": "face",
            "border": False,
            "state": "uncertain",
            "quad": [[0, 0], [31, 0], [31, 31], [0, 31]],
        }
        for n, segment, count in [(0, 1, 1), (1, 1, 2), (2, 2, 1), (5, 2, 1)]:
            row = {"frame": n, "segment": segment, "t_ms": 200 * n, "changes": [], "tiles": [t]}
            self.assertEqual(tracks.step(row, view(n))[1][1].distinct, count)


if __name__ == "__main__":
    unittest.main()

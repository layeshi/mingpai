"""V22.5 local evidence. No dependency on the full-game audit outputs."""

import unittest

import cv2
import numpy as np

from brain.vision.tiles import table_witness as tw


def quad(x, y):
    return np.float32(
        [[x - 12, y - 14], [x + 12, y - 14], [x + 12, y + 14], [x - 12, y + 14]]
    )


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.tracker = tw.TablePlaneTracker()
        self.a = np.float64(
            [(x, y) for x in range(50, 350, 55) for y in (65, 125, 185, 245)]
        )
        self.H = np.array(
            [[1.05, 0.04, 36], [-0.08, 1.0, -22], [0.00025, -0.00015, 1.0]]
        )
        self.b = tw.project(self.H, self.a)

    def test_turn_shortened_wall_and_moving_outliers(self):
        b = self.b.copy()
        b[3:6] += (35, 30)
        # The shortened end and the test point are absent from the fit.
        reg = self.tracker.fit(self.a[:-4], b[:-4], 24)
        self.assertTrue(reg.registration_valid)
        np.testing.assert_allclose(
            tw.project(reg.H, self.a[-4:]), self.b[-4:], atol=0.5
        )

    def test_drift_collinear_and_violent_turn(self):
        for a, b in (
            (self.a, self.b + np.random.default_rng(3).normal(0, 25, self.a.shape)),
            (self.a[::4], self.b[::4]),
            (self.a, self.a * 5),
            (self.a, self.a + 2000),
        ):
            self.assertFalse(self.tracker.fit(a, b, 24).registration_valid)

    def test_textureless_and_repetition(self):
        for image in (
            np.full((300, 400, 3), (90, 115, 35), np.uint8),
            np.tile(
                np.kron(np.eye(2, dtype=np.uint8), np.ones((10, 10), np.uint8)) * 80,
                (15, 20),
            )[:, :, None]
            * np.ones(3, np.uint8),
        ):
            a, b = [
                tw.observe({"frame": f, "t_ms": f * 200, "tiles": []}, image)
                for f in (1, 2)
            ]
            self.assertFalse(
                self.tracker.register(a, b, "background").registration_valid
            )

    def test_nonplanar_and_inferred_anchors_excluded(self):
        tile = {
            "id": 3,
            "zone": "river",
            "state": "clear",
            "surface": "face",
            "code": "T4",
            "confidence": 1,
            "seat": 1,
            "zone_score": 1,
            "seen": 8,
            "score": 0.95,
            "quad": quad(80, 90),
        }
        image = np.full((300, 400, 3), 210, np.uint8)
        for change in [
            {"zone": "hand"},
            {"zone": "moving"},
            {"state": "moving"},
            {"inferred_link": True},
            {"border": True},
            {"surface": "back"},
        ]:
            a = tw.observe({"frame": 1, "t_ms": 200, "tiles": [tile | change]}, image)
            self.assertFalse(a.anchors)


class OccupancyTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((240, 320, 3), (82, 112, 36), np.uint8)
        self.q = quad(150, 120)
        self.w = tw.SlotOccupancyWitness()
        self.reg = tw.Registration(np.eye(3), 9, 0.04, "affine")

    def state(self):
        return self.w.check(self.im, self.q, self.reg)["state"]

    def test_positive_felt_and_fail_closed(self):
        self.assertEqual(self.state(), "clear_empty")
        self.assertEqual(
            self.w.check(self.im, self.q, tw.Registration())["state"], "unknown"
        )
        self.assertEqual(
            self.w.check(self.im, self.q + 500, self.reg)["state"], "unknown"
        )
        self.assertEqual(
            self.w.check(self.im, self.q - [145, 0], self.reg)["state"], "occluded"
        )
        self.im.fill(255)
        self.assertEqual(self.state(), "unknown")
        self.im.fill(17)
        self.assertEqual(self.state(), "unknown")

    def test_hand_sleeve_and_moving_neighbour(self):
        for color in ((105, 153, 212), (55, 36, 27), (117, 62, 42)):
            self.im[100:155, 146:175] = color
            self.assertEqual(self.state(), "occluded")
        self.im[:] = (82, 112, 36)
        self.im[112:145, 160:181] = (90, 142, 205)
        self.assertNotEqual(self.state(), "clear_empty")

    def test_dropout_replacement_back_and_turn(self):
        # No boxes in any frame. A different face and then a blue back.
        for color in ((193, 215, 224), (180, 195, 200), (99, 52, 16), (53, 91, 16)):
            cv2.fillConvexPoly(self.im, self.q.astype("int32"), color)
            cv2.circle(self.im, (153, 122), 3, (23, 45, 70), -1)
            for _ in range(5):
                self.assertEqual(self.state(), "occupied")
        self.reg.H[:2, 2] = (48, -20)
        moved = cv2.warpPerspective(self.im, self.reg.H, (320, 240))
        self.assertEqual(self.w.check(moved, self.q, self.reg)["state"], "occupied")


def tile(i, x, y, zone="river"):
    return {
        "id": i,
        "zone": zone,
        "seen": 5,
        "state": "clear",
        "surface": "face" if zone == "river" else "back",
        "score": 0.94,
        "zone_score": 0.98,
        "code": "B2" if zone == "river" else None,
        "confidence": 0.99,
        "seat": 1,
        "quad": quad(x, y),
    }


def synthetic(frame, dx=0, wall=False):
    im = np.full((320, 460, 3), (82, 112, 36), np.uint8)
    zone = "wall" if wall else "river"
    tiles = [
        tile(i, x + dx, y, zone)
        for i, (x, y) in enumerate(
            (x, y) for y in (60, 140, 240) for x in (70, 140, 210, 280, 350)
        )
    ]
    for t in tiles:
        cv2.fillConvexPoly(
            im, t["quad"].astype("int32"), (115, 60, 25) if wall else (204, 209, 215)
        )
    return {"frame": frame, "t_ms": frame * 200, "tiles": tiles}, im


class LocalTests(unittest.TestCase):
    def test_holdout_is_not_in_fit(self):
        a = tw.observe(*synthetic(1))
        b = tw.observe(*synthetic(6, 20))
        before = tw.benchmark(a, b, tw.TablePlaneTracker())["faces"]
        self.assertLess(max(before["errors"]), 0.01)
        b.anchors[1].p[0] += 18
        after = tw.benchmark(a, b, tw.TablePlaneTracker())["faces"]
        self.assertGreater(max(after["errors"]), 0.65)
        self.assertLess(min(after["errors"]), 0.01)

    def test_wall_shortens_and_one_dimensional_wall_fails(self):
        a = tw.observe(*synthetic(1, 0, True))
        row, im = synthetic(2, 22, True)
        row["tiles"] = row["tiles"][:-3]
        reg = tw.TablePlaneTracker().register(a, tw.observe(row, im), "background")
        self.assertTrue(reg.registration_valid)
        np.testing.assert_allclose(
            tw.project(reg.H, [[177, 130]]), [[199, 130]], atol=0.01
        )
        row["tiles"] = row["tiles"][:5]
        self.assertFalse(
            tw.TablePlaneTracker()
            .register(a, tw.observe(row, im), "background")
            .registration_valid
        )

    def test_no_box_with_turn_then_real_empty(self):
        data = [synthetic(0)]
        for f in range(1, 5):
            row, im = synthetic(f, 12 * f)
            t = row["tiles"].pop(7)
            if f == 4:
                cv2.fillConvexPoly(im, t["quad"].astype("int32"), (82, 112, 36))
            data.append((row, im))
        seq = list(tw.replay(data))
        for sec in tw.WINDOWS:
            states = [
                next(a["state"] for a in x["windows"][sec] if a["ref"] == 7)
                for x in seq[1:]
            ]
            self.assertEqual(states, ["occupied"] * 3 + ["clear_empty"])

    def test_time_segment_and_window_boundaries(self):
        origin = tw.observe(*synthetic(0))
        for f in (14, 15, 30, 60):
            row, im = synthetic(f)
            now = tw.observe(row, im)
            for sec in tw.WINDOWS:
                r = tw.reconstruct([origin], now, im, sec, tw.TablePlaneTracker())
                self.assertEqual(bool(r), f < sec * 5)
            with self.assertRaises(ValueError):
                tw.reconstruct([now], origin, im, 12, tw.TablePlaneTracker())
        for change in ({"segment": 2}, {"reset": True}, {"t_ms": 850}):
            row, im = synthetic(1)
            outputs = list(tw.replay([synthetic(0), (row | change, im)]))
            self.assertEqual(outputs[-1]["windows"][12], [])

    def test_no_read_ahead_and_no_memory_or_changes(self):
        def gated():
            yield synthetic(0)
            raise AssertionError("consumed a future frame")

        self.assertEqual(next(tw.replay(gated()))["frame"], 0)
        seq = [synthetic(f) for f in range(5)]
        for row, im in seq:
            row.update(memory=object(), changes=object(), groups=object())
        out = list(tw.replay(seq))
        for f in range(3):
            r, i = synthetic(f)
            seq[f] = (r, i)
        seq[3:] = [synthetic(3, 70)]
        other = list(tw.replay(seq))
        for a, b in zip(out[:3], other[:3]):
            self.assertEqual(semantic(a), semantic(b))

    def test_repeated_frame_ids_do_not_create_positions(self):
        pairs = [synthetic(f) for f in range(4)]
        for f, (row, _) in enumerate(pairs):
            row["tiles"][7]["id"] = 100 + f
        last = list(tw.replay(pairs))[-1]
        cells = last["maps"][3]
        self.assertEqual(len(cells), 15)
        self.assertEqual(len(next(c for c in cells if 103 in c["ids"])["origins"]), 3)


def semantic(row):
    return {k: v for k, v in row.items() if k not in ("ms", "cost")}


CLIPS = {
    3570908: ("rounds", "9151bb4db6154a07"),
    3740192: ("stress", "b4c91e06433c472d"),
    3690766: ("repeat", "9bde58a2d21449db"),
    3771407: ("stress", "99bb84363f694066"),
    3730543: ("stress", "e96f335dfc7e4e1a"),
    3020534: ("repeat", "2c4dfe9ad6b6428f"),
}


def real(seed, start, end):
    group, clip = CLIPS[seed]
    base = tw.OLD if seed == 3020534 else tw.NEW
    movie = base / group / clip / "video.mp4"
    tracks = (
        base
        / "sealed"
        / clip
        / ("v19.tracks.gz" if base == tw.OLD else "candidate.tracks.gz")
    )
    if not (movie.exists() and tracks.exists()):
        raise unittest.SkipTest("missing local footage or sealed observations " + clip)
    return tw.stream(movie, tracks, end, start)


def answers(r, i, sec=3):
    return [a for a in r["windows"][sec] if a["ref"] == i and a["zone"] == "river"]


class RealPrefixTests(unittest.TestCase):
    def test_3570908_first_felt_and_prefix(self):
        pairs = list(real(3570908, 374, 389))
        full = list(tw.replay(pairs))
        prefix = list(tw.replay(real(3570908, 374, 383)))
        self.assertEqual(
            [semantic(x) for x in prefix], [semantic(x) for x in full[:10]]
        )
        for sec in tw.WINDOWS:
            empty = [
                a
                for x in full
                for a in answers(x, 474, sec)
                if a["state"] == "clear_empty"
            ]
            self.assertTrue(empty)
            self.assertEqual((empty[0]["origin"], empty[0]["frame"]), (380, 383))
            self.assertNotIn("seat", empty[0])
            self.assertGreater(empty[0]["felt"], 0.85)
            self.assertFalse(any(r["leads"][sec] for r in prefix))
            first_lead = next(
                z for r in full for z in r["leads"][sec] if z["ref"] == 474
            )
            self.assertEqual(first_lead["frame"], 387)
            self.assertEqual(first_lead["spots"][0]["seat"], 0)
        alternate = list(tw.replay(pairs[:10] + [synthetic(384)]))
        self.assertEqual(semantic(prefix[-1]), semantic(alternate[9]))

    def test_3570908_fourth_separate_from_source(self):
        rows = list(tw.replay(real(3570908, 530, 544)))
        group = next(
            m
            for r in rows
            for m in r["melds"]
            if m["code"] == "W4" and len(m["positions"]) == 4 and m["regular"]
        )
        self.assertEqual(group["frame"], 542)
        self.assertEqual(
            {i for c in group["positions"] for i in c["ids"]}, {546, 547, 544, 653}
        )
        self.assertEqual(
            sum(c["code"] == "W4" and c["zone"] == "meld" for c in rows[-2]["maps"][3]),
            4,
        )

    def test_3740192_and_3020534_keep_the_other(self):
        for seed, taken, kept, first in [
            (3740192, 233, 241, 248),
            (3740192, 312, 282, 358),
            (3020534, 301, 275, 247),
        ]:
            with self.subTest(seed=seed, taken=taken):
                rows = list(tw.replay(real(seed, first - 9, first + 14)))
                for sec in tw.WINDOWS:
                    empty = [
                        r["frame"]
                        for r in rows
                        for a in answers(r, taken, sec)
                        if a["state"] == "clear_empty"
                    ]
                    self.assertEqual(empty[0], first)
                    still = [a for r in rows for a in answers(r, kept, sec)]
                    self.assertFalse(any(a["state"] == "clear_empty" for a in still))
                    self.assertTrue(
                        any(
                            a["state"] == "occupied" and a["frame"] == first
                            for a in still
                        )
                    )

    def test_3690766_challenge_is_not_permission(self):
        rows = list(tw.replay(real(3690766, 409, 425)))
        p = next(p for r in rows for p in r["challenges"] if p["id"] == 618)
        self.assertEqual((p["frame"], p["seat"]), (422, 2))
        play = {"id": 618, "code": "T1", "seat": 0, "frame": 416, "segment": 1}
        proposal = tw.proposal(p, play)
        self.assertEqual(proposal["target_key"], "play-618")
        self.assertFalse(proposal["basis"]["verified"])
        for change in ({"frame": 423}, {"segment": 2}, {"seat": 1}, {"id": 619}):
            self.assertIsNone(tw.proposal(p, play | change))

    def test_3771407_no_fifth_position(self):
        for f in (547, 644, 711):
            row = list(tw.replay(real(3771407, f - 6, f)))[-1]
            m = next(m for m in row["melds"] if m["code"] == "B6")
            self.assertTrue(m["regular"])
            self.assertEqual(len(m["positions"]), 4)
            self.assertLessEqual(sum(c["code"] == "B6" for c in row["maps"][3]), 4)

    def test_3771407_source_and_renumbering(self):
        rows = list(tw.replay(real(3771407, 421, 435)))
        self.assertEqual(
            next(
                a["frame"]
                for r in rows
                for a in answers(r, 450)
                if a["state"] == "clear_empty"
            ),
            428,
        )
        rows = list(tw.replay(real(3771407, 705, 766)))
        later = [
            m
            for r in rows
            if r["frame"] >= 712
            for m in r["melds"]
            if m["code"] == "B6" and m["seat"] == 3
        ]
        self.assertEqual(max(len(m["positions"]) for m in later), 4)
        self.assertFalse(any(620 in p["ids"] for m in later for p in m["positions"]))

    def test_gap_and_flying_face(self):
        rows = list(tw.replay(real(3730543, 621, 655)))
        self.assertEqual(next(r["frame"] for r in rows if 2 in r["flip"]), 634)
        self.assertFalse(any(r["landings"] for r in rows if 628 <= r["frame"] < 653))
        self.assertEqual(rows[-1]["landings"][0]["code"], "B2")
        rows = list(tw.replay(real(3570908, 76, 93)))
        self.assertFalse(
            any(a["state"] == "clear_empty" for r in rows for a in answers(r, 18))
        )


if __name__ == "__main__":
    unittest.main()

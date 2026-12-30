"""V23.1 exercises the original frames, never a previously scored audit file."""

import unittest
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from brain.vision.tiles import continuity_witness as cw


def issued(witness):
    return [x["revision"] for x in witness.results if "revision" in x]


def replay_window(witness, frames, change=None):
    for row, image, ledger in frames:
        if change:
            row, image, ledger = change(row, image, ledger)
        witness.step(row, image, ledger)
    return witness


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.a = {"frame": 12, "seat": 1, "codes": ["W1"]}
        self.b = {"frame": 38, "seat": 2, "codes": ["W2"]}
        self.book = {
            "active": [0, 1, 2, 3],
            "actions": [],
            "gaps": [{"start": 12, "frame": 38, "reason": "弃牌间隔较长，核对是否漏记吃碰杠"}],
        }

    def test_active_rotation_and_warning(self):
        self.assertIsNone(cw.check_order(self.a, self.b, self.book))
        for seat in (0, 1, 3):
            self.assertEqual("rotation", cw.check_order(self.a, dict(self.b, seat=seat), self.book))
        self.assertIsNone(
            cw.check_order(self.a, dict(self.b, seat=3), dict(self.book, active=[0, 1, 3]))
        )
        self.assertEqual(
            "no_interval_warning", cw.check_order(self.a, self.b, dict(self.book, gaps=[]))
        )

    def test_pending_upgrade(self):
        self.book["actions"].append({"type": "change", "frame": 13, "pending": "来源待核对"})
        self.assertEqual("set_or_kong", cw.check_order(self.a, self.b, self.book))


class Recordings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        manifest = cw.table.ROOT / "build/v22/01-baseline/baseline.json"
        if not manifest.is_file():
            raise unittest.SkipTest("requires local sealed recordings")
        # Fixture identity only. No plan, grade, or expected play in the stream.
        names = {
            g["clip"]: int(g["seed"]) for g in cw.decode.audit.read(manifest)["by_wall"].values()
        }
        cls.sources = {names[s[0].parent.name]: s for _, s, _, _ in cw.recordings()}
        cls.slow = list(cls.window(3530600, 273, 311))

    @classmethod
    def window(cls, seed, start, stop):
        src = cls.sources[seed]
        if not all(Path(p).is_file() for p in src[:2]):
            raise unittest.SkipTest(f"local recording unavailable: {seed}")
        for triple in cw.snapshots(cw.decode.pictures(src, stop)):
            if triple[0]["frame"] >= start:
                yield triple

    def test_sichuan_openings(self):
        for seed, start, end, code in ((3570908, 139, 197, "B6"), (2950102, 134, 190, "W9")):
            with self.subTest(seed=seed):
                witness = replay_window(cw.OpeningWitness(), self.window(seed, 0, end + 4))
                (rev,) = issued(witness)
                self.assertEqual("opening_verified", rev["kind"])
                self.assertEqual(start, rev["payload"]["segment_start"])
                self.assertEqual(code, rev["payload"]["first"]["code"])
                self.assertEqual(end, rev["occurred_frame"])
                self.assertGreaterEqual(rev["evidence_frame"], end)
                evidence = rev["basis"]
                frames = evidence["frames"]
                self.assertEqual(frames, list(range(frames[0], frames[0] + 3)))
                self.assertGreaterEqual(frames[0], start)
                self.assertLess(frames[-1], evidence["first_sighting"])
                for sample in evidence["empty_table"]:
                    self.assertEqual((0, 0), (sample["river"], sample["meld"]))
                    self.assertGreaterEqual(sample["wall_count"], 20)
                    self.assertTrue(cw.clean(sample))

    def test_mid_recording_with_empty_book(self):
        window = self.window(3570908, 251, 295)
        r, image, _ = next(window)
        self.assertTrue(any(t["zone"] == "river" for t in r["tiles"]))
        w = cw.OpeningWitness()
        w.step(
            dict(r, reset=True, memory=dict(r["memory"], items=[], packs=[], updates=[])),
            image,
            {"actions": []},
        )
        self.assertEqual("rejected", w.results[0]["status"])
        replay_window(w, window)
        self.assertFalse(issued(w))

    def test_occluded_felt_no_wall_no_first_play(self):
        window = list(self.window(2950102, 134, 193))

        def damaged(r, im, ledger):
            if r["frame"] < 187:
                im = im.copy()
                im[:, im.shape[1] // 4 : 3 * im.shape[1] // 4] = 0
            return r, im, ledger

        def no_wall(r, im, ledger):
            return dict(r, tiles=[t for t in r["tiles"] if t["zone"] != "wall"]), im, ledger

        for change in (damaged, no_wall):
            self.assertFalse(issued(replay_window(cw.OpeningWitness(), window, change)))
        self.assertFalse(issued(replay_window(cw.OpeningWitness(), window[:-4])))

    def test_preexisting_meld_and_residual_block(self):
        window = list(self.window(3570908, 139, 198))
        row, image, book = window[0]
        first = dict(row, memory=dict(row["memory"], packs=[{"seat": 3}]))
        w = replay_window(cw.OpeningWitness(), [(first, image, book)] + window[1:])
        self.assertFalse(issued(w))
        im = window[31][1].copy()
        check = cw.center(im)
        self.assertTrue(cw.clean(check))
        x, y, _, major = check["hub"]
        x, y = round(x + 0.8 * major), round(y)
        im[y - 10 : y + 10, x - 13 : x + 13] = 230
        self.assertFalse(cw.clean(cw.center(im)))

    def test_slow_gap_3530600(self):
        probe = replay_window(cw.SlowGapWitness(), self.slow)
        (rev,) = issued(probe)
        self.assertEqual("gap_continuity_resolved", rev["kind"])
        self.assertEqual((273, 299), (rev["payload"]["start"], rev["payload"]["end"]))
        self.assertGreater(rev["evidence_frame"], 299)
        basis = rev["basis"]
        self.assertEqual(0, basis["clear_empty"])
        self.assertEqual([2, 1, 1, 1], basis["river_before"])
        self.assertEqual([2, 2, 1, 1], basis["river_after"])
        self.assertEqual("occupied", basis["slot_states"][rev["evidence_frame"]])
        self.assertEqual(12, len(basis["near_strip"]["seams"]))
        self.assertEqual(4, len(basis["standing"]))
        self.assertEqual("clear_empty", basis["landing_previously_empty"]["state"])
        for phase in basis["empty_meld_areas"]:
            self.assertEqual(set(range(4)), set(phase))
            self.assertTrue(all(e["felt"] >= 0.90 for e in phase.values()))

    def test_real_missing_actions(self):
        for seed, start, end in (
            (1740862, 258, 288),
            (3580771, 146, 195),
            (3641039, 198, 229),
            (3670159, 579, 625),
            (3680715, 299, 326),
        ):
            with self.subTest(seed=seed):
                w = replay_window(cw.SlowGapWitness(), self.window(seed, start, end + 15))
                (case,) = [
                    x for x in w.results if x["a"]["frame"] == start and x["b"]["frame"] == end
                ]
                self.assertTrue(case["warning"])
                self.assertEqual("rejected", case["status"])
                self.assertNotIn("revision", case)
                if seed == 1740862:
                    self.assertEqual("W1", case["a"]["code"])
                    self.assertEqual("clear_empty", case["reason"])

    def test_clear_empty_even_if_detector_still_reports_tile(self):
        def remove(row, image, ledger):
            if row["frame"] == 275:
                tile = next(t for t in row["tiles"] if t["zone"] == "river" and t["code"] == "W6")
                x, y = np.rint(np.mean(tile["quad"], 0)).astype(int)
                image = image.copy()
                hsv = np.uint8([[cw.table.felt_palette(image)]])
                image[y - 25 : y + 25, x - 25 : x + 25] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
            return row, image, ledger

        w = replay_window(cw.SlowGapWitness(), self.slow, remove)
        self.assertEqual("clear_empty", w.results[0]["reason"])
        self.assertFalse(issued(w))

    def test_hidden_areas_transfer_and_unrecorded_public_tiles(self):
        for fault in (
            "lost_table",
            "lost_rack",
            "covered_meld",
            "transfer",
            "river_to_meld",
            "meld",
            "river",
            "flip",
            "pack_upgraded",
            "held_departure",
        ):

            def inject(row, image, book, fault=fault):
                f = row["frame"]
                if fault == "lost_table" and 276 <= f <= 288:
                    image = np.zeros_like(image)
                if fault == "lost_rack" and f >= 299:
                    image = image.copy()
                    image[-65:] = 0
                if fault == "covered_meld" and f >= 299:
                    image = image.copy()
                    image[:, 845:] = 0
                if f == 280:
                    row = deepcopy(row)
                    if fault == "transfer":
                        row["changes"].append({"kind": fault, "previous": "hand", "zone": "meld"})
                    elif fault in ("river_to_meld", "held_departure", "pack_upgraded"):
                        row["memory"]["updates"].append({"kind": fault})
                    elif fault in ("river", "meld"):
                        t = next(t for t in row["tiles"] if t["zone"] == "river")
                        row["tiles"].append(dict(t, zone=fault, id=90001))
                    elif fault == "flip":
                        for t in row["tiles"]:
                            if t["zone"] == "hand" and t["seat"] == 1:
                                t["surface"] = "face"
                return row, image, book

            with self.subTest(fault=fault):
                self.assertFalse(issued(replay_window(cw.SlowGapWitness(), self.slow, inject)))

    def test_thresholds_and_unwarned_pair(self):
        for duration, warned in ((5000, True), (12001, True), (5200, False)):

            def retime(row, image, book, duration=duration, warned=warned):
                if row["frame"] >= 299:
                    book = deepcopy(book)
                    if not warned:
                        book["gaps"].clear()
                    book["actions"][-1]["ms"] = book["actions"][-2]["ms"] + duration
                    row = dict(row, t_ms=row["t_ms"] + max(0, duration - 5200))
                return row, image, book

            self.assertFalse(issued(replay_window(cw.SlowGapWitness(), self.slow, retime)))

    def test_prefix_invariance_and_reset(self):
        for cls, frames in (
            (cw.SlowGapWitness, self.slow),
            (cw.OpeningWitness, list(self.window(2950102, 134, 196))),
        ):
            full = issued(replay_window(cls(), frames))
            self.assertEqual(1, len(full))
            for cut in (
                full[0]["occurred_frame"] - 1,
                full[0]["evidence_frame"] - 1,
                full[0]["evidence_frame"],
            ):
                short = [t for t in frames if t[0]["frame"] <= cut]
                self.assertEqual(
                    [e for e in full if e["evidence_frame"] <= cut],
                    issued(replay_window(cls(), short)),
                )
        self.assertFalse(issued(replay_window(cw.SlowGapWitness(), self.slow[:9] + self.slow[10:])))
        row, image, ledger = self.slow[0]
        with self.assertRaises(ValueError):
            cw.SlowGapWitness().step(row, image, dict(ledger, frame=row["frame"] + 1))


if __name__ == "__main__":
    unittest.main()

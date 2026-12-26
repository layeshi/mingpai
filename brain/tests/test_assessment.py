"""Known-error injections against the offline scoring and observation boundary."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1] / "vision/tiles"
sys.path.insert(0, str(HERE))
import blind
from assessment import combine, validate_pair
from discards import score_discards
from ledger import Ledger, validate_row
from round_metrics import Cases, Vision, bag, checkpoints, claim, score_state, side
from tracking import snapshot

Q = [[40, 60], [65, 60], [65, 80], [40, 80]]


def ref(time=1, seat=0, code="B2", seen=3, partial=4):
    return {"time": time, "seat": seat, "code": code, "seen": seen, "partial": partial}


def event(i, time, seat=0, code="B2"):
    return {
        "t_ms": time * 1000,
        "seat": seat,
        "code": code,
        "id": i,
        "segment": 1,
        "kind": "discard",
    }


def tile(i=22, zone="river", seat=0, code="B2"):
    return {
        "quad": Q,
        "id": i,
        "zone": zone,
        "seat": seat,
        "code": code,
        "surface": "face",
        "state": "clear",
    }


def row(i, *tiles):
    return {
        "frame": i,
        "t_ms": i * 200,
        "tiles": list(tiles),
        "groups": snapshot(tiles),
        "changes": [],
        "segment": 1,
        "reset": False,
        "size": [1024, 576],
    }


def label(**overrides):
    return dict(
        {
            "id": 0,
            "seat": 0,
            "zone": "river",
            "code": "B2",
            "surface": "face",
            "quad_px": Q,
            "visible": 80,
            "in_frame": 80,
        },
        **overrides,
    )


class Discards(unittest.TestCase):
    def test_inject_each_failure(self):
        refs = [ref(i * 4) for i in range(1, 10)]
        events = [
            event(1, 4),
            event(1, 4.1),
            event(2, 8, code="T4"),
            event(3, 12, seat=2),
            event(4, 16, code=None),
            event(5, 20, seat=3, code="W5"),
            event(7, 28),
            event(6, 24),
            event(8, 32),
            event(10, 47),
        ]
        counts, _ = score_discards(refs, events)
        self.assertEqual(counts["visible_correct"], 4)
        for key in (
            "duplicate",
            "visible_wrong_seat",
            "visible_wrong_code",
            "visible_wrong_both",
            "visible_unknown",
            "visible_missed",
            "out_of_order",
            "extra",
        ):
            self.assertEqual(counts[key], 1, key)

    def test_order_without_witness_is_not_recovered(self):
        refs = [
            ref(seen=0, partial=0),
            ref(4, seen=1),
            ref(7, seen=0, partial=0),
            ref(10),
        ]
        c, _ = score_discards(refs, [event(1, 1), event(2, 4)])
        self.assertEqual((c["unseen"], c["review"], c["visible"]), (2, 1, 1))
        self.assertEqual(c["unverified_reports"], 2)
        self.assertEqual(c["visible_correct"], 0)
        self.assertEqual(c["visible_missed"], 1)
        self.assertEqual(c["unseen_unreported"], 1)

    def test_duplicate_cannot_substitute_second_throw(self):
        c, _ = score_discards([ref(1), ref(5)], [event(1, 1), event(1, 5)])
        self.assertEqual(
            (c["visible_correct"], c["duplicate"], c["visible_missed"]), (1, 1, 1)
        )

    def test_same_code_different_people_assignment_and_boundary(self):
        c, _ = score_discards([ref(1, 3), ref(2, 0)], [event(1, 2, 3), event(2, 1, 0)])
        self.assertEqual(c["visible_correct"], 2)
        self.assertEqual(c["out_of_order"], 0)
        self.assertEqual(
            score_discards([ref(1)], [event(1, 2.5)])[0]["visible_correct"], 1
        )
        self.assertEqual(score_discards([ref(1)], [event(1, 2.501)])[0]["extra"], 1)
        self.assertEqual(score_discards([], [event(1, 1)])[0]["extra"], 1)
        self.assertEqual(score_discards([ref()], [])[0]["visible_missed"], 1)
        self.assertEqual(score_discards([], [])[0]["total"], 0)


class Replay(unittest.TestCase):
    def test_repeated_observations_and_claim(self):
        m = Ledger()
        for i in range(10):
            items = m.step(row(i, tile(1), tile(2, seat=3), tile(3, "hand", 2)))
        self.assertEqual(len(items), 2)
        self.assertEqual(bag(items)["river", 3, "B2"], 1)
        for i in (10, 11):
            items = m.step(
                row(i, tile(1, "meld", 2), tile(4, "meld", 2), tile(5, "meld", 2))
            )
        tally = bag(items)
        self.assertEqual(tally["meld", 2, "B2"], 3)
        self.assertEqual(tally["river", 0, "B2"], 0)
        self.assertEqual(tally["river", 3, "B2"], 1)
        self.assertEqual(len(m.step(row(12))), 4)
        self.assertEqual(m.step(row(30)), [])

    def test_reset_and_incomplete_observation(self):
        m = Ledger()
        self.assertFalse(m.step(row(0, tile())))
        self.assertTrue(m.step(row(1, tile())))
        self.assertFalse(m.step(dict(row(2, tile()), reset=True, segment=2)))
        self.assertFalse(m.step(row(3, dict(tile(), surface="back"))))

    def test_source_unknown_even_when_meld_restored(self):
        truth = [label(id=i, zone="meld", seat=1) for i in range(3)]
        event = {"seat": 3, "source": 2, "tiles": [0, 1, 2], "action": "PENG"}
        expected = bag(truth)
        result = claim(event, 2, truth, expected, expected, {})
        self.assertTrue(result["meld_complete"])
        self.assertFalse(result["identity_linked"])
        self.assertFalse(result["source_observed"])
        observed = bag([*truth, tile(1)])
        known = {(0, "river"): ((1, 17), 12), (0, "meld"): ((1, 17), 21)}
        result = claim(event, 2, truth, expected, observed, known)
        self.assertTrue(result["identity_linked"])
        self.assertEqual(result["extra_in_river"], 1)
        counts = score_state(expected, observed)
        self.assertEqual((counts["public_exact"], counts["public_excess"]), (0, 1))
        self.assertEqual([side(i, 2) for i in range(-1, 4)], [None, 2, 3, 0, 1])

    def test_no_empty_state_bonus_or_future_frame(self):
        counts = score_state(bag([]), bag([]))
        self.assertFalse(counts["public_points"])
        a = {"action": "PLAY", "time": 0.5, "end": 1.04}
        b = {"action": "PENG", "time": 1.6, "end": 4.2}
        self.assertEqual(checkpoints([a, b], 5, 16), {7: a})


class Frames(unittest.TestCase):
    def test_occlusion_exit_and_id_switch(self):
        vision = Vision(Cases())
        for i, (q, p) in enumerate(
            [
                (label(), tile()),
                (label(visible=0), None),
                (label(), tile()),
                (label(in_frame=0, visible=0), None),
                (label(), tile(3)),
                (label(), tile(4)),
                (label(visible=0), None),
                (label(), None),
            ]
        ):
            vision.step([q], row(i, *([p] if p else [])))
        c = vision.counts
        self.assertEqual((c["occluded_returns"], c["occluded_resumed"]), (2, 1))
        self.assertEqual((c["offscreen_returns"], c["offscreen_resumed"]), (1, 0))
        self.assertEqual((c["adjacent"], c["kept"]), (1, 0))
        self.assertEqual(c["miss"], 1)

    def test_geometry_before_names_and_privacy(self):
        v = Vision(Cases())
        v.step([label()], row(0, tile(code="W4"), tile(2)))
        v.step([label()], row(1, tile(code=None)))
        v.step([label(surface="back", code="T7")], row(2, tile()))
        v.step([label(zone="hand", seat=2, code="T7")], row(3, tile()))
        v.step([label()], row(4, tile(code="W3")))
        c = v.counts
        self.assertEqual(c["clear"], 3)
        self.assertEqual(c["unmatched"], 1)
        self.assertEqual(c["wrong"], 1)
        self.assertEqual(c["rejected"], 1)
        self.assertEqual((c["back_named"], c["private_named"]), (1, 1))
        self.assertNotIn("7条", json.dumps(v.cases.rows, ensure_ascii=False))

    def test_bad_frame_time_ids_counts_and_future_event(self):
        for bad in (
            row(1),
            row(0, tile(), tile()),
            dict(row(0), t_ms=float("nan")),
            dict(row(0, tile()), groups=[]),
            dict(row(0, tile()), changes=[event(22, 0.01)]),
            row(0, dict(tile(), quad=[[0, 0]] * 4)),
        ):
            with self.assertRaises(ValueError):
                validate_row(bad, 0, -1, 1)
        with self.assertRaises(ValueError):
            validate_pair(
                None,
                {"frame": 0, "t_ms": 0},
                dict(row(0), t_ms=2),
                {"format": [1024, 576, 5]},
            )

    def test_reject_repeat_wall_and_partial_mix(self):
        a = {"wall": "one", "full": True}
        for reports in ([], [a, a], [a, {"wall": "two", "full": False}]):
            with self.assertRaises(ValueError):
                combine(reports)


class Boundary(unittest.TestCase):
    def test_no_studio_files_sent_and_hash_verified(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            video = path / "answer-in-filename.mp4"
            video.write_bytes(b"input")
            (path / "events.json").write_text("answer")
            out = path / "output"

            def observe(args, cwd, check):
                self.assertTrue(check)
                self.assertNotIn(str(video), args)
                self.assertEqual(
                    {str(p.relative_to(cwd)) for p in cwd.rglob("*") if p.is_file()},
                    set(blind.RUNTIME) | {"clip.mp4"},
                )
                (cwd / "tracks.jsonl").write_text("{}")

            with patch.object(blind.subprocess, "run", observe):
                blind.predict(video, out)
            blind.verify(video, out)
            (out / "tracks.jsonl").write_text("modified")
            with self.assertRaises(ValueError):
                blind.verify(video, out)
            with self.assertRaises(FileExistsError):
                blind.predict(video, out)

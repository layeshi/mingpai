"""V11 must distinguish two observations from two distinct physical tiles."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from blind import PROFILES
from exposure import Exposure, localized
from river import Trail
from settling import Settling
from settling_audit import probe_evidence, seat_evidence
from v11 import Observer
from version_report import paired_times, report_times, timing_note

from brain.tests.test_v09 import face, sample


def back(seat):
    return dict(face(100 + seat, "hand", seat, None, 430), surface="back")


def evidence(gate, f, *tiles, play=None, vote=None):
    r = sample(f, *tiles, play=play)
    scores = {}
    for t in tiles:
        if t["zone"] != "river":
            continue
        winner = vote if vote is not None else t["seat"]
        scores[t["id"]] = [0.97 if s == winner else 0.01 for s in range(4)]
    gate.process(r, r["motion"], scores, {})
    return r


def reviewed():
    gate = Settling()
    rows = [
        evidence(gate, 0, face(1), back(3)),
        evidence(gate, 1, face(1), back(3), play=1),
        evidence(gate, 2, face(1), back(3), vote=3),
        evidence(gate, 3, face(1, seat=None), back(3), vote=3),
    ]
    return gate, rows


class CandidateTests(unittest.TestCase):
    def test_one_contradiction_does_not_cancel_a_supported_candidate(self):
        g = Settling()
        evidence(g, 0, face(1), back(1))
        wait = evidence(g, 1, face(1), back(1), play=1, vote=2)
        self.assertEqual(wait["tiles"][0]["seat_pending"], "seat_conflict")
        self.assertFalse(wait["changes"])
        row = evidence(g, 2, face(1), back(1))
        (e,) = row["changes"]
        self.assertEqual(
            (e["seat"], e["vote_frames"], e["t_ms"], e["reported_ms"]),
            (1, [0, 2], 200, 400),
        )
        self.assertFalse(evidence(g, 3, face(1), back(1))["changes"])

    def test_two_new_seat_readings_and_current_delivery_time(self):
        g, rows = reviewed()
        self.assertTrue(all(not r["changes"] for r in rows[:3]))
        self.assertIsNone(rows[1]["tiles"][0]["seat"])
        self.assertEqual(rows[1]["reviews"][0]["reason"], "seat_unseen")
        (e,) = rows[-1]["changes"]
        self.assertEqual(
            (e["proposal_seat"], e["seat"], e["vote_frames"]), (1, 3, [2, 3])
        )
        self.assertEqual(e["t_ms"], e["reported_ms"])
        self.assertFalse(g.questions)

    def test_weak_changed_expired_or_unseen_votes_cannot_move_the_seat(self):
        for case in ("border", "other_code", "late", "hidden", "moving", "own", "weak"):
            with self.subTest(case=case):
                g = Settling()
                extras = [] if case == "hidden" else [back(2)]
                evidence(g, 0, face(1), *extras, play=1)
                next_seat = 0 if case == "own" else 2
                evidence(g, 1, face(1), *extras, vote=next_seat)
                t = face(1)
                if case == "border":
                    t["border"] = True
                if case == "other_code":
                    t["code"] = "W3"
                if case == "moving":
                    t["state"] = "carried"
                if case == "weak":
                    row = sample(2, t, *extras)
                    g.process(row, row["motion"], {1: [0.1, 0.2, 0.6, 0.1]}, {})
                else:
                    row = evidence(
                        g, 6 if case == "late" else 2, t, *extras, vote=next_seat
                    )
                self.assertFalse(row["changes"])

    def test_short_unobserved_interval_does_not_destroy_seat_context(self):
        g = Settling()
        evidence(g, 0, back(1))
        row = evidence(g, 1, face(1), play=1)
        self.assertFalse(row["reviews"])
        (e,) = evidence(g, 2, face(1))["changes"]
        self.assertNotIn("proposal_frame", e)

    def test_fresh_candidate_can_replace_a_disappeared_single_read(self):
        g = Settling()
        for f in range(3):
            evidence(g, f, back(2))
        evidence(g, 3, face(1, seat=0), play=1)
        evidence(g, 4, face(2, seat=0, code="B9", x=180))
        row = evidence(g, 5, face(2, seat=0, code="B9", x=180), play=2)
        (e,) = row["changes"]
        self.assertEqual(
            (e["id"], e["superseded_id"], e["superseded_frame"]), (2, 1, 3)
        )

    def test_concurrent_or_identical_candidates_remain_ambiguous(self):
        for case in ("visible", "same", "single"):
            with self.subTest(case=case):
                g = Settling()
                for f in range(3):
                    evidence(g, f, back(2))
                evidence(g, 3, face(1, seat=0), play=1)
                code = "T2" if case == "same" else "B9"
                t = face(2, seat=0, code=code, x=180)
                evidence(g, 4, back(2) if case == "single" else t.copy())
                extra = [face(1, seat=0)] if case == "visible" else []
                row = evidence(g, 5, t, *extra, play=2)
                self.assertFalse(row["changes"])

    def test_new_face_after_local_throw_needs_a_source(self):
        for case in ("none", "seen", "transfer", "late"):
            with self.subTest(case=case):
                g = Settling()
                evidence(g, 0, face(1, seat=0), play=1)
                evidence(g, 1, face(1, seat=0))
                if case == "seen":
                    evidence(g, 2, face(5, "hand", 0, "B4"))
                row = sample(
                    22 if case == "late" else 3, face(2, seat=0, code="B4", x=160)
                )
                if case == "transfer":
                    row["changes"].append(
                        {
                            "id": 2,
                            "kind": "transfer",
                            "seat": 0,
                            "previous": "hand",
                            "zone": "river",
                            "code": "B4",
                        }
                    )
                g.process(row, row["motion"], {2: [0.99, 0, 0, 0]}, {})
                if case == "none":
                    self.assertEqual(row["reviews"][0]["reason"], "unconfirmed_source")
                    self.assertEqual(row["tiles"][0]["zone"], "unknown")
                    self.assertFalse(
                        evidence(g, 4, face(2, seat=0, code="B4", x=160), play=2)[
                            "changes"
                        ]
                    )
                else:
                    self.assertFalse(row["reviews"])

    def test_reset_and_blind_inputs(self):
        obs = Observer()
        evidence(obs.gate, 0, face(1), play=1)
        self.assertTrue(obs.gate.questions)
        obs.reset()
        self.assertFalse(obs.gate.questions)
        runtime = set(PROFILES["v11"][1])
        self.assertEqual(
            runtime - set(PROFILES["v10"][1]), {"exposure.py", "settling.py", "v11.py"}
        )
        self.assertFalse(
            runtime & {"assessment.py", "settling_audit.py", "identity_rounds.py"}
        )


def gap():
    g = Exposure()
    trail = Trail()
    for f in range(4):
        row = sample(f, face(1), play=1 if f == 3 else None)
        row["size"] = [1024, 576]
        g.step(row, trail, {})
        trail.save(row)
    return g, trail


def probe(g, trail, f, code="T2", seat=2, others=(), tweaks=None):
    t = face(3, "meld", seat, None, 250)
    t.update(tweaks or {})
    row = sample(f, t, *others)
    row["size"] = [1024, 576]
    g.scan = lambda p: [face(3, "meld", seat, code, 250)]
    g.step(row, trail, {})
    trail.save(row)
    return row


class ExposureTests(unittest.TestCase):
    def test_unique_overlapping_crop_only(self):
        t = face(1)
        self.assertIsNone(localized(t, [t, t.copy()]))
        self.assertIsNone(localized(t, [face(2, x=112)]))
        self.assertIs(localized(t, [t, face(2, x=130)]), t)

    def test_first_probe_alone_never_names_or_merges(self):
        g, trail = gap()
        a = probe(g, trail, 5)
        self.assertIsNone(a["tiles"][0]["code"])
        b = probe(g, trail, 6)
        t = b["tiles"][0]
        self.assertEqual(
            (t["probe_frame"], t["probe_id"], t["id"], t["code"]), (5, 3, 1, "T2")
        )
        self.assertEqual(t["link_reason"], "river_gap")
        self.assertIsNone(a["tiles"][0]["code"])

    def test_competing_or_old_evidence_cannot_trigger_a_probe(self):
        for mode in (
            "wrong",
            "other_player",
            "expired",
            "covered",
            "revealed",
            "source_present",
            "same_seat",
            "known",
        ):
            with self.subTest(mode=mode):
                g, trail = gap()
                probe(g, trail, 5)
                if mode == "known":
                    g.known[2, "T2"] = 1000
                row = probe(
                    g,
                    trail,
                    10 if mode == "expired" else 6,
                    code="W2" if mode == "wrong" else "T2",
                    seat=3
                    if mode == "other_player"
                    else 1
                    if mode == "same_seat"
                    else 2,
                    others=[face(8, "hand", 2)]
                    if mode == "revealed"
                    else [face(1)]
                    if mode == "source_present"
                    else [],
                    tweaks={"state": "carried"} if mode == "covered" else {},
                )
                self.assertIsNone(row["tiles"][0]["code"])
                self.assertFalse(g.labels)

    def test_probe_and_action_audits_reject_tampering(self):
        _, rows = reviewed()
        history = {
            (r["frame"], t["id"]): (t, None, r["t_ms"])
            for r in rows
            for t in r["tiles"]
        }
        event = rows[-1]["changes"][0]
        seat_evidence(rows[-1], event, history)
        for key, value in (
            ("vote_frames", [3, 3]),
            ("t_ms", 200),
            ("proposal_frame", 3),
            ("seat", 2),
        ):
            with self.assertRaises(ValueError):
                seat_evidence(rows[-1], dict(event, **{key: value}), history)
        g, trail = gap()
        a = probe(g, trail, 5)
        b = probe(g, trail, 6)
        t = b["tiles"][0]
        obs = {
            (5, 3): (a["tiles"][0], face(11, "meld", 2), 1000),
            (6, 1): (t, face(12, "meld", 2), 1200),
        }
        self.assertEqual(probe_evidence(b, t, obs, 0)["outcome"], "different")
        damaged = copy.deepcopy(obs)
        damaged[5, 3][0].pop("probe_match")
        with self.assertRaises(ValueError):
            probe_evidence(b, t, damaged, 0)


class PairedDelivery(unittest.TestCase):
    def test_same_throw_only_and_delivery_not_candidate_time(self):
        ref = {"id": 1, "code": "W3", "seat": 2, "time": 3.5}
        row = {
            "outcome": "correct",
            "visibility": "visible",
            "ref": ref,
            "pred": {"t_ms": 3500, "reported_ms": 3900},
        }
        old = report_times(
            {"discards": {"rows": [row, dict(row, ref=dict(ref, id=2))]}}
        )
        new = report_times(
            {
                "discards": {
                    "rows": [
                        dict(row, pred={"reported_ms": 3700}),
                        dict(row, ref=dict(ref, id=2), visibility="review"),
                    ]
                }
            }
        )
        self.assertEqual(paired_times(old, new), [(400, 200)])
        self.assertIn("提前 1 次", timing_note(paired_times(old, new)))
        self.assertIn("无法对照", timing_note([]))
        with self.assertRaises(ValueError):
            report_times({"discards": {"rows": [row, row]}})


class SampledVideo(unittest.TestCase):
    def test_adjacent_unresolved_face_with_a_separate_copy_in_hand(self):
        from live_review import StreamSettling

        for mode in ("near", "far", "expired", "absent", "another_name", "no_anchor"):
            with self.subTest(mode=mode):
                g = StreamSettling()
                evidence(g, 0, face(1, seat=0), play=1)
                evidence(g, 1, face(1, seat=0))
                evidence(g, 2, face(5, "hand", 0, "T4", 350))
                a = evidence(g, 3, face(3, seat=0, code="W1", x=160))
                self.assertEqual(a["reviews"][0]["reason"], "unconfirmed_source")
                candidates = [
                    face(4, seat=0, code="T4", x=180 if mode != "far" else 300)
                ]
                if mode != "no_anchor":
                    candidates.append(face(3, seat=0, code="W1", x=160))
                if mode != "absent":
                    candidates.append(
                        face(
                            5, "hand", 0, "T3" if mode == "another_name" else "T4", 350
                        )
                    )
                row = evidence(g, 13 if mode == "expired" else 4, *candidates, play=4)
                if mode == "near":
                    self.assertFalse(row["changes"])
                    self.assertEqual(row["reviews"][0]["nearby_id"], 3)
                    self.assertTrue(row["tiles"][0]["event_uncertain"])
                else:
                    self.assertNotIn(4, g.blocked)
                    self.assertFalse(row["reviews"])

    def test_web_checks_are_distinct_from_frozen_offline_run(self):
        from live_review import LiveObserver, StreamSettling

        web = LiveObserver()
        self.assertIsInstance(web.gate, StreamSettling)
        self.assertNotIsInstance(Observer().gate, StreamSettling)
        self.assertNotIn("live_review.py", PROFILES["v11"][1])
        web.gate.unresolved = (1, {})
        web.reset()
        self.assertIsNone(web.gate.unresolved)

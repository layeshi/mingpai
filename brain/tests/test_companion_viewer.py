"""The presenter never uses labels. Only the optional post-run audit reads real events."""

import json
import math
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from brain.vision.companion_viewer import server, source
from brain.vision.companion_viewer.presenter import Presenter


def observation(i, **updates):
    return {
        "i": i,
        "ms": 100,
        "board": {"melds": [[], [], [], []], "hand": ["W1"]},
        "visible": ["W1"],
        "detected": 1,
        "expected": 1,
        "locked": False,
        "active": False,
        "best": None,
        "action": None,
        "last": None,
        "call": None,
        "healed": False,
        **updates,
    }


class ViewerTest(unittest.TestCase):
    def test_self_supplement_is_one_option_not_an_opponent_call(self):
        p = Presenter()
        option = dict(tile="T4", form="hand")
        for i in range(3):
            row = p.step(observation(i, active=True, kong_option=option))
            self.assertEqual(row["tip"]["kind"], "supplement")
            self.assertEqual(row["tip"]["start"], 0)
        self.assertIsNone(p.step(observation(3, active=True, kong_option=None))["tip"])

    def test_all_returning_discards_are_logged_as_repairs_only(self):
        p = Presenter()
        row = p.step(observation(0, last=[0, "B7", 0, None], recovered=[[3, "B3"], [0, "B7"]]))
        self.assertEqual([(e["kind"],e.get("seat")) for e in row["events"]],
                         [("repair",3),("repair",0),("ready",None)])
        self.assertIsNone(row["tip"])

    def test_covered_recommendation_expires_without_corrupting_memory(self):
        p = Presenter()
        row = dict(active=True, best="W1")
        self.assertTrue(p.step(observation(0, **row))["tip"])
        hidden = p.step(observation(1, covered=["W1"], **row))
        self.assertIsNone(hidden["tip"])
        self.assertEqual(hidden["board"]["hand"], ["W1"])
        self.assertIsNone(p.step(observation(2, **row))["tip"])

    def test_covered_track_requires_positive_occlusion_and_no_other_clear_copy(self):
        a = dict(zone="hand", seat=0, id=1, state="clear", code="W1")
        previous, _ = source.obscured({}, [a])
        hidden = dict(a, state="occluded", code=None)
        self.assertEqual(source.obscured(previous, [hidden])[1], ["W1"])
        self.assertEqual(source.obscured(previous, [hidden, dict(a, id=2)])[1], [])
        self.assertEqual(source.obscured(previous, [dict(hidden, seat=3)])[1], [])
        self.assertEqual(source.obscured(previous, [])[1], [])

    def test_expiry_does_not_repeat_or_retroactively_replace_cue(self):
        p = Presenter()
        first = p.step(observation(0, active=True, best="W1"))
        for i in range(1, 9):
            row = p.step(observation(i, active=True, best="W1"))
            self.assertEqual(row["tip"] is None, i >= 5)
            self.assertFalse(row["events"])
        self.assertEqual(first["tip"]["tile"], "W1")
        p.step(observation(9))
        self.assertEqual(p.step(observation(10, active=True, best="W1"))["tip"]["start"], 10)
        with self.assertRaises(ValueError):
            p.step(observation(12))

    def test_cancel_on_motion_and_never_offer_absent_tile(self):
        p = Presenter()
        self.assertIsNone(p.step(observation(0, active=True, best="B3"))["tip"])
        self.assertIsNotNone(p.step(observation(1, active=True, best="W1"))["tip"])
        discard = {"kind": "discard", "seat": 0}
        self.assertIsNone(p.step(observation(2, active=True, best="W1", action=discard))["tip"])
        self.assertIsNone(p.step(observation(3, active=True, best="W1"))["tip"])

    def test_idle_is_not_glimpse_and_multiple_calls_expire(self):
        p = Presenter()
        for i in range(10):
            self.assertIsNone(p.step(observation(i, visible=[], detected=0))["tip"])
        last = [3, "B2", 10, None]
        call = {"calls": ["CHI", "HU"], "tile": "B2", "from_seat": 3}
        a = p.step(observation(10, last=last, call=call))
        self.assertEqual(a["tip"]["calls"], ["CHI", "HU"])
        for i in range(11, 24):
            row = p.step(observation(i, last=last, visible=[], detected=0))
            self.assertEqual(row["tip"] is None, i >= 12)

    def test_obscured_draw_recovery(self):
        p = Presenter()
        p.step(observation(0))
        for i in range(1, 11):
            out = p.step(observation(i, last=[3, "B2", 1, None], visible=[], detected=0))
        self.assertEqual(out["tip"]["kind"], "look")
        recovered = p.step(observation(11, healed=True))
        self.assertIsNone(recovered["tip"])
        self.assertIn({"kind": "heal"}, recovered["events"])

    def test_lost_table_after_expired_call_requests_one_look(self):
        p = Presenter()
        last = [3, "W1", 0, None]
        call = {"calls":["PENG"], "tile":"W1", "from_seat":3}
        p.step(observation(0, last=last, call=call))
        for i in range(1, 10):
            row = p.step(observation(i, last=last, lost_table=i, visible=[], detected=0))
            self.assertEqual(any(e["kind"] == "look" for e in row["events"]), i == 8)
        self.assertIsNone(p.step(observation(10, last=last, lost_table=0, visible=[]))["tip"])

    def test_no_look_on_another_players_draw_just_after_our_turn(self):
        for seat in (0, 1):
            p = Presenter()
            p.step(observation(0, last=[seat,"T2",0,None]))
            for i in range(1, 12):
                motion = {"kind":"draw", "seat":seat+1}
                row = p.step(observation(i, last=[seat,"T2",0,None], lost_table=i,
                                         visible=[], detected=0, action=motion))
                self.assertIsNone(row["tip"])

    def test_last_deal_is_not_a_draw_request(self):
        p = Presenter()
        draw = {"kind": "draw", "seat": 0}
        p.step(observation(0, seen=False, action=draw))
        for i in range(1, 6):
            self.assertIsNone(p.step(observation(i, seen=False, visible=[]))["tip"])
        p.step(observation(6, seen=True, action=draw))
        p.step(observation(7, visible=[]))
        self.assertEqual(p.step(observation(8, visible=[]))["tip"]["kind"], "look")

    def test_live_demand_and_session_isolation(self):
        visited = []

        def stream(key):
            for i in range(2):
                visited.append((key, i))
                yield observation(i), b"jpeg"

        with patch.object(source, "measure", return_value=2), patch.object(source, "recognize", stream):
            live = server.Live()
            old = live.start("table")["session"]
            self.assertEqual(visited, [])
            live.request(old, 0)
            with self.assertRaises(server.Conflict):
                live.request(old, 0)
            new = live.start("cover")["session"]
            live.request(old)
            with self.assertRaises(server.Conflict):
                live.request(old, 1)
            live.request(new, 0)
            live.request(new, 1)
            self.assertIsNone(live.reader)
            self.assertEqual(visited, [("table", 0), ("cover", 0), ("cover", 1)])

    @unittest.skipUnless(
        all(source.archive(k).exists() for k in source.CLIPS), "requires prepared demos"
    )
    def test_local_examples_saved_first_then_scored(self):
        results = {k: server.replay(k) for k in source.CLIPS}
        plays = calls = looks = total = corrections = 0
        for key, rows in results.items():
            total += len(rows)
            with ZipFile(source.archive(key)) as z:
                self.assertIsNone(z.testzip())
                meta = json.loads(z.read("track.json"))
                self.assertEqual(len(z.namelist()), len(rows) + 1)
                self.assertEqual(
                    meta["files"][str(source.video(key).relative_to(source.ROOT))],
                    source.digest(source.video(key)),
                )
            # The actual moves are for this check only, never passed to inference or display.
            game = json.loads(source.video(key).with_name("events.json").read_bytes())
            for move in game["events"]:
                if move["action"] == "PLAY" and move["seat"] == game["config"]["seat"]:
                    landing = math.ceil(move["end"] * source.FPS)
                    self.assertIsNone(rows[landing]["tip"], (key, landing))
            for row in rows:
                if row["tip"] and row["tip"]["kind"] == "play":
                    self.assertIn(row["tip"]["tile"], row["board"]["hand"])
                for event in row["events"]:
                    plays += event["kind"] == "play"
                    calls += event["kind"] == "call"
                    looks += event["kind"] == "look"
                    corrections += event["kind"] == "heal"
        self.assertEqual((total, plays, calls, looks, corrections), (1741, 13, 11, 1, 2))

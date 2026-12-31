"""Protocol, coverage and truth-source tests. No blind answers required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from brain.vision.companion_v13 import scoring, studio, trial


class Protocol(unittest.TestCase):
    def test_read_only_no_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"frozen.json"
            studio.seal(path, {"a":1})
            with self.assertRaises(FileExistsError):
                studio.seal(path, {"a":2})
            self.assertEqual(studio.read(path), {"a":1})
            self.assertEqual(path.stat().st_mode & 0o222, 0)

    def test_strict_minimum_length(self):
        events = [dict(action="PLAY", seat=1)]*9 + [dict(action="PLAY", seat=2)]*20
        self.assertFalse(studio.match(dict(events=events), "long-00", 1))
        events.append(dict(action="PLAY", seat=1))
        self.assertTrue(studio.match(dict(events=events), "long-00", 1))

    def test_distinguish_claimed_concealed_and_upgrade(self):
        for op, source, name in (("BU", 1, "claimed"), ("BU", 0, "concealed"), ("UPGRADE", 0, "upgrade")):
            events = [dict(action=op, source=source, seat=0, end=2),
                      dict(action="PLAY", seat=0, time=4, end=5)]
            for k in ("claimed", "concealed", "upgrade"):
                self.assertEqual(studio.match(dict(events=events), k, 0), name == k)

    def test_call_names_come_from_judge(self):
        self.assertEqual(scoring.call_types(["PASS","PENG","CHI W6","OPEN W7","BU W7"]),
                         ["CHI","GANG","PENG"])
        self.assertEqual(scoring.call_types(["PASS","HU"]), ["HU"])
        with self.assertRaises(ValueError):
            scoring.call_types(["PLAY W3"])

    def test_blind_incomplete_batch_never_opens_answers(self):
        rows = [dict(group="blind", clip=str(i), name="long") for i in (1, 2)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(trial, "HOME", Path(tmp)), \
                patch.object(trial, "roster", return_value=rows), \
                patch.object(trial, "snapshot", return_value="freeze"), \
                patch.object(trial, "predict") as predict, patch.object(trial, "grade") as grade:
            first = Path(tmp)/"blind/1/render-receipt.json"
            first.parent.mkdir(parents=True)
            first.touch()
            studio.seal(Path(tmp)/"blind/2/status.json", {"state":"queued"})
            with self.assertRaisesRegex(ValueError, "not ready"):
                trial.run(Path(tmp), True, False)
            predict.assert_called_once()
            grade.assert_not_called()
            self.assertFalse((Path(tmp)/"sealed.json").exists())

    def test_changed_seal_aborts_before_grading(self):
        row = dict(group="blind", clip="a", name="test")
        with tempfile.TemporaryDirectory() as tmp, patch.object(trial, "HOME", Path(tmp)), \
                patch.object(trial, "roster", return_value=[row]), \
                patch.object(trial, "snapshot", return_value="freeze"), \
                patch.object(trial, "predict", side_effect=["old","new"]), \
                patch.object(trial, "grade") as grade:
            path = Path(tmp)/"blind/a/render-receipt.json"
            path.parent.mkdir(parents=True)
            path.touch()
            with self.assertRaisesRegex(ValueError, "batch changed"):
                trial.run(Path(tmp), True, False)
            grade.assert_not_called()

    def test_error_streaks_reset_between_games(self):
        def game(sequence):
            return dict(frames=10, calls=[], absent=[], extra_calls=[], extra_plays=[],
                        turns=[dict(exact=x, first=None, best=None, first_correct=False,
                                    illegal=False, stale=False) for x in sequence])
        report = scoring.summarize([game([True,False,False]), game([False,True])])
        self.assertEqual((report["max_consecutive_errors"], report["errors_with_followup"],
                          report["exact_next_turn"]), (2,2,1))

    def test_blind_requires_completed_unchanged_candidate_before_copy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(trial, "HOME", Path(tmp)):
            dest = Path(tmp)/"blind"
            with self.assertRaisesRegex(ValueError, "development candidate"):
                trial.snapshot(dest, True)
            with patch.object(trial, "candidate_proof", return_value=("stamp", {"net":"v1"})), \
                    patch.object(trial, "dependencies", return_value={"net":"v2"}):
                with self.assertRaisesRegex(ValueError, "candidate inputs changed"):
                    trial.snapshot(dest, True)
            self.assertFalse(dest.exists())

    def test_direct_grade_checks_other_predictions_before_opening_answers(self):
        rows = [dict(group="blind", clip=str(i)) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(trial, "roster", return_value=rows), \
                patch.object(trial, "snapshot", return_value="stamp"), patch.object(trial, "receipt") as open_job:
            folder = Path(tmp)
            with self.assertRaisesRegex(ValueError, "blind batch not sealed"):
                trial.grade(folder, rows[0], 0)
            studio.seal(folder/"freeze.json", {"backend":"opencv"})
            markers = []
            for i, row in enumerate(rows):
                path = folder/f"prediction-{i:02}.json.gz"
                path.write_bytes(b"original")
                markers.append(dict(clip=row["clip"], freeze="stamp", prediction=studio.sha(path)))
                studio.seal(folder/f"seal-{i:02}.json", markers[-1])
            studio.seal(folder/"sealed.json", markers)
            trial.verify_batch(folder, rows, "stamp")
            (folder/"prediction-01.json.gz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "batch member changed"):
                trial.grade(folder, rows[0], 0)
            open_job.assert_not_called()


class Recovery(unittest.TestCase):
    @staticmethod
    def table():
        from brain.vision.companion.engine import Slot
        from brain.vision.companion.recovery import RecoveryEngine
        engine = RecoveryEngine()
        engine.table.plays.append(Slot(1, 1, seat=2, code="T1", confirmed=1))
        engine.hand.rest = ["B4", "B4"] + ["W"+str(i) for i in range(1, 10)] + ["T2", "T3"]
        engine.hand.opening_complete = True
        engine.away = 8
        return engine

    @staticmethod
    def face(seat, code, hits=2):
        from brain.vision.companion.engine import Slot
        from types import SimpleNamespace
        slot = Slot(20, 21, code=code, confidence=.99, hits=hits)
        slot.votes[seat] = hits
        det = SimpleNamespace(code=code, p=.99, quad=None,
                              tile=dict(state="clear", seat=seat, seat_score=.99, zone_score=.99))
        return slot, det

    def test_return_recovers_two_plays_without_reopening_claim(self):
        engine = self.table()
        prior = self.face(3, "B4")
        own = self.face(0, "T3")
        engine._landings(20, [own, prior])
        self.assertEqual(engine.recovered, [(20,3,"B4"), (20,0,"T3")])
        self.assertFalse(engine.live_calls)
        self.assertFalse(engine.hand.rest)
        self.assertEqual(len(engine.hand.pre_miss), 13)
        engine._landings(21, [own, prior])
        self.assertEqual(len(engine.table.plays), 3)

    def test_clear_moving_face_during_deal_cannot_start_own_river(self):
        from brain.vision.companion.recovery import RecoveryEngine
        engine = RecoveryEngine()
        sample = self.face(0, "W1")
        engine._landings(21, [sample])
        self.assertFalse(engine.table.plays)
        engine.vision.actions.append(dict(frame=22, contact=20, kind="discard",seat=0,score=.98))
        engine._landings(22, [sample])
        self.assertEqual(len(engine.table.plays), 1)

    def test_no_recovery_from_one_frame_ambiguous_seat_or_unseen_predecessor(self):
        for evidence in ([self.face(3,"B4",1)], [self.face(3,"B4"),self.face(3,"T9")],
                         [self.face(0,"W1")]):
            engine = self.table()
            engine._landings(20, evidence)
            self.assertFalse(engine.recovered)
            self.assertEqual(len(engine.table.plays), 1)

    def test_relinked_copy_does_not_count_as_a_new_discard(self):
        from brain.vision.companion.engine import Slot
        engine = self.table()
        engine.table.plays.insert(0, Slot(0, 0, seat=3, code="B4", confirmed=0))
        engine._landings(20, [self.face(3,"B4")])
        self.assertFalse(engine.recovered)

    def test_hidden_draw_discard_needs_direct_confirmation_to_keep_previous_hand(self):
        from types import SimpleNamespace
        engine = self.table()
        old = engine.hand.rest.copy()
        engine._landings(20, [self.face(3,"B4"),self.face(0,"T9")])
        visible = [SimpleNamespace(code=c, track=i, x=i) for i,c in enumerate(old)]
        engine.hand.heal(20, visible[:-1], len(old), "T9")
        self.assertFalse(engine.hand.rest)
        engine.hand.heal(20, visible, len(old), "T9")
        self.assertEqual(engine.hand.rest, sorted(old))
        self.assertFalse(engine.active_hand)

    def test_full_step_restores_hand_on_the_same_frame_as_the_repair(self):
        engine = self.table()
        engine.last = 19
        old = sorted(engine.hand.rest)
        tiles = [dict(id=i, zone="hand", seat=0, code=c, state="clear") for i,c in enumerate(old)]
        with patch.object(engine.table, "update", return_value=[self.face(3,"B4"), self.face(0,"T9")]):
            result = engine.step(20, None, dict(tiles=tiles))
        self.assertEqual(engine.recovered, [(20,3,"B4"), (20,0,"T9")])
        self.assertEqual(result["view"]["hand"], old)
        self.assertIsNone(result["discard"])
        self.assertFalse(engine.live_calls)

    def test_claiming_last_tile_is_not_a_camera_outage(self):
        engine = self.table()
        engine.vision.actions.append(dict(frame=20, contact=18, kind="claim_river_to_meld", seat=1))
        engine._landings(20, [])
        self.assertEqual(engine.away, 0)
        self.assertIsNone(engine.returned)
        engine.table.plays[-1].taken = 18
        for i in range(21, 36):
            engine._landings(i, [])
        self.assertEqual(engine.away, 0)
        self.assertIsNone(engine.returned)


class Supplements(unittest.TestCase):
    def test_fourth_tile_must_extend_the_exposed_row(self):
        from brain.vision.companion.kongs import aligned_fourth
        from types import SimpleNamespace
        import numpy as np

        def face(x,y):
            quad = np.array([[x-9,y-12],[x+9,y-12],[x+9,y+12],[x-9,y+12]], np.float32)
            return SimpleNamespace(x=x, quad=quad)
        row = [face(150,120), face(170,122), face(190,124)]
        self.assertTrue(aligned_fourth(row,face(210,126)))
        self.assertTrue(aligned_fourth(row,face(130,118)))
        self.assertFalse(aligned_fourth(row,face(210,145)))
        self.assertFalse(aligned_fourth(row,face(240,126)))
        self.assertFalse(aligned_fourth(row[:2],face(210,126)))

    def test_late_upgrade_after_looking_away_is_not_announced(self):
        from brain.vision.companion.kongs import KongEngine
        from collections import Counter
        engine = KongEngine()
        engine.melds[0] = [["B9"]*3]
        engine.hand.active = "B9 B6 B7 T1 T3 T7 T8 W1 W2 W3 W6".split()
        engine._visible = Counter(engine.hand.active)
        with patch("brain.vision.companion.engine._policy", return_value="B9"):
            for f in range(20,26):
                self.assertIsNone(engine._decision(f)["discard"])
                self.assertIsNone(engine.kong_hint)
            engine.hand.active = []
            engine._decision(26)
            engine.hand.active = list(engine._visible.elements())
            engine.trace[26] = dict(visible=engine.hand.active[1:])
            self.assertIsNone(engine._decision(27)["discard"])
            self.assertEqual(engine.kong_hint, dict(tile="B9",form="upgrade"))

    def test_ambiguous_claim_waits_for_fourth_face_before_discard(self):
        from brain.vision.companion.engine import Slot
        from brain.vision.companion.kongs import KongEngine
        from collections import Counter

        engine = KongEngine()
        engine.hand.rest = ["W7"]*3 + "B6 B6 B7 T1 T3 T7 T8 W1 W2 W3".split()
        slot = Slot(5, 6, seat=3, code="W7", confirmed=6)
        engine.table.plays.append(slot)
        engine._commit(15, 0, ("W7",)*3, slot, 8, (), Counter({"W7":2}))
        with patch("brain.vision.companion.engine._policy", return_value="T1"):
            self.assertIsNone(engine._decision(15)["discard"])
            self.assertIsNone(engine._decision(16)["discard"])
            self.assertEqual(engine._decision(17)["discard"], "T1")

    def test_ready_after_removing_kong_does_not_prove_lock_or_unlock(self):
        from brain.vision.companion.kongs import open_possible
        groups = [["W9"]*3, ["T4"]*4]
        self.assertFalse(open_possible("B6 B6 B7 T1 T3 T7 T8".split(), groups))
        self.assertTrue(open_possible("B6 B6 B6 T1 T2 T3 W2".split(), groups))
        self.assertTrue(open_possible([], groups))

    def test_own_quad_requires_two_frames_preserves_river_and_rebuilds_hand(self):
        from brain.vision.companion.kongs import KongEngine
        from types import SimpleNamespace
        engine = KongEngine()
        rest = "B6 B6 B7 T1 T3 T7 T8 W7 W8 W9".split()
        engine.hand.active = sorted(rest + ["T4"]*4)
        engine.hand.rest = sorted(rest + ["T4"]*3)
        reads = [SimpleNamespace(code="T4",track=i) for i in range(4)]
        engine._meld(1, 0, reads, [], [])
        self.assertEqual(engine.melds[0], [])
        engine._meld(2, 0, reads, [], [])
        self.assertEqual(engine.melds[0], [["T4"]*4])
        self.assertFalse(engine.table.plays)
        self.assertEqual(engine.standing_hand, sorted(rest))
        self.assertTrue(engine.locked)
        self.assertFalse(engine._calls_locked())

    def test_supplement_alert_requires_legal_code_and_form_in_drawing_window(self):
        labels = {"config":{"seat":2},"events":[dict(seat=2,action="DRAW",time=1),
                                                dict(seat=2,action="OFFER",time=2)]}
        draws = [dict(legal=["BU W7","OPEN W7"],pungs=["W7"],action="BU W7")]
        cue = dict(kind="supplement",start=6,form="upgrade",tile="W7")
        out = scoring.supplements(labels, draws,
                                  [cue,dict(cue,start=7,form="hand"),dict(cue,start=10)])
        self.assertTrue(out["windows"][0]["hit"])
        self.assertEqual(out["windows"][0]["invalid"],1)
        self.assertEqual(len(out["outside"]),1)


class Diagnostics(unittest.TestCase):
    def test_fourth_tile_visibility_not_borrowed_from_first_three(self):
        from brain.vision.companion_v13.diagnostics import meld_windows
        events = [
            dict(action="PENG", tiles=[0,1,2], seat=1, time=0, end=.4),
            dict(action="PLAY", seat=0, time=.8),
            dict(action="UPGRADE", code="B9", tiles=[3], seat=1, time=1, end=1.2),
        ]
        frames = [({0,1,2}, {0,1,2}) for _ in range(10)]
        rows = [{"board":{"melds":[[], [["B9"]*(3 if i < 8 else 4)], [], []]}} for i in range(10)]
        a,b = meld_windows(events, 0, ["B9"]*4, frames, rows)
        self.assertEqual(a["frames_group_clear"], 2)
        self.assertEqual(b["frames_clear"], 0)
        self.assertEqual(b["delta_ms"], 400)
        self.assertEqual(events[0]["tiles"], [0,1,2])

    def test_recovery_requires_two_stable_frames_before_next_own_draw(self):
        from brain.vision.companion_v13.diagnostics import recovery
        events = [
            dict(action="DRAW", seat=0, tiles=[0], time=0),
            dict(action="PLAY", seat=0, time=.6),
            dict(action="DRAW", seat=0, tiles=[1], time=1.8),
        ]
        labels = {"events":events, "config":{"seat":0}}
        frames = [(set(),set()) for _ in range(12)]
        turn = dict(frame=2, landing=4, exact=False, look=True, first=None,
                    hand=False, played="W1", expected={"hand":["W1","T2"]})
        rows = [{"board":{"hand":["T2"] if i in (4,7,8,9,10) else []}} for i in range(12)]
        result, = recovery(labels, [[0, 1, 0, 0]], frames, rows, [turn])
        self.assertEqual((result["restored"], result["frames_to_rest"]), (7,3))
        self.assertIsNone(result["full_reread"])
        self.assertIsNone(result["exact_next"])
        rows[7]["board"]["hand"] = []
        rows[8]["visible"] = ["T2"]
        second, = recovery(labels, [], frames, rows, [turn])
        self.assertIsNone(second["restored"])
        self.assertEqual(second["full_reread"], 8)

    def test_browser_late_response_is_counted_as_drop(self):
        from brain.vision.companion_v13.browser_report import summarize
        labels = dict(config={"seat":0}, video={"format":[1024,576,5],"frames":5},
                      events=[dict(action="PLAY",seat=3,code="W5",time=0,end=.2),
                              dict(action="DRAW",seat=0,time=.8)])
        cue = dict(kind="call", start=1, seat=3, tile="W5", requestedAt=0, generatedAt=350,
                   receivedAt=450, droppedAt=451)
        frames = [dict(i=i,at=200*i,ms=125,lens=False) for i in range(5)]
        data = dict(app="test",backend="test",clip="test",frames=frames,cues=[cue])
        report = summarize(data, labels)
        self.assertEqual((report["shown"], report["total"], report["unmatched"]), (0,1,[]))
        frames[1]["lens"] = True
        with self.assertRaisesRegex(ValueError, "disagree"):
            summarize(data, labels)

    def test_viewer_refuses_other_groups_and_unvalidated_recordings(self):
        from brain.vision.companion_v13.viewer import development_clips, source
        with tempfile.TemporaryDirectory() as tmp, patch.object(source, "HOME", Path(tmp).resolve()):
            path = Path(tmp)/"v13/selection/natural.json"
            path.parent.mkdir(parents=True)
            path.write_text('{"group":"dev","name":"natural","clip":"clip"}')
            self.assertEqual(development_clips(), {})
            path.write_text('{"group":"blind","name":"natural","clip":"clip"}')
            with self.assertRaisesRegex(ValueError, "selection"):
                development_clips()


class Results(unittest.TestCase):
    def test_no_samples_is_not_a_pass(self):
        from brain.vision.companion_v13.results import quality
        out = quality([])
        for key in ("false_rate", "b10_conditional", "action_recall", "no_shanten_loss_rate"):
            self.assertIsNone(out[key])

    def test_first_answer_not_replaced_by_later_better_answer(self):
        from brain.vision.companion_v13.results import first_quality
        turn = dict(first={"tile":"T7"}, discard="W2", best="W2", expected={}, illegal=False)
        options = dict(best="W2", choices=[dict(code="T7",distance=2,draws={"B5":1}),
                                           dict(code="W2",distance=1,draws={"W8":3})])
        with patch.object(scoring.metrics.lesson, "compare", return_value=options):
            self.assertEqual(first_quality(turn), dict(shanten_delta=1,ukeire_loss=2))

    def test_cannot_select_blind_subset(self):
        from brain.vision.companion_v13.results import collect
        with patch.object(trial, "roster") as roster:
            with self.assertRaisesRegex(ValueError, "cannot select"):
                collect("blind", ["example"])
            roster.assert_not_called()


class Deployment(unittest.TestCase):
    def test_direct_authenticated_transport_only(self):
        from brain.vision.companion_v13.mini import command
        from types import SimpleNamespace
        args = SimpleNamespace(alias="mini", socket="/tmp/session", host="example")
        argv = command(args, "./worker check")
        for flag in ("ProxyCommand=none", "ProxyJump=none", "StrictHostKeyChecking=yes"):
            self.assertIn(flag, argv)

    def test_fetch_rejects_foreign_members_and_duplicates(self):
        from brain.vision.companion_v13.mini import extract
        import io
        import tarfile

        def pack(names):
            result = io.BytesIO()
            with tarfile.open(fileobj=result, mode="w") as tar:
                for name in names:
                    entry = tarfile.TarInfo(name)
                    entry.size = 1
                    tar.addfile(entry, io.BytesIO(b"x"))
            return result.getvalue()

        expected = ["video.mp4", "frames.jsonl", "receipt.json"]
        with tempfile.TemporaryDirectory() as tmp:
            extract(pack(expected), Path(tmp))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), sorted(expected))
        for names in (expected[:1], ["../outside"], ["plan.json"], ["video.mp4"]*2):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                extract(pack(names), Path(tmp))

    def test_never_overwrite_a_local_recording(self):
        from brain.vision.companion_v13 import mini
        from threading import Event
        with tempfile.TemporaryDirectory() as tmp, patch.object(mini, "HOME", Path(tmp)):
            row = dict(clip="original", group="special")
            job = mini.job(row)
            job.mkdir(parents=True)
            studio.seal(job/"status.json", dict(state="running", done=2))
            (job/"part000000.mp4").write_bytes(b"original")
            ready = Event()
            ready.set()
            with self.assertRaisesRegex(ValueError, "taken over"):
                mini.reserve_and_install(row, Path(tmp), ready, Event())
            self.assertEqual((job/"part000000.mp4").read_bytes(), b"original")

    def test_returned_video_is_not_rendered_again(self):
        from brain.vision.companion_v13 import mini
        from threading import Event
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(mini, "HOME", Path(tmp)),
            patch.object(mini, "MINI", Path(tmp)/"remote"),
            patch.object(mini.generate, "JOBS", Path(tmp)),
        ):
            row = dict(name="claimed", clip="sample", group="special", frames=1)
            dest = mini.job(row)
            dest.mkdir(parents=True)
            mini.generate.write(dest/"status.json", dict(state="queued", done=0))
            stage = Path(tmp)/"return"
            stage.mkdir()
            outputs = {}
            for name in ("video.mp4", "frames.jsonl"):
                (stage/name).write_bytes(name.encode())
                outputs[name] = studio.sha(stage/name)
            studio.seal(stage/"receipt.json", dict(clip="sample", outputs=outputs))
            ready = Event()
            ready.set()
            mini.reserve_and_install(row, stage, ready, Event())
            self.assertEqual(studio.read(dest/"status.json")["renderer"], "mini")
            with patch.object(mini.generate, "work") as work:
                mini.generate.render(dest)
                work.assert_not_called()
            self.assertFalse((dest/"render-receipt.json").exists())

    def test_static_faces_pad_only_batch_and_discard_padding(self):
        from brain.vision.companion_v13.benchmark import StaticFaces
        import numpy as np
        from types import SimpleNamespace

        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(shape=[64,3,48,48])],
                                  run=lambda _, feed: [feed["in"][:,0,0,:28]])
        def setup(net, *args, **kwargs):
            net.session, net.name = session, "in"
        with patch("brain.vision.companion_v13.benchmark.OrtNet.__init__", setup):
            net = StaticFaces("test")
        net.setInput(np.ones((64,3,48,48), dtype=np.float32))
        net.setInput(np.full((12,3,48,48), 3, dtype=np.float32))
        self.assertTrue(np.all(net.image[12:] == 0))
        np.testing.assert_array_equal(net.forward(), np.full((12,28), 3))
        with self.assertRaises(ValueError):
            net.setInput(np.ones((9,3,48,48), dtype=np.float32))

    def test_static_finder_does_not_resize_small_proposals(self):
        from brain.vision.companion_v13.benchmark import StaticFinder
        from types import SimpleNamespace
        import numpy as np

        session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(shape=[1,3,576,1024])],
                                  run=lambda _, feed: [feed["in"]])
        def setup(net, *args, **kwargs):
            net.session, net.name = session, "in"
        with patch("brain.vision.companion_v13.benchmark.OrtNet.__init__", setup), \
                patch("brain.vision.companion_v13.benchmark.coreml_net") as dynamic:
            detector = StaticFinder("test")
            full = np.zeros(detector.shape, np.float32)
            roi = np.zeros((1,3,96,320), np.float32)
            detector.setInput(full)
            self.assertIs(detector.forward(), full)
            dynamic.assert_not_called()
            for _ in range(2):
                detector.setInput(roi)
                detector.forward()
                self.assertIs(dynamic.return_value.setInput.call_args.args[0], roi)
            dynamic.assert_called_once_with("test")
            detector.setInput(full)
            self.assertIs(detector.forward(), full)


if __name__ == "__main__":
    unittest.main()

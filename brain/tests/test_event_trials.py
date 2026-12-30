"""Negative admission tests. A fresh trial must carry its own complete receipts."""
import copy
import unittest

from brain.vision.tiles import event_trials as trials


class Admission(unittest.TestCase):
    def setUp(self):
        self.ref = dict(wall="1"*64, clip="a", cohort="A", group="stress", batch="stress",
                        rule="cs-v1", viewer=0, seed=1, input_sha256="2"*64,
                        observations=dict(verified=True, input_sha256="2"*64, tracks_sha256="3"*64),
                        turns=[dict(frame=7, ok=False), dict(frame=19, ok=False)])
        self.run = copy.deepcopy(self.ref)
        self.run["turns"][0].update(ok=True, status="局面与时点吻合", blocked="", source=5,
                                    segment=1, reported=10, wrong=False, unsafe=False)
        self.run.update(receipt="4"*64, prefix_checks=[True, True],
                        cuts={5:True, 10:True}, manual=False,
                        evidence=[dict(frame=5, segment=1, origin_segment=1, last_frame=5)])

    def accept(self):
        trials.validate([self.ref], [self.run])

    def test_complete(self):
        self.accept()

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            trials.validate([self.ref]*2, [self.run]*2)

    def test_derivative_and_training(self):
        for field in ("wall","parent_wall"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run[field] = "5"*64
                trials.validate([dict(self.ref,wall=self.run["wall"])], [self.run], excluded={"5"*64})
            self.run["wall"] = self.ref["wall"]

    def test_untriggered_stress_cannot_be_replaced(self):
        self.run.update(seed=9, triggered=True)
        self.ref["triggered"] = False
        with self.assertRaises(ValueError):
            self.accept()

    def test_cherry_pick(self):
        self.run["turns"].pop()
        with self.assertRaises(ValueError):
            self.accept()

    def test_video(self):
        self.run["input_sha256"] = "6"*64
        with self.assertRaises(ValueError):
            self.accept()

    def test_receipts(self):
        for k in ("receipt", "observations", "cuts"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                trials.validate([self.ref], [{a:b for a,b in self.run.items() if a!=k}])

    def test_future_or_changed_prefix(self):
        with self.assertRaises(ValueError):
            trials.validate([self.ref], [dict(self.run, cuts={5:False, 10:True})])
        with self.assertRaises(ValueError):
            trials.validate([self.ref], [dict(self.run, prefix_checks=[True,False])])
        self.run["evidence"][0]["last_frame"] = 6
        with self.assertRaises(ValueError):
            self.accept()
        self.run["evidence"][0]["last_frame"] = 5
        self.run["turns"][0]["source"] = 8
        with self.assertRaises(ValueError):
            self.accept()

    def test_segment_alias(self):
        self.run["evidence"][0]["origin_segment"] = 0
        with self.assertRaises(ValueError):
            self.accept()

    def test_tier_not_strict(self):
        self.run["turns"][0].update(tier="tier1_exact", status="局面不符")
        with self.assertRaises(ValueError):
            self.accept()

    def test_manual(self):
        self.run["manual"] = True
        with self.assertRaises(ValueError):
            self.accept()


class Archive(unittest.TestCase):
    def test_training_and_capture_covered(self):
        games = trials.audit.load_baseline()
        result = trials.exclusion(games)
        self.assertEqual(len(set(result["walls"])), result["count"])
        self.assertTrue(all(g["wall"] in result["walls"] for g in games))
        split = trials.audit.read(trials.BUILD / "07-perception/trained_walls.json")
        for field in ("train_walls", "calibration", "validation", "group_a_walls"):
            self.assertTrue(set(split[field]) <= set(result["walls"]))

    def test_segment_reset_with_reused_number(self):
        facts = [dict(segment=3, reset=f==2) for f in range(4)]
        message = dict(hand_candidate=dict(segment=3, first_frame=1, frame=3))
        with self.assertRaises(ValueError):
            trials.check_evidence({3:message}, facts)

    def test_every_switch_combination(self):
        self.assertEqual(len(set(trials.ARMS.values())), 8)
        for switch in trials.d.FEATURES:
            self.assertIn((switch,), trials.ARMS.values())

    def test_committed_summary_when_available(self):
        evidence = trials.ROOT/"brain/evidence/vision-event-recovery"
        if not (evidence/"summary.json").exists():
            self.skipTest("run event_trials first")
        summary = trials.audit.read(evidence/"summary.json")
        ablation = trials.audit.read(evidence/"ablation.json")
        candidate = summary["v22_candidate"]
        self.assertEqual(candidate, ablation["results"][summary["selected"]])
        self.assertEqual(candidate, ablation["results"]["v22_candidate"])
        self.assertFalse(candidate["reject"])
        self.assertEqual(trials.versions(), ablation["implementation"])
        ref = trials.audit.by_wall(trials.audit.load_baseline())
        self.assertEqual(set(ref), {g["wall"] for g in summary["rounds"]})
        checks = {(c["seed"],c["cut"]) for c in summary["prefixes"]
                  if c["passed"] is True and c["suffix"] == 8}
        expected = set()
        for g in summary["rounds"]:
            old = ref[g["wall"]]
            self.assertEqual([t["frame"] for t in old["turns"]],
                             [t["frame"] for t in g["turns"]])
            for x,t in zip(old["turns"],g["turns"],strict=True):
                self.assertEqual(t["v21"],x["ok"])
                if x["ok"]:
                    self.assertTrue(t["ok"])
                    self.assertEqual(t["source"],x["source"])
                elif t["ok"]:
                    expected.update((g["seed"], t[key]) for key in ("source","reported"))
        self.assertEqual(checks, expected)
        self.assertEqual(len(checks), len(summary["prefixes"]))
        self.assertEqual(len(checks), candidate["all"]["cuts"])
        self.assertEqual(len(summary["rounds"]),170)
        for group,(rounds,total) in trials.GROUPS.items():
            subset = [r for r in summary["rounds"] if r["group"]==group]
            turns = [t for r in subset for t in r["turns"]]
            self.assertEqual((len(subset),len(turns)),(rounds,total))
            self.assertEqual(sum(t["ok"] for t in turns),candidate["groups"][group]["auto_ok"])

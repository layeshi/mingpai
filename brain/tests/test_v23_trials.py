"""V23.4 fail-closed admission, inference and archived same-clip checks."""
from copy import deepcopy
import hashlib
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from brain.vision.tiles import v23_trials as v
from brain.tests import test_event_trials as previous

p = v.vision


class Admission(unittest.TestCase):
    # Use exactly the frozen V22 pair, with V23 admission at every call site.
    def setUp(self):
        previous.Admission.setUp(self)

    def reject(self, **kwargs):
        with self.assertRaises(ValueError):
            v.validate([self.ref],[self.run],**kwargs)

    def test_complete_receipt(self):
        v.validate([self.ref],[self.run])

    def test_01_duplicate_wall(self):
        with self.assertRaises(ValueError):
            v.validate([self.ref]*2,[self.run]*2)

    def test_02_derived_view(self):
        self.run["parent_wall"] = "5"*64
        self.reject(excluded={"5"*64})

    def test_03_replacing_untriggered_stress(self):
        self.ref.update(triggered=False)
        self.run.update(triggered=True,seed=9)
        self.reject()

    def test_04_dropped_deadline(self):
        self.run["turns"].pop()
        self.reject()

    def test_05_video_changed(self):
        self.run["input_sha256"] = "6"*64
        self.reject()

    def test_06_incomplete_receipt(self):
        for key in ("receipt","observations","cuts"):
            value = self.run.pop(key)
            self.reject()
            self.run[key] = value

    def test_07_future_or_inconsistent_prefix(self):
        self.run["cuts"][5] = False
        self.reject()
        self.run["cuts"][5] = True
        self.run["evidence"][0]["last_frame"] = 6
        self.reject()

    def test_08_segment_alias(self):
        self.run["evidence"][0]["origin_segment"] = 2
        self.reject()

    def test_09_decision_only(self):
        self.run["turns"][0]["decision_only"] = True
        self.reject()

    def test_10_manual(self):
        self.run["turns"][0]["assisted"] = True
        self.reject()

    def test_11_training_or_calibration_in_independent_set(self):
        key = self.ref["wall"]
        for cohort in ("A","B","C"):
            self.ref["cohort"] = self.run["cohort"] = cohort
            with self.subTest(cohort=cohort), self.assertRaisesRegex(ValueError,"training"):
                v.validate([self.ref],[self.run],training={key},heldout={key} if cohort=="C" else set())
        # Identical training input permitted only for C regression.
        v.validate([self.ref],[self.run],training={key})
        ref = v.audit.load_baseline()
        m = p.metadata(v.STRIP)
        m["v07_train"][0] = m["group_b"][0]
        with patch.object(p,"metadata",return_value=m),self.assertRaises(ValueError):
            v.partitions(ref)


class Inference(unittest.TestCase):
    def test_inference_does_not_import_training_or_torch(self):
        code = """import sys
from brain.vision.tiles import v23_perception as p
import numpy as np
p.cv2.setNumThreads(1)
for name in (p.STRIP,p.ACTION):
    net=p.Network(name)
    x=np.zeros(net.meta['input_shape'],np.uint8)
    net.forward(x)
    assert len(net.ms)==1 and net.ms[0]>0
assert 'torch' not in sys.modules and not any('train_v23' in k for k in sys.modules)
"""
        subprocess.run([sys.executable,"-B","-c",code],cwd=v.ROOT,check=True)

    def test_reject_bad_layout_and_missing_or_uncertain_slot(self):
        net = p.Network(v.STRIP)
        for layout in net.meta["layout"]:
            n = 4 if layout=="quad_4" else 3
            logits = np.zeros(5)
            logits[net.meta["layout"].index(layout)] = 15
            slots = np.zeros((4,28))
            slots[:n,0] = 45
            slots[n:,27] = 45
            with patch.object(net,"forward",return_value=(logits,slots)):
                self.assertEqual(net.strip(None,n)["accepted"],layout in ("triple_3","quad_4"))
                slots[1] = 0
                self.assertFalse(net.strip(None,n)["accepted"])
                slots[1,27] = 45
                self.assertFalse(net.strip(None,n)["accepted"])

    def test_action_route_confidence_contact_and_masking(self):
        net = p.Network(v.ACTION)
        heads = [np.zeros(n) for n in (5,7,5,5,1)]
        with patch.object(net,"forward",return_value=heads):
            self.assertIsNone(net.action(None,12))
            for z,i in zip(heads,(3,2,2,3)):
                z[i] = 50
            heads[4][0] = .5
            self.assertEqual(net.action(None,12)["contact"],8)
            heads[2][1] = 80
            self.assertIsNone(net.action(None,12))
        im = np.zeros((100,150,3),np.uint8)
        tiles = [dict(quad=[[10,10],[39,10],[39,59],[10,59]])]
        before = p.masks(im,tiles)
        im[10:60,10:40] = (80,140,180)
        np.testing.assert_array_equal(before,p.masks(im,tiles))

    def test_reset_clears_window(self):
        model = p.Perception((v.ACTION,))
        with patch.object(model.nets[v.ACTION],"action",return_value=None) as invoke:
            for f in range(14):
                model.step(dict(tiles=[],segment=1,frame=f,reset=f==5),np.zeros((72,96,3),np.uint8))
                self.assertEqual(invoke.call_count,int(f==13))

    def test_geometry_requires_independent_peaks(self):
        quad = np.float32([[0,0],[12,0],[12,16],[0,16]])
        q = [quad+[x,0] for x in (0,12,24)]
        self.assertIsNotNone(p.upright(q,2,(60,60,3)))
        for bad in (q[:2],[q[0],q[0],q[2]],q+[q[0],q[2]]):
            self.assertIsNone(p.upright(bad,2,(60,60,3)))


class Proofs(unittest.TestCase):
    def setUp(self):
        self.src = dict(frame=0,seat=2,key="play-14",type="play",id=14,codes=["W4"])
        self.next = dict(frame=7,seat=3,key="play-16",type="play",id=16,codes=["T1"])
        self.state = dict(actions=[self.src,self.next],active=[0,1,2,3])
        self.rows = [dict(frame=i,segment=1,conflicts=False,packs=[],occupied=set(),empty=[],
                          reads={},clear_ids=set(),items=[],reset=False,public={}) for i in range(9)]
        self.rows[2]["empty"].append((14,"W4",0))
        self.group = dict(frame=6,first_frame=5,seat=3,codes=["W3","W4","W5"],ids=[14,15,17],
                          aligned=2,accepted=True,layout="triple_3",slot_min=.98,layout_p=.99)

    def proof(self,used=()):
        return p.supplement(self.rows[:8],self.state,self.group,used)

    def test_direction_native_priority_and_unique_consumption(self):
        self.assertEqual(self.proof()["payload"]["rules"],["cs-v1"])
        self.assertIsNone(self.proof({"play-14"}))
        self.src["seat"] = 1
        self.assertIsNone(self.proof())
        self.src["seat"] = 2
        self.rows[7]["packs"] = [dict(seat=3)]
        self.assertIsNone(self.proof())
        self.rows[7]["packs"] = []
        self.state["actions"].insert(0,dict(type="set",seat=3))
        self.assertIsNone(self.proof())

    def test_slot_id_code_reoccupation_and_alignment(self):
        self.rows[2]["empty"] = [(13,"W4",0),(14,"B4",0)]
        self.assertIsNone(self.proof())
        self.rows[2]["empty"] = [(14,"W4",0)]
        self.rows[5]["occupied"].add((14,"W4"))
        self.assertIsNone(self.proof())
        self.rows[5]["occupied"].clear()
        self.group["aligned"] = 1
        self.assertIsNone(self.proof())
        self.group["aligned"] = 2
        for field,value in (("layout","split_two_groups"),("slot_min",.89),("layout_p",.94),
                            ("ids",[14,15,14]),("ids",[14,15,17,17])):
            with self.subTest(field=field):
                self.assertIsNone(p.supplement(self.rows[:8],self.state,
                    dict(self.group,**{field:value}),set()))

    def test_late_native_releases_source_before_core_recheck(self):
        model = p.Perception(())
        for f in (5,6):
            model.strips[f] = [dict(self.group,frame=f)]
        states = [(0,dict(self.state,actions=[self.src])),(7,self.state)]
        native = dict(kind="claim_origin_resolved",target_key="set-1-8",
                      payload=dict(source=dict(key="play-14")))
        base = {8:dict(revisions=[native])}
        patch = p.revisions(model,self.rows,states,base,(v.STRIP,))
        combined = v.d.combine(patch,{"native":base},("native",))
        temporary = combined[7]["revisions"][0]
        revoke,original = combined[8]["revisions"]
        self.assertEqual(original,native)
        self.assertEqual(revoke["kind"],"revoke")
        self.assertEqual(revoke["payload"]["revision_id"],temporary["revision_id"])
        self.assertEqual(revoke["basis"]["reason"],"native_priority")

    def test_action_only_requires_complete_direct_native_group(self):
        event = dict(type="set",key="set-1-6",frame=6,pack=1,seat=3,pending=True,
                     codes=self.group["codes"],ids=self.group["ids"])
        self.state["actions"] = [self.src,event]
        motion = dict(kind="claim_river_to_meld",seat=3,source="river",target="meld",contact=1)
        for i,c in zip(event["ids"],event["codes"]):
            self.rows[6]["public"][i] = dict(zone="meld",seat=3,code=c,state="clear")
        def prove():
            return p.confirm_native(self.rows[:7],self.state,event,set(),[motion])
        self.assertEqual(prove()["basis"]["model"],v.ACTION)
        self.rows[6]["public"][14]["inferred_link"] = True
        self.assertIsNone(prove())
        self.rows[6]["public"].pop(14)
        self.assertIsNone(prove())

    def test_motion_must_agree_with_vacancy_and_receiver(self):
        self.state["actions"].pop()
        a = dict(kind="claim_river_to_meld",seat=3,source="river",target="meld",contact=1)
        check = lambda x:p.supplement(self.rows[:8],self.state,self.group,set(),x)
        self.assertIsNotNone(check(a))
        for change in (dict(seat=2),dict(source="hand"),dict(contact=7),dict(kind="hu")):
            self.assertIsNone(check(dict(a,**change)))

    def test_competing_same_face_requires_custody_then_revocation(self):
        self.src["seat"] = 0
        self.group["codes"] = ["W4"]*3
        model = p.Perception(())
        for f in (5,6):
            model.strips[f] = [dict(self.group,frame=f)]
        self.rows[7]["items"] = [dict(id=44,code="W4",zone="hand")]
        states = [(0,dict(self.state,actions=[self.src])),(7,self.state)]
        self.rows.append(dict(self.rows[-1],frame=9,clear_ids=set()))
        def run():
            return p.revisions(model,self.rows,states,{},(v.STRIP,))
        self.assertFalse(run())
        self.rows[8]["clear_ids"].add((44,"W4"))
        result = run()
        self.assertEqual(list(result),[8,9])
        self.assertEqual(result[9]["revisions"][0]["kind"],"revoke")
        self.assertEqual(result[9]["revisions"][0]["payload"]["revision_id"],
                         result[8]["revisions"][0]["revision_id"])


class Archive(unittest.TestCase):
    def test_training_only_gain_and_combination_cannot_bypass_single_switches(self):
        report = v.audit.read(v.ROOT/"brain/evidence/vision-v23/ablation.json")
        clean = report["results"][v.CORE]
        rows = {n:deepcopy(clean) for n in (v.CORE,v.S,v.A,v.BOTH)}
        rows[v.S]["all"]["auto_ok"] += 1
        self.assertEqual(v.choose(rows),v.CORE)
        for n in (v.S,v.A,v.BOTH):
            rows[n]["unseen"]["delta_vs_core"] = 2 if n==v.BOTH else 1
            rows[n]["unseen"]["auto_ok"] += rows[n]["unseen"]["delta_vs_core"]
        self.assertEqual(v.choose(rows),v.BOTH)
        rows[v.A]["all"]["frame_audit"]["allowed_error"] = 1
        self.assertEqual(v.choose(rows),v.S)
        self.assertIn("single_switch_rejected",rows[v.BOTH]["reject"])

    def test_all_gates_independently_block_promotion(self):
        folder = v.ROOT/"brain/evidence/vision-v23"
        report = v.audit.read(folder/"ablation.json")
        base = report["results"][v.CORE]
        self.assertEqual(v.eligible(base),["no_unseen_gain"])
        base["unseen"]["delta_vs_core"] = 1
        self.assertFalse(v.eligible(base))
        for field in ("wrong_or_late","unpaused_public_error","false_correction",
                      "lost_v23_core_turns","replaced_v23_core_turns","changed_after_report",
                      "unverified_transfers","wrong_removal_frames","stable_error","allowed_error",
                      "fixed_failed","fixed_blocked","cuts","prefix_invariance_check"):
            case = deepcopy(base)
            data = case["all"]
            if field in data["frame_audit"]:
                data = data["frame_audit"]
            data[field] = False if field=="prefix_invariance_check" else 1
            with self.subTest(field=field):
                self.assertTrue(v.eligible(case))

    def test_six_arms_exact_inputs_and_new_turn_cuts(self):
        folder = v.ROOT/"brain/evidence/vision-v23"
        report = v.audit.read(folder/"ablation.json")
        summary = v.audit.read(folder/"summary.json")
        split,excluded = v.partitions(v.audit.load_baseline())
        self.assertEqual(v.versions(),report["implementation"])
        self.assertEqual(set(report["arms"]),set(v.ARMS))
        self.assertEqual(report["partitions"],split)
        self.assertTrue(all(not any(m["independent_intersection"].values())
                            for m in split["models"].values()))
        self.assertEqual(v.audit.read(folder/"excluded-walls.json"),excluded)
        self.assertEqual((excluded["prior"],excluded["overlap"],excluded["count"]),(326,20,326))
        self.assertEqual(summary["implementation_sha256"],
                         v.d.sha(v.d.wire(sorted(report["implementation"].items()))))
        for key in ("implementation_sha256","excluded_sha256_lf"):
            self.assertIn(summary[key],(folder/"blind-prereg.md").read_text())
        self.assertEqual(hashlib.sha256(("\n".join(excluded["walls"])+"\n").encode()).hexdigest(),
                         summary["excluded_sha256_lf"])
        self.assertEqual(len({r["wall"] for r in report["rounds"]}),170)
        self.assertEqual(report["results"][v.choose(report["results"])],summary["v23_candidate"])
        self.assertEqual(report["results"]["v23_candidate"],summary["v23_candidate"])
        self.assertEqual(len(set(report["fixed_unstable"]["frames"])),30)
        for n in v.ARMS:
            m = report["results"][n]
            self.assertEqual(m["all"]["frame_audit"]["frames"],97692)
            self.assertEqual(m["all"]["turns"],796)
            self.assertEqual(m["regular"]["fixed_paused"]["anchors"],86)
            self.assertEqual((m["C_heldout_24"]["games"],m["C_train_cal"]["games"]),(24,106))
            self.assertEqual(m["C"]["auto_ok"],m["C_heldout_24"]["auto_ok"]+m["C_train_cal"]["auto_ok"])
            cuts = {(x["clip"],c["cut"]) for x in report["prefix_checks"]
                    for k,c in x["checks"].items() if k==n and c["passed"] and c["suffix"]==8
                    and x["clip"]!=c["donor"]}
            expected = set()
            for r in report["rounds"]:
                g = r["games"][r["aliases"][n]]
                for t,b in zip(g["turns"],r["games"]["v21"]["turns"],strict=True):
                    if t["ok"] and not b["ok"]:
                        expected.update((g["clip"],t[k]) for k in ("source","reported"))
            self.assertEqual(cuts,expected)
        self.assertTrue(all(x==[1,1] for x in summary["perception"]["race"].values()))
        self.assertEqual(summary["perception"]["t7"]["b7_raw"],0)
        self.assertEqual(summary["perception"]["t7"]["f243_t7"],3)
        self.assertEqual(len(summary["perception"]["unlocated"]),4)
        for row in report["rounds"]:
            if row["seed"]==3660753:
                for arm in (v.S,v.BOTH):
                    self.assertFalse(any(r["payload"].get("supplement") and r["payload"]["seat"]==3
                        for r in row["games"][row["aliases"][arm]]["corrections"]))
            if row["seed"]==3071183:
                for arm in (v.CORE,v.S,v.A,v.BOTH):
                    game = row["games"][row["aliases"][arm]]
                    self.assertTrue(next(t for t in game["turns"] if t["frame"]==575)["ok"])
                    self.assertIn("set-1001-542",[r["target_key"] for r in game["corrections"]])

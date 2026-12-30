"""Causal tests for the standalone core, including ambiguous negative cases."""
import csv
from copy import deepcopy
import unittest
from unittest.mock import patch

from brain.vision.tiles import v23_decode as core


def play(f, seat, tid, code):
    return dict(type="play", frame=f, key=f"play-{tid}", seat=seat, codes=[code], id=tid)


def fact(f):
    return dict(frame=f, segment=1, empty=[], occupied=set(), flip=[], items=[], updates=[],
                public={}, carried=[], reads={}, conflicts=False, turn="observing", hand=None,
                rows={}, questions=set())


def pack(f,seat,n,code):
    return dict(type="set", key=f"set-2-{f}", frame=f, seat=seat, codes=[code]*n,
                ids=list(range(30,30+n)), pack=2)


class ExitTests(unittest.TestCase):
    def fixture(self,start=16):
        a,b = play(0,2,21,"W1"), play(36,0,99,"B3")
        e = dict(key="exit",seat=3,start=start,frame=start+2,kind="unknown")
        rows = [fact(f) for f in range(37)]
        for h in rows:
            h["occupied"].add((21,"W1"))
            if start<h["frame"]<=start+2:
                h["flip"].append(3)
        return rows,dict(actions=[a,b],active=[0,1,2,3],exits=[e])

    def test_no_backdating_and_no_source(self):
        rows,state = self.fixture()
        self.assertIsNone(core.seat_exit(rows[:-1],state,{}))
        r = core.seat_exit(rows,state,{})
        self.assertEqual("self_hu_exit_resolved",r["kind"])
        self.assertEqual((18,36),(r["occurred_frame"],r["evidence_frame"]))
        self.assertNotIn("source",r["payload"])
        self.assertEqual(["play-21","play-99"],r["invalidated_by"])
        self.assertIsNone(core.seat_exit(rows,state,{"exit":3}))

    def test_occupied_is_not_enough_for_an_immediate_response(self):
        rows,state = self.fixture(7)
        self.assertIsNone(core.seat_exit(rows,state,{}))

    def test_contradictions(self):
        for kind in ("taken","blind","empty","wrong_seat","no_flip","other_exit","inactive"):
            with self.subTest(kind=kind):
                rows,state = self.fixture()
                if kind=="taken":
                    state["actions"][0]["taken"]="pung"
                elif kind=="blind":
                    for h in rows[10:15]:
                        h["occupied"].clear()
                elif kind=="empty":
                    rows[13]["empty"].append((21,"W1",1))
                elif kind=="wrong_seat":
                    state["actions"][1]["seat"]=1
                elif kind=="no_flip":
                    rows[17]["flip"].clear()
                elif kind=="inactive":
                    state["active"].remove(3)
                else:
                    state["exits"].append(dict(state["exits"][0],seat=1))
                self.assertIsNone(core.seat_exit(rows,state,{}))

    def test_exposed_hand_rechecks_only_the_same_track(self):
        rows,state = self.fixture()
        state["exits"][0]["kind"]="hu"
        state["active"].remove(3)
        for h in rows[-3:]:
            h["rows"][3] = list(range(12,21))
        questions = {15:24,42:25}
        self.assertEqual([15],[c["id"] for c in core.exposed_checks(rows,state,questions,{})])
        rows[-2]["rows"][3].reverse()
        self.assertFalse(core.exposed_checks(rows,state,questions,{}))


class ClaimTests(unittest.TestCase):
    def test_upgrade_requires_independent_turn_and_one_parent(self):
        p = pack(2,1,3,"B1")
        u = dict(pack(35,1,4,"B1"),type="change")
        confirmed = fact(35)
        confirmed["updates"] = [dict(kind="pack_upgraded",pack=2),
            dict(kind="fourth_checked",pack=2,observation={"id":33},first_frame=34)]
        actions = [p,play(7,1,99,"B5"),play(16,0,88,"W6"),u]
        origin = {p["key"]:"play-1"}
        def run(a,known=origin):
            return list(core.fourth([confirmed],a,known))
        (r,) = run(actions)
        self.assertEqual("upgrade_origin_inherited",r["kind"])
        self.assertEqual("play-1",r["payload"]["origin"])
        self.assertNotIn("source",r["payload"])
        self.assertEqual([],run([p,u]))
        self.assertEqual([],run(actions,{}))
        self.assertEqual([],run([*actions[:-1],dict(u,seat=3)]))
        self.assertEqual([],run([*actions[:-1],dict(u,codes=["W2"]*4)]))
        self.assertEqual([],run([*actions[:-1],dict(u,ids=[1,2,3,3])]))
        self.assertEqual([],run([*actions[:-1],dict(u,pack=7)]))

    def test_carried_origin_needs_unique_slot_row_and_two_empties(self):
        e = pack(27,1,3,"T8")
        state = dict(actions=[play(0,1,1,"W1"),e],active=[0,1,3])
        rows = [fact(f) for f in range(29)]
        for h in rows[13:15]:
            h["carried"].append(dict(id=8,origin=12,frame=h["frame"],rows=[3],
                                     state="clear_empty",cloth=True))
        for h in rows[16:]:
            for i in e["ids"][:3 if h["frame"]>=27 else 1]:
                h["public"][i] = dict(id=i,zone="meld",seat=1,code="T8",state="clear")
        r = core.late_origin(rows,state,e,set())
        self.assertEqual("play-8",r["payload"]["source"]["key"])
        self.assertEqual(28,r["evidence_frame"])
        self.assertIsNone(core.late_origin(rows[:-1],state,e,set()))
        self.assertIsNone(core.late_origin(rows,state,e,{"play-8"}))
        for mode in ("occluded","other_row","ambiguous","wrong_turn"):
            with self.subTest(mode=mode):
                sample = deepcopy(rows)
                st = deepcopy(state)
                if mode=="occluded":
                    sample[13]["carried"][0]["state"]="occluded"
                elif mode=="wrong_turn":
                    st["active"].insert(2,2)
                else:
                    for h in sample[13:15]:
                        if mode=="ambiguous":
                            h["carried"].append(dict(h["carried"][0],id=9))
                        else:
                            h["carried"][0]["rows"]=[2]
                self.assertIsNone(core.late_origin(sample,st,e,set()))

    def test_expiration_requires_full_ttl_and_physical_continuity(self):
        end = core.PUBLIC_MS//200
        rows = [fact(f) for f in range(end+2)]
        x,y = play(0,1,7,"W7"),play(19,2,8,"B2")
        state = dict(actions=[x,y],active=[0,1,2,3])
        for h in rows[:-1]:
            h["items"].append(dict(zone="river",seat=1,code="W7",id=7,frame=0))
        for h in rows[:20]:
            h["occupied"].add((7,"W7"))
        for h in rows[:2]:
            h["reads"][7]=(1,"W7",True,1,[0,1,0,0])
        rows[-1]["turn"]="ready"
        self.assertEqual("play-7",core.retention(rows,state)["retained"]["key"])
        rows[-2]["items"].clear()
        self.assertIsNone(core.retention(rows,state))
        rows[-2]["items"]=rows[-3]["items"]
        rows[10]["empty"].append((7,"W7",1))
        self.assertIsNone(core.retention(rows,state))


class RealInput(unittest.TestCase):
    def test_prefix_uses_direct_readings_without_weights(self):
        if not (core.trials.BUILD/"01-baseline/baseline.json").is_file():
            self.skipTest("sealed development recordings unavailable")
        source = next(s for cohort,s,_,_ in core.cw.recordings() if cohort=="A")
        with patch.object(core.cv2.dnn,"readNetFromONNX",side_effect=AssertionError("network loaded")):
            books,seals,aliases,*_ = core.predict(core.d.pictures(source,5),["v22",core.FULL])
        self.assertEqual(6,len(seals[aliases[core.FULL]]))
        self.assertEqual(books["v22"],books[aliases[core.FULL]])

    def test_sparse_controls(self):
        if not (core.trials.BUILD/"01-baseline/fault-pairs.json").is_file():
            self.skipTest("sparse observations unavailable")
        result = core.d.faults()
        self.assertEqual((18,18,0),(result["total"],result["controls"],result["false_correction"]))


class Acceptance(unittest.TestCase):
    def test_sealed_artifacts_when_available(self):
        folder = core.ROOT/"build/v23/03-core"
        path = folder/"v23_core_turns.csv"
        if not path.is_file():
            self.skipTest("run the offline ablation first")
        report = core.audit.read(folder/"ablation.json")
        self.assertFalse(report["errors"])
        self.assertEqual(60,report["zero_revisions"]["streams"])
        self.assertEqual(0,report["zero_revisions"]["mismatches"])
        self.assertEqual(30,len(set(report["fixed_unstable"]["frames"])))
        self.assertEqual(10,report["continuity"]["midgame_rejected"])
        self.assertEqual(0,report["continuity"]["released"])
        with path.open(encoding="utf-8-sig",newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(796,len(rows))
        self.assertEqual(170,len({r["wall"] for r in rows}))
        self.assertEqual(796,len({(r["wall"],r["frame"]) for r in rows}))
        archive = core.audit.read(core.ROOT/"brain/evidence/vision-event-recovery/summary.json")
        old = {(g["wall"],str(t["frame"])):t for g in archive["rounds"] for t in g["turns"]}
        checks = set()
        for item in report["prefix_checks"]:
            for arm,result in item["checks"].items():
                self.assertTrue(result["passed"])
                self.assertEqual(result["suffix"],8)
                self.assertNotEqual(result["donor"],item["clip"])
                checks.add((arm,item["clip"],result["cut"]))
        for arm in core.ARMS:
            stats = report["results"][arm]["all"]
            self.assertEqual(sum(int(r[arm]) for r in rows),stats["auto_ok"])
            self.assertEqual(stats["frame_audit"]["frames"],97692)
            for field in ("wrong_or_late","unpaused_public_error","false_correction",
                          "unverified_transfers","changed_after_report"):
                self.assertEqual(stats[field],0,(arm,field))
            if arm=="v21":
                continue
            self.assertEqual(427,stats["retained_v22"])
            for field in ("wrong_removal_frames","stable_error","allowed_error","fixed_failed"):
                self.assertEqual(stats["frame_audit"][field],0,(arm,field))
        for r in rows:
            v22 = old[r["wall"],r["frame"]]
            if v22["ok"]:
                self.assertEqual("1",r[core.FULL])
                self.assertEqual(v22["input"],r["view_sha256"])
                self.assertEqual(v22["source"],int(r["source"]))
                self.assertEqual(v22["reported"],int(r["reported"]))
            if r[core.FULL]=="1" and not v22["ok"]:
                self.assertLessEqual(int(r["source"]),int(r["frame"]))
                for k in ("source","reported"):
                    self.assertIn((core.FULL,r["clip"],int(r[k])),checks)


if __name__=="__main__":
    unittest.main()

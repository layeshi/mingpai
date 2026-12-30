"""Public constraints and causal V22A regressions. No referee in the decoder."""

import unittest

from brain.vision.tiles import event_decode as decode
from brain.vision.tiles import lesson
from brain.vision.tiles import public_rules as rules


class Rules(unittest.TestCase):
    def test_consumption_is_by_key(self):
        river = {"old": (1, "W1"), "last": (3, "W1")}
        row = ["W1"] * 3
        check = rules.claim
        self.assertEqual(check("cs-v1", river, "last", 0, row).status, "unknown")
        self.assertEqual(
            check("cs-v1", river, "last", 0, row, taken=True).status, "pass"
        )
        self.assertEqual(
            check("cs-v1", river, "old", 0, row, taken=True).status, "conflict"
        )
        self.assertEqual(
            check("cs-v1", river, "last", 0, row, taken=True, consumed={"last"}).status,
            "conflict",
        )
        self.assertEqual(len(river), 2)
        self.assertEqual(
            rules.upgrade((0, row), 0, row + ["W1"], "old").status, "conflict"
        )
        self.assertEqual(rules.upgrade((0, row), 0, row + ["W1"]).status, "pass")
        self.assertEqual(rules.upgrade(None, 0, ["W1"] * 4).status, "unknown")

    def test_regional_chow(self):
        for rule, src, codes, ok in (
            ("cs-v1", 3, ["W2", "W1", "W3"], True),
            ("cs-v1", 1, ["W2", "W1", "W3"], False),
            ("cs-v1", 3, ["W2", "B1", "W3"], False),
            ("cs-v1", 3, ["W2", "W4", "W1"], False),
            ("sc-v1", 3, ["W2", "W1", "W3"], False),
        ):
            result = rules.claim(rule, {"p": (src, "W1")}, "p", 0, codes, taken=True)
            self.assertEqual(result.status, "pass" if ok else "conflict")
            self.assertTrue(result.reason)

    def test_b10(self):
        # Exercise the compiled lesson.cpp and regional::appendDiscards.
        hand = ["W1", "W1", "W2", "T3", "T4", "T5", "W6", "W7", "W8", "B4", "B6"]
        for rule, lack, group, river, ok in (
            ("sc-v1", "T", ["B1"] * 3, [], True),
            ("sc-v1", "B", ["B1"] * 3, [], False),
            ("sc-v1", "T", ["B1", "B2", "B3"], [], False),
            ("cs-v1", "", ["B1", "B2", "B3"], [], True),
            ("cs-v1", "", ["B1"] * 4, [], False),
            ("sc-v1", "T", ["B1"] * 4, ["B1"], False),
            ("sc-v1", "T", ["B1"] * 4, [], True),
        ):
            v = {
                "rule": rule,
                "missing": lack,
                "hand": hand,
                "rivers": [[], river, [], []],
                "melds": [[group], [], [], []],
            }
            self.assertEqual(rules.validate(**v).status == "pass", ok)
            if not ok:
                with self.assertRaises(ValueError):
                    lesson.compare(v)
            else:
                options = lesson.compare(v)["choices"]
                self.assertEqual(
                    {o["code"] for o in options},
                    {c for c in hand if c.startswith(lack)},
                )

    def test_regional_next(self):
        self.assertEqual(rules.rotation(1, 3, [0, 1, 3]).status, "pass")
        self.assertEqual(rules.rotation(1, 2, [0, 1, 3]).status, "conflict")
        self.assertEqual(rules.rotation(1, 3, [0, 1, 2, 3]).status, "unknown")
        self.assertEqual(rules.rotation(1, 1, [1]).status, "conflict")
        self.assertEqual(
            rules.exit_seat("sc-v1", 1, 2, 3, [0, 1, 2, 3], False).status, "unknown"
        )
        self.assertEqual(
            rules.exit_seat("sc-v1", 1, 2, 3, [0, 1, 2, 3], True).status, "pass"
        )
        self.assertEqual(
            rules.exit_seat("cs-v1", 1, 2, 3, [0, 1, 2, 3], True).status, "conflict"
        )


def row(f, seat=None):
    items = []
    changes = []
    if seat is not None:
        item = {
            "id": f + 10,
            "seat": seat,
            "zone": "river",
            "code": "W1",
            "frame": f,
            "ms": 200 * f,
        }
        items.append(item)
        changes.append(dict(item, kind="discard"))
    return {
        "frame": f,
        "t_ms": 200 * f,
        "segment": 1,
        "tiles": [],
        "changes": changes,
        "memory": {
            "items": items,
            "updates": [],
            "packs": [],
            "turn": {"state": "observing"},
        },
    }


def play(rows):
    return decode.ledger([decode.wire(r) for r in rows])


class Branches(unittest.TestCase):
    def test_beam_does_not_infer_by_elimination_of_unseen_branches(self):
        a = decode.branch("a", rules.passed("ok"), ["frame", "frame"], {"id": 1})
        b = decode.branch("b", rules.unknown("partial"))
        self.assertEqual(a["support"], ["frame"])
        for width in decode.WIDTHS:
            winner, kept, pruned = decode.choose([a, b], width)
            self.assertIsNone(winner)
            self.assertEqual(len(kept), min(width, 2))
            self.assertEqual(bool(pruned), width == 1)
        with self.assertRaises(ValueError):
            decode.choose([a], 3)
        d = decode.LocalDecoder(1)
        d.now = {"frame": 1}
        self.assertIsNone(d.consider("family", "key", [a, b], 0))
        d.now = {"frame": 2}
        self.assertIsNone(d.consider("family", "key", [a], 0))
        self.assertFalse(d.deltas)

    def test_continuity_and_seat_oscillation(self):
        p = {
            "start": 1,
            "frame": 5,
            "id": 3,
            "code": "B4",
            "segment": 7,
            "from_seat": 2,
            "seat": 0,
        }
        rows = [
            {"frame": i + 1, "segment": 7, "reads": {3: [s, "B4", True]}}
            for i, s in enumerate((2, 2, None, 0, 0))
        ]
        self.assertTrue(decode.continuous(rows, p))
        self.assertFalse(decode.continuous(rows[1:], p))
        rows[-1]["reads"][3][0] = 2
        self.assertFalse(decode.continuous(rows, p))
        rows[-1]["reads"][3] = [0, "B4", False]
        self.assertFalse(decode.continuous(rows, p))
        rows[-1]["reads"].clear()
        self.assertFalse(decode.continuous(rows, p))

    def test_long_interval_without_flip_stays_unknown(self):
        d = decode.LocalDecoder()
        d.now = {"frame": 31, "segment": 1}
        d.actions = [
            {"type": "play", "key": "a", "frame": 0, "seat": 1},
            {"type": "play", "key": "b", "frame": 31, "seat": 3},
        ]
        d.departure([])
        self.assertFalse(d.deltas)
        self.assertIsNone(d.log[-1]["selected"])

    def test_evidence_and_original_precedence(self):
        hand = [
            "W1",
            "W1",
            "B2",
            "B3",
            "B4",
            "W5",
            "W6",
            "B7",
            "B8",
            "B9",
            "T1",
            "T2",
            "T3",
            "T4",
        ]
        r0, r1, r2 = row(0), row(1), row(2, 0)
        r1["hand_candidate"] = {
            "frame": 1,
            "segment": 1,
            "verified": True,
            "hand": hand,
        }

        def candidate():
            return play([r0, r1, r2])["plays"][0]["candidates"][""]

        self.assertEqual(candidate()["view"]["hand"], hand)
        for key, value in (
            ("verified", False),
            ("segment", 2),
            ("frame", 2),
            ("hand", ["W1"] * 14),
        ):
            prior = r1["hand_candidate"][key]
            r1["hand_candidate"][key] = value
            self.assertNotIn("view", candidate())
            r1["hand_candidate"][key] = prior
        r1["action_in_progress"] = True
        self.assertNotIn("view", candidate())
        r1.pop("action_in_progress")
        old = hand[:-1] + ["B1"]
        r0["memory"]["items"] = [
            {"zone": "hand", "seat": 0, "id": 100 + i, "code": c, "frame": 0, "ms": 0}
            for i, c in enumerate(old)
        ]
        r0["memory"]["turn"] = {"state": "ready", "frame": 0}
        self.assertEqual(candidate()["view"]["hand"], old)
        self.assertEqual(candidate()["frame"], 0)
        # The original is also retained when it lacks the later discard.
        for t in r0["memory"]["items"]:
            if t["code"] == "W1":
                t["code"] = "T8"
        self.assertNotIn("view", candidate())
        self.assertEqual(candidate()["frame"], 0)

    def test_claim_only_consumes_bound_source(self):
        older, origin, waiting, group = row(0, 1), row(1, 3), row(2), row(3)
        old = older["memory"]["items"][0]
        origin["memory"]["items"].append(old)
        waiting["memory"]["items"] = origin["memory"]["items"]
        ids = [201, 202, 203]
        group["memory"]["items"] = [old] + [
            {
                "zone": "meld",
                "id": i,
                "code": "W1",
                "seat": 2,
                "pack": 4,
                "frame": 3,
                "ms": 600,
            }
            for i in ids
        ]
        group["memory"]["updates"] = [
            {
                "kind": "pack_confirmed",
                "pack": 4,
                "ids": ids,
                "seat": 2,
                "codes": ["W1"] * 3,
            }
        ]
        group["memory"]["packs"] = [
            {"pack": 4, "ids": ids, "seat": 2, "codes": ["W1"] * 3}
        ]
        src = {
            "id": 11,
            "seat": 3,
            "code": "W1",
            "key": "play-11",
            "frame": 1,
            "short": False,
        }
        proof = decode.revision(
            "claim_origin_resolved",
            {"key": "set-4-3", "frame": 3},
            group,
            {"source": src, "seat": 2, "codes": ["W1"] * 3, "pack": 4, "action": 2},
            ["play-11"],
            {},
        )

        def rivers():
            return play([older, origin, waiting, group])["records"][-1]["cs"]["rivers"]

        self.assertEqual(rivers(), [[], ["W1"], [], ["W1"]])
        group["revisions"] = [proof, proof]
        self.assertEqual(rivers(), [[], ["W1"], [], []])
        proof["basis"]["verified"] = False
        self.assertEqual(rivers(), [[], ["W1"], [], ["W1"]])
        proof["basis"]["verified"] = True
        src["id"] = 10
        self.assertEqual(rivers(), [[], ["W1"], [], ["W1"]])

    def test_faults_blind_controls(self):
        f = decode.faults()
        self.assertEqual(
            (f["total"], f["repairable"], f["repaired"], f["false_correction"]),
            (18, 12, 9, 0),
        )
        for pair in f["pairs"]:
            if pair["kind"] in ("occluded", "track_switch"):
                self.assertTrue(pair["variant"]["unknown"])
            self.assertIsNone(pair["control"]["first_repair"])
            self.assertIsNone(pair["variant"]["first_auto_ok"])

    def test_reject_future_observation(self):
        r = row(0, 2)
        r["memory"]["items"][0]["frame"] = 1
        with self.assertRaises(ValueError):
            decode.audit.replay_fixture(
                [decode.audit.public_snapshot(r)], decode.SnapshotDecoder().step
            )

    def test_reacquire_needs_exact_track_and_recent_direct_reads(self):
        seq = []
        for i, state in enumerate(("ready", "pending", "ready", "stale", "ready")):
            seq.append(
                {
                    "frame": i,
                    "turn": state,
                    "discard": False,
                    "reset": False,
                    "segment": 1,
                    "items": [{"id": 8, "zone": "hand", "code": "B4", "frame": i}],
                    "updates": [],
                    "clear_ids": {(8, "B4")},
                }
            )
        self.assertEqual(list(decode.interrupted(seq)), [4])
        seq[2]["clear_ids"] = {(9, "B4")}
        self.assertEqual(list(decode.interrupted(seq)), [2, 4])
        seq[3]["discard"] = True
        self.assertEqual(list(decode.interrupted(seq)), [2])

    def test_pack_cannot_restore_an_older_hand(self):
        def item(i, f):
            return {"id": i, "zone": "hand", "code": "W1", "frame": f}

        seq = [
            {
                "frame": 1,
                "turn": "observing",
                "discard": False,
                "reset": False,
                "segment": 1,
                "items": [item(1, 1)],
                "updates": [],
            },
            {
                "frame": 2,
                "turn": "ready",
                "discard": False,
                "reset": False,
                "segment": 1,
                "items": [item(1, 0), item(2, 0)],
                "updates": [{"kind": "pack_confirmed"}],
            },
        ]
        self.assertEqual(list(decode.interrupted(seq)), [2])
        seq[1]["items"] = [item(1, 2), item(2, 2)]
        self.assertEqual(list(decode.interrupted(seq)), [])

    def test_ambiguous_claim_and_no_table_evidence(self):
        e = {
            "key": "set-1-8",
            "frame": 8,
            "pack": 1,
            "seat": 0,
            "codes": ["W1"] * 3,
            "ids": [1, 3, 4],
        }
        p = {"key": "play-1", "frame": 3, "id": 1, "seat": 3, "codes": ["W1"]}
        d = decode.LocalDecoder()
        d.now = {
            "frame": 8,
            "segment": 1,
            "updates": [],
            "groups": [],
            "cells": [],
            "items": [],
            "packs": [],
            "conflicts": False,
        }
        d.active = [0, 1, 2, 3]
        d.history.append(dict(d.now, empty=[(1, "W1", 3)], leads=[]))
        hypothesis = d.origin(e, p, {"play-1": (3, "W1")}, False)
        self.assertEqual(hypothesis["status"], "unknown")
        self.assertIsNone(hypothesis["result"])
        d.moves[1] = (5, 0, "W1")
        d.spatial = False
        self.assertIsNone(d.origin(e, p, {"play-1": (3, "W1")}, False)["result"])

    def test_chow_scope_and_duplicate_proofs(self):
        older, origin, waiting, group = row(0, 1), row(1, 3), row(2), row(3)
        ids = [201, 202, 203]
        codes = ["W1", "W2", "W3"]
        group["memory"]["updates"] = [
            {"kind": "pack_confirmed", "pack": 4, "ids": ids, "seat": 0, "codes": codes}
        ]
        group["memory"]["packs"] = [{"pack": 4, "ids": ids, "seat": 0, "codes": codes}]
        src = {
            "id": 11,
            "seat": 3,
            "code": "W1",
            "key": "play-11",
            "frame": 1,
            "short": False,
        }
        proof = decode.revision(
            "claim_origin_resolved",
            {"key": "set-4-3", "frame": 3},
            group,
            {
                "source": src,
                "seat": 0,
                "codes": codes,
                "pack": 4,
                "action": 2,
                "rules": ["cs-v1"],
            },
            ["play-11"],
            {},
        )
        group["revisions"] = [proof, proof]
        result = play([older, origin, waiting, group])["records"][-1]
        self.assertEqual(result["cs"]["rivers"], [[], ["W1"], [], []])
        self.assertEqual(result["sc"]["rivers"], [[], ["W1"], [], ["W1"]])
        self.assertEqual(len(result["receipts"]), 1)

    def test_declared_departure_only_affects_sc_and_after_receipt(self):
        # Transport checks use the real inherited checkOrder and gates.
        program = (
            r"""
        const EventBook=require("./web/event_book.js");
        const b=new EventBook();
        function row(f,s) {
          const r={frame:f,t_ms:f*200,segment:1,tiles:[],changes:[],memory:{items:[],packs:[],updates:[],turn:{state:"observing"}}};
          if(s!=null)r.changes.push({id:f+12,seat:s,code:"B1",kind:"discard"});
          if(f===5)r.revisions=[{kind:"seat_exit_resolved",revision_id:"test",target_key:"exit",
             occurred_frame:2,evidence_frame:5,segment:1,invalidated_by:["play-12","play-17"],
             basis:{verified:true},payload:{seat:2,mode:"self",prior:"play-12",following:"play-17",rule:"sc-v1"}}];
          return r;
        }
        b.ingest(row(0,1));b.ingest(row(1));b.ingest(row(2));
        b.reveals.push({seat:2,kind:"unknown",frame:2,start:1,key:"exit",ms:400});
        b.ingest(row(3));b.ingest(row(4));b.ingest(row(5,3));
        const assert=require("node:assert/strict");
        assert.deepEqual(b.replay(b.frames.get(4),false,"sc-v1").activeSeats,[0,1,2,3]);
        assert.deepEqual(b.replay(b.current,false,"cs-v1").activeSeats,[0,1,2,3]);
        assert.deepEqual(b.replay(b.current,false,"sc-v1").activeSeats,[0,1,3]);
        """
        )
        import subprocess

        subprocess.run(["node", "-e", program], cwd=decode.HOME, check=True)


class CrossModal(unittest.TestCase):
    def test_strip_requires_source_slot_receiver_order_and_no_native_group(self):
        history = [dict(frame=i,segment=1,packs=[],conflicts=False,reads={},empty=[])
                   for i in range(7)]
        history[2]["empty"] = [(41,"T7",1)]
        p = dict(type="play",id=41,key="play-41",codes=["T7"],seat=2,frame=1)
        after = dict(type="play",id=42,key="play-42",codes=["B5"],seat=3,frame=6)
        state = dict(actions=[p,after],active=[0,1,2,3])
        group = dict(frame=5,first_frame=4,codes=["T7"]*3,seat=3,ids=[1,2,3],
                     slots=[dict(quad=[i], code="T7") for i in range(3)])

        def check(used=()):
            return decode.strip_claim(history, state, group, used)

        self.assertEqual(check()["payload"]["source"]["key"],"play-41")
        self.assertIsNone(check(["play-41"]))
        history[-1]["packs"] = [dict(seat=3,codes=["T7"]*3)]
        self.assertIsNone(check())
        history[-1]["packs"] = []
        group["codes"] = ["B7"]*3
        for z in group["slots"]:
            z["code"] = "B7"
        self.assertIsNone(check())
        group["codes"] = ["T6","T7","T8"]
        for z,c in zip(group["slots"],group["codes"]):
            z["code"] = c
        self.assertEqual(check()["payload"]["rules"],["cs-v1"])
        p["seat"] = 1
        self.assertIsNone(check())
        p["seat"] = 2
        history[2]["empty"] = []
        self.assertIsNone(check())

    def test_direct_pair_cannot_prove_pending_pack(self):
        hand = tuple(enumerate(["B1","B2","B3","T1","T2","T3","T4","T5","T6","T8","T9"]))
        group = dict(seat=0,pack=1,codes=["W2"]*3)
        history = [dict(frame=f,segment=2,direct=hand,packs=[group],discard=False,
                        turn="observing",conflicts=False,hand=None) for f in (4,5)]
        event = dict(group,type="set",key="set-1-3",frame=3)
        event["from"] = "play-42"
        state = dict(actions=[event],clean=True)
        self.assertEqual(decode.post_call(history,state)["first_frame"],4)
        self.assertIsNone(decode.post_call(history[:1],state))
        self.assertIsNone(decode.post_call(history,dict(state,clean=False)))
        for change in (dict(packs=[]),dict(conflicts=True),dict(direct=hand[:-1]),
                       dict(discard=True),dict(turn="stale")):
            self.assertIsNone(decode.post_call([history[0],dict(history[1],**change)],state))
        event["pending"] = "来源未确认"
        self.assertIsNone(decode.post_call(history,state))

    def test_visual_requires_both_rotations_direct_track_and_stale_memory(self):
        p = dict(id=31,seat=2,from_seat=0,code="T1")
        reads = [dict(frame=f,seat=2,vote=.99) for f in range(4,7)]
        pos = dict(anchors=23,error=.02,reads=reads,frame=6)
        proof = dict(payload=p,target_key="play-31",revision_id="position",
                     evidence_frame=6,basis=dict(previous="p",position=pos))
        history = [dict(frame=f,segment=1,conflicts=False,
                        items=[dict(id=31,seat=0,zone="river",frame=3,code="T1")],
                        reads={31:(2,"T1",True,.98,[])}) for f in range(8,11)]
        state = dict(holes=[],actions=[dict(key="p",seat=1),dict(key="play-31",frame=3),
                     dict(key="next",seat=3,type="play",frame=8)])

        def confirm():
            return decode.visual_confirmation(history,state,proof,[0,1,2,3])

        self.assertEqual(confirm()["frame"],10)
        for k,v in (("anchors",5),("error",.25),("reads",reads[1:])):
            old = pos[k]
            pos[k] = v
            self.assertIsNone(confirm())
            pos[k] = old
        state["actions"][-1]["seat"] = 1
        self.assertIsNone(confirm())
        state["actions"][-1]["seat"] = 3
        history[-1]["items"][0]["frame"] = 10
        self.assertIsNone(confirm())
        history[-1]["items"][0]["frame"] = 3
        history[1]["reads"][31] = (0,"T1",True,.99,[])
        self.assertIsNone(confirm())


class RealWindows(unittest.TestCase):
    """Case selection belongs to tests, never to the decision path."""

    def observed(self, seed, end):
        g = next(g for g in decode.audit.load_baseline() if g["seed"] == seed)
        root, profile = (
            (decode.table.NEW, "candidate")
            if g["cohort"] == "A"
            else (decode.table.OLD, "v19")
        )
        path = next(root.glob("*/" + g["clip"] + "/video.mp4"), None)
        if path is None:
            self.skipTest("local video absent")
        source = path, root / "sealed" / g["clip"] / (profile + ".tracks.gz"), profile
        lines, _, facts = decode.observe(decode.pictures(source, end))
        old = decode.ledger(lines)
        d = decode.decode(facts, old["states"])
        changes = decode.inputs(facts, d, True)
        return facts, changes, decode.ledger(lines, changes)

    def test_early_confirmation_is_frame_local_and_has_independent_reads(self):
        g = next(g for g in decode.audit.load_baseline() if g["seed"] == 3690766)
        root = decode.table.NEW
        source = (root/g["batch"]/g["clip"]/"video.mp4",
                  root/"sealed"/g["clip"]/"candidate.tracks.gz", "candidate")
        lines, _, facts = decode.observe(decode.pictures(source, 521))
        for t in facts:
            t["strips"] = []
        states = decode.ledger(lines)["states"]
        dec = decode.decode(facts, states)
        extra = decode.enhancements(facts, states, dec)
        early = decode.FEATURES[2]
        self.assertNotIn(451,extra[early])
        self.assertIn(510,extra[early])
        patch = decode.combine(decode.inputs(facts,dec,True),extra,[early])
        book = decode.ledger(lines,patch)
        self.assertFalse(book["records"][451]["gates"]["T"]["comparison_allowed"])
        self.assertTrue(book["records"][510]["gates"]["T"]["comparison_allowed"])
        selected = book["records"][521]["issued"][0]["candidates"]["T"]
        self.assertEqual(selected["frame"],510)
        self.assertIn("view",selected)
        self.assertFalse(book["changed"])

    def test_post_chow_raw_read_is_not_a_confirmed_pack(self):
        g = next(g for g in decode.audit.load_baseline() if g["seed"] == 3540452)
        tracks = decode.table.NEW/"sealed"/g["clip"]/"candidate.tracks.gz"
        rows = list(decode.signals(tracks,"candidate",322))
        raw = decode.audit.read(decode.ROOT/"build/v22/08-capture/capture_report.json")
        w = next(x for x in raw["windows"] if x["key"]=="3540452/316")
        self.assertEqual([z["frame"] for z in w["original_chi"] if z["direct"]],[314,315])
        self.assertEqual([len(decode.direct_hand(rows[f])) for f in (314,315,316)],[6,8,5])
        own = lambda f: [p for p in rows[f]["memory"]["packs"] if p["seat"]==0]
        self.assertTrue(all(len(own(f)) == 1 for f in range(310,322)))
        self.assertEqual(len(own(322)),2)

    def test_retained_namesakes_on_real_footage(self):
        for seed, limit, cases in (
            (3740192, 383, [(248, 264, 3, 0, "T2"), (358, 373, 0, 1, "B4")]),
            (3020534, 298, [(247, 289, 1, 2, "B8")]),
        ):
            facts, _, book = self.observed(seed, limit)
            for empty, pack, earlier, later, face in cases:
                self.assertTrue(any(c == face for _, c, _ in facts[empty]["empty"]))
                for r in book["records"][pack:]:
                    self.assertIn(face, r["cs"]["rivers"][earlier])
                    self.assertNotIn(face, r["cs"]["rivers"][later])

    def test_gap_and_upgrade_do_not_consume_another_drop(self):
        _, patches, book = self.observed(3570908, 553)
        proofs = [
            r
            for msg in patches.values()
            for r in msg.get("revisions", [])
            if r["kind"] == "claim_origin_resolved"
        ]
        self.assertEqual(len(proofs), 1)
        self.assertEqual(proofs[0]["basis"]["empty"][0], 383)
        self.assertEqual(proofs[0]["evidence_frame"], 399)
        for f in (399, 478, 553):
            self.assertFalse(book["records"][f]["gates"]["T"]["history_resolved"])
        self.assertIn(["W4"] * 4, book["records"][553]["sc"]["melds"][0])

    def test_early_position_does_not_override_independent_disagreement(self):
        _, patches, book = self.observed(3690766, 580)
        proof = patches[422]["revisions"][0]
        self.assertEqual(proof["target_key"], "play-618")
        self.assertTrue(proof["basis"]["verified"])
        for f in (451, 510):
            self.assertFalse(book["records"][f]["gates"]["T"]["comparison_allowed"])
        d = book["records"][580]["issued"][0]["candidates"]["T"]
        self.assertEqual(d["frame"], 570)
        self.assertIn("view", d)

    def test_seat_churn_without_spatial_continuity_is_not_a_revision(self):
        _, patches, _ = self.observed(3551736, 659)
        self.assertFalse(
            any(
                r["target_key"] == "play-558"
                for p in patches.values()
                for r in p.get("revisions", [])
            )
        )

    def test_flip_needs_subsequent_rotation(self):
        _, patches, book = self.observed(3730543, 670)
        events = [
            r
            for p in patches.values()
            for r in p.get("revisions", [])
            if r["kind"] == "seat_exit_resolved"
        ]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["basis"]["flip"][0], 634)
        self.assertEqual(events[0]["evidence_frame"], 655)
        self.assertFalse(book["records"][665]["gates"]["W"]["history_resolved"])


if __name__ == "__main__":
    unittest.main()

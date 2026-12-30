"""V22A local public-event decoding and paired replay. Run from the repository root.

The online boundary is a pair of anonymous iterators, not a game descriptor.
The frozen ledger exports prefix snapshots. No scoring output goes into the
decoder. Local alternatives are generated anew from each prefix, including
the possibility of abstaining. Only explicitly verified deltas reach 02.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import cv2

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import event_audit as audit
import public_rules as rules
import table_witness as table
from draw_witness import DrawWitness
from soft_faces import SoftFaces, TrackFaces

ROOT = audit.ROOT
WIDTHS = (1, 2, 4, 8)
FULL = "v22a_full"
ARMS = ("v21", "+04_hand", "+06_rules_only", "+05_table_06_rules", FULL)
MODEL = None


def wire(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def signals(path, profile, stop=None):
    """The same causal legacy upgrades as resume_score.signals_for, before any cuts."""
    from resume_score import RiverEvidence, TurnMemory, verify_rows

    with gzip.open(path, "rb") as src:
        lines = itertools.islice(src, stop + 1) if stop is not None else src
        if profile == "v16":
            lines = verify_rows(lines)
        if profile in ("v16", "v17"):
            turns, review = TurnMemory(), RiverEvidence()
            for line in lines:
                yield review.step(turns.step(json.loads(line)))
        else:
            yield from map(json.loads, lines)


def pictures(source, stop=None):
    video, tracks, profile = source
    from public_observer import ENABLED, transforms

    stages = transforms(ENABLED) if profile != "candidate" else []
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise OSError(video)
        for f, row in enumerate(signals(tracks, profile, stop)):
            ok, image = cap.read()
            if (
                not ok
                or f != row["frame"]
                or row["t_ms"] != 200 * f
                or list(image.shape[1::-1]) != row["size"]
            ):
                raise ValueError(f"unaligned frame {f}")
            for stage in stages:
                row = stage.step(row)
            yield row, image
        if stop is None and cap.grab():
            raise ValueError("short observations")
    finally:
        cap.release()


def observe(pairs):
    """04 and 05 run once per image, shared by arms. No branch sees later rows."""
    global MODEL
    cv2.setNumThreads(1)
    if MODEL is None:
        MODEL = SoftFaces(temperature=1.5)  # frozen 04 calibration
    faces, hand = TrackFaces(MODEL), DrawWitness(soft=True)
    current = []
    lines, hashes, facts = [], [], []

    def feed():
        for row, image in pairs:
            f = row["frame"]
            if (
                row.get("revisions")
                or row.get("hand_candidate")
                or row.get("visual_confirmation")
                or row.get("manual")
                or row.get("edits")
                or any(
                    t["frame"] > f or t["ms"] > row["t_ms"]
                    for k in ("items", "packs")
                    for t in row["memory"][k]
                )
            ):
                raise ValueError("non-causal or pre-edited input")
            proposal = hand.step(row, faces.step(row, image))
            line = wire(row)
            lines.append(line)
            stamp = hashlib.sha256(image)
            stamp.update(line)
            hashes.append(stamp.hexdigest())
            current.append((row, proposal))
            yield row, image

    for t in table.replay(feed(), windows=(6,), compare=False):
        row, proposal = current.pop()
        m = row["memory"]
        reads = {}
        back = Counter()
        for z in row["tiles"]:
            if z["zone"] == "hand" and z["seat"] != 0:
                if z["surface"] == "back" and not z["border"]:
                    back[z["seat"]] += 1
            elif z["zone"] == "river" and z.get("code"):
                reads[z["id"]] = (
                    z["seat"],
                    z["code"],
                    not any(
                        z.get(k)
                        for k in (
                            "inferred_link",
                            "region_conflict",
                            "border",
                            "event_uncertain",
                        )
                    )
                    and z["state"] == "clear",
                    z.get("seat_score") or 0,
                    z.get("river_scores") or [],
                )
        facts.append(
            {
                "frame": row["frame"],
                "segment": row["segment"],
                "reset": row["reset"],
                "hand": proposal,
                "direct": direct_hand(row),
                "reads": reads,
                "discard": any(u["kind"] == "discard" for u in row["changes"]),
                "clear_ids": {
                    (z["id"], z["code"])
                    for z in row["tiles"]
                    if z["zone"] == "hand"
                    and z["seat"] == 0
                    and z["state"] == "clear"
                    and z.get("code")
                    and not z.get("inferred_link")
                },
                "visible_hand": any(
                    t["zone"] == "hand"
                    and t["seat"] == 0
                    and t["code"]
                    and t["state"] == "clear"
                    for t in row["tiles"]
                ),
                "back": back,
                "flip": t["flip"],
                "challenges": t["challenges"],
                "empty": [
                    (x["ref"], x["code"], x["origin"])
                    for x in t["windows"][6]
                    if x["zone"] == "river" and x["state"] == "clear_empty"
                ],
                "groups": t["melds"],
                "cells": [x for x in t["maps"][6] if x["zone"] == "meld"],
                "leads": t["leads"][6],
                "items": m["items"],
                "updates": m["updates"],
                "packs": m["packs"],
                "conflicts": m["conflict"],
                "turn": m["turn"]["state"],
            }
        )
    return lines, hashes, facts


def revision(kind, event, now, payload, deps, evidence):
    return {
        "kind": kind,
        "revision_id": f"{kind}/{now['segment']}/{event['key']}/{now['frame']}",
        "segment": now["segment"],
        "target_key": event["key"],
        "occurred_frame": event["frame"],
        "evidence_frame": now["frame"],
        "payload": payload,
        "invalidated_by": deps,
        "basis": dict(verified=True, **evidence),
    }


def branch(label, verdict, evidence=(), result=None):
    # Scores are distinct supporting modalities, never a vote per repeated frame.
    return {
        "label": label,
        "status": verdict.status,
        "reason": verdict.reason,
        "support": sorted(set(evidence)),
        "result": result,
    }


def choose(options, width):
    if width not in WIDTHS:
        raise ValueError("beam_width")
    ranked = sorted(
        (x for x in options if x["status"] != "conflict"),
        key=lambda x: -len(x["support"]),
    )
    live = ranked[:width]
    trimmed = len(live) != len(ranked)
    # An unproved alternative is not a negative observation. Never certify
    # a winner from score alone, including when a branch fell off the beam.
    winner = (
        live[0]
        if len(live) == 1 and not trimmed and live[0]["status"] == "pass"
        else None
    )
    return winner, [x["label"] for x in live], [x["label"] for x in ranked[width:]]


def continuous(rows, proof):
    """One uninterrupted direct track; reject oscillation even at equal face."""
    start, end = proof["start"], proof["frame"]
    window = [r for r in rows if start <= r["frame"] <= end]
    if len(window) != end - start + 1 or len(window) < 4:
        return False
    changed = False
    for r in window:
        read = r["reads"].get(proof["id"])
        if (
            not read
            or read[1] != proof["code"]
            or not read[2]
            or r["segment"] != proof["segment"]
        ):
            return False
        seat = read[0]
        if seat is None:
            continue
        if seat == proof["seat"]:
            changed = True
        elif changed or seat != proof["from_seat"]:
            return False
    return True


class LocalDecoder:
    def __init__(self, width=4, spatial=True):
        self.width, self.spatial = width, spatial
        self.log, self.deltas = [], defaultdict(list)
        self.history = deque(maxlen=61)
        self.reset()

    def reset(self):
        self.history.clear()
        self.anchor = self.hand = None
        self.starts, self.resolved, self.consumed = {}, set(), set()
        self.moves, self.latest, self.cut = {}, {}, {}
        self.seens = defaultdict(list)
        self.seats = {}
        self.checkpoints = {}
        self.blockers = set()

    def consider(self, family, key, options, start, rule="both"):
        # Lock to the state before the *original* action, not to a later
        # apparently clean frame. Unbounded gaps survive local repairs.
        k = (family, key)
        if k in self.resolved:
            return
        base = self.starts.setdefault(k, self.checkpoints.get(start))
        best, kept, pruned = choose(options, self.width)
        if pruned:
            self.cut.setdefault(k, self.now["frame"])
        if k in self.cut:
            best = None
        info = {
            "first_cut": self.cut.get(k),
            "family": family,
            "target": key,
            "rule": rule,
            "anchor": base,
            "start": start,
            "branches": [
                {k: v for k, v in x.items() if k != "result"} for x in options
            ],
            "retained": kept,
            "pruned": pruned,
            "selected": best and best["label"],
        }
        # Keep transitions, not identical conclusions repeated every frame.
        if self.latest.get(k) == info:
            return
        self.latest[k] = info
        self.log.append(dict(info, generated=self.now["frame"]))
        if best and best["result"]:
            r = best["result"]
            self.resolved.add(k)
            self.deltas[self.now["frame"]].append(r)
            return r

    def step(self, now, ledger):
        if (
            now["reset"]
            or self.history
            and (
                now["segment"] != self.now["segment"]
                or now["frame"] != self.now["frame"] + 1
            )
        ):
            self.reset()
        self.now = now
        f = now["frame"]
        if f > 61:
            self.checkpoints.pop(f - 62, None)
        self.checkpoints[f] = self.anchor
        self.history.append(now)
        self.actions = [
            dict(e, seat=self.seats[e["key"]]) if e["key"] in self.seats else e
            for e in ledger["actions"]
        ]
        self.plays = [e for e in self.actions if e["type"] == "play"]
        self.active = ledger["active"]
        self.blockers.update(ledger["holes"])
        for t in now["items"]:
            if t["zone"] != "river":
                continue
            seq = self.seens[t["id"]]
            if not seq or seq[-1] != t["seat"]:
                seq.append(t["seat"])
        for u in now["updates"]:
            if u["kind"] == "river_to_meld":
                self.moves[u["id"]] = (f, u["seat"], u["code"])
            if u["kind"] == "pack_upgraded":
                old = next(
                    (
                        e
                        for e in self.actions
                        if e.get("pack") == u["pack"] and e["type"] == "set"
                    ),
                    None,
                )
                verdict = rules.upgrade(
                    old and (old["seat"], old["codes"]), u["seat"], u["codes"]
                )
                self.consider(
                    "upgrade",
                    str(u["pack"]),
                    [
                        branch("extend", verdict, ["prior", "fourth"]),
                        branch("take_again", rules.conflict("补杠不消耗来源")),
                    ],
                    f,
                )
        self.seat()
        self.claims()
        self.departure(ledger["exits"])
        if ledger["clean"] and not self.blockers and not now["conflicts"]:
            if now["turn"] == "ready":
                self.hand = [t["code"] for t in now["items"] if t["zone"] == "hand"]
            self.anchor = {
                "frame": f,
                "hand": self.hand,
                "active": self.active,
                "actions": [a["key"] for a in self.actions],
                "public": [
                    [t["id"], t["zone"], t["seat"], t["code"]]
                    for t in now["items"]
                    if t["zone"] in ("river", "meld")
                ],
            }
        return self.deltas.get(f, [])

    def seat(self):
        if not self.actions or self.actions[-1]["type"] != "play":
            return
        e = self.actions[-1]
        if (
            len(self.actions) < 2
            or self.actions[-2]["type"] != "play"
            or e.get("taken")
        ):
            return
        prev = self.actions[-2]
        if e["frame"] - prev["frame"] > 25 or self.now["frame"] - e["frame"] > 14:
            return
        if rules.rotation(prev["seat"], e["seat"], self.active).status == "pass":
            return
        p = (
            next((p for p in self.now["challenges"] if p["id"] == e.get("id")), None)
            if self.spatial
            else None
        )
        options = []
        for seat in self.active:
            check = rules.rotation(prev["seat"], seat, self.active)
            result, support = None, (["book", "read"] if seat == e["seat"] else [])
            if check.status == "pass":
                support.append("rotation")
            if (
                p
                and seat == p["seat"]
                and check.status == "pass"
                and len(self.seens[p["id"]]) == 1
                and continuous(self.history, p)
                and not self.now["conflicts"]
                and not self.blockers
                and p["anchors"] >= 6
                and p["error"] <= 0.18
                and self.checkpoints.get(e["frame"])
                and self.checkpoints[e["frame"]]["actions"][-1:] == [prev["key"]]
            ):
                result = table.proposal(
                    p,
                    {
                        "id": e["id"],
                        "code": e["codes"][0],
                        "seat": e["seat"],
                        "frame": e["frame"],
                        "segment": self.now["segment"],
                    },
                )
                if result:
                    result["invalidated_by"] = [prev["key"]]
                    result["basis"] = {
                        "verified": True,
                        "position": p,
                        "previous": prev["key"],
                    }
                    support += ["registration", "direct_track"]
            if not result:
                check = rules.unknown("缺少独立位置与连续读数")
            options.append(branch(str(seat), check, support, result))
        if any(x["result"] for x in options):
            for x in options:
                if not x["result"]:
                    x.update(
                        status="conflict", reason="与排除目标后的配准、位置和轮转不符"
                    )
        applied = self.consider("seat", e["key"], options, e["frame"])
        if applied:
            self.seats[e["key"]] = applied["payload"]["seat"]

    def departure(self, exits):
        if len(self.actions) < 2:
            return
        a, b = self.actions[-2:]
        if (
            a["type"] != "play"
            or b["type"] != "play"
            or b["frame"] != self.now["frame"]
        ):
            return
        gap = b["frame"] - a["frame"]
        if gap <= 25 or gap > 50:
            return
        window = [r for r in self.history if a["frame"] < r["frame"] < b["frame"]]
        active = [
            s
            for s in rules.SEATS
            if not any(
                x["seat"] == s and x["start"] <= a["frame"] and x["kind"] != "unknown"
                for x in exits
            )
        ]
        options = []
        for s in (1, 2, 3):
            signal = [r["frame"] for r in window if self.spatial and s in r["flip"]]
            verdict = rules.exit_seat(
                "sc-v1", a["seat"], s, b["seat"], active, len(signal) >= 2
            )
            if verdict.status != "pass":
                continue
            start = signal[0] - 1
            old = next((x for x in exits if x["seat"] == s), None)
            if (
                not old
                or abs(old["start"] - start) > 2
                or old["kind"] not in ("hu", "unknown")
            ):
                continue
            size = 13 - 3 * sum(p["seat"] == s for p in self.now["packs"])
            extra = any(r["back"][s] == size + 1 for r in window if r["frame"] < start)
            if old["kind"] == "hu" and old.get("from") == a["key"] and not extra:
                kind = "hu"
            elif old["kind"] == "unknown" and extra and 11 < start - a["frame"] <= 25:
                kind = "self"
            else:
                continue
            if b["frame"] - old["frame"] > 25 or a.get("taken"):
                continue
            payload = {
                "rule": "sc-v1",
                "seat": s,
                "mode": kind,
                "prior": a["key"],
                "following": b["key"],
            }
            r = revision(
                "seat_exit_resolved",
                old,
                self.now,
                payload,
                [a["key"], b["key"]],
                {"flip": signal, "start": start, "extra_back": extra},
            )
            options.append(
                branch(f"{kind}/{s}", verdict, ["row_turnover", "skip", "standing"], r)
            )
        options.append(
            branch(
                "keep_gap",
                rules.conflict("有翻面与合法跳座")
                if options
                else rules.unknown("未证实翻面及合法跳座"),
            )
        )
        self.consider("exit", b["key"], options, a["frame"], "sc-v1")

    def claims(self):
        # Revisit outstanding calls until the receiver is corroborated. A later
        # kong is never a fresh consumer. Earlier drops stay in the river.
        f = self.now["frame"]
        for j, e in enumerate(self.actions):
            if (
                e["type"] != "set"
                or f - e["frame"] > 25
                or ("claim", e["key"]) in self.resolved
            ):
                continue
            if not e.get("pending") and e.get("from"):
                continue
            prior = self.actions[:j]
            if prior and prior[-1]["type"] != "play":
                continue
            last = prior[-1] if prior else {"frame": -1}
            options = []
            codes, seat = e["codes"], e["seat"]
            earlier = [p for p in prior if p["type"] == "play" and not p.get("taken")]
            river = {p["key"]: (p["seat"], p["codes"][0]) for p in earlier}
            for p in earlier:
                if p["codes"][0] not in codes:
                    continue
                if p != last:
                    options.append(branch(p["key"], rules.conflict("其后已有公开动作")))
                    continue
                options.append(self.origin(e, p, river, False))

            # A short-lived drop can vanish before the detector creates a
            # ledger key. It must have its own direct location and receiver.
            if self.spatial and len(codes) == 3:
                missing = {}
                for r in self.history:
                    for tid, code, start in r["empty"]:
                        if not (
                            code in codes
                            and last["frame"] < start < e["frame"]
                            and (not prior or start - last["frame"] <= 25)
                            and e["frame"] - start <= 25
                            and not any(p.get("id") == tid for p in self.plays)
                        ):
                            continue
                        old = next(
                            (z for z in self.history if z["frame"] == start), None
                        )
                        hit = old and old["reads"].get(tid)
                        if not hit or not hit[2] or hit[1] != code:
                            continue
                        source = hit[0]
                        if prior:
                            if (
                                hit[3] < 0.95
                                or rules.rotation(
                                    last["seat"], source, self.active
                                ).status
                                != "pass"
                            ):
                                continue
                        else:
                            # First-ever source: no preceding seat to check.
                            # Require a unique, repeated direct region reading,
                            # an empty starting river and actual receipt of
                            # this track in the newly confirmed group.
                            if (
                                self.blockers
                                or tid not in e["ids"]
                                or not self.checkpoints.get(start)
                            ):
                                continue
                            if self.checkpoints[start]["public"]:
                                continue
                            votes = Counter()
                            for z in self.history:
                                read = z["reads"].get(tid)
                                if (
                                    start <= z["frame"] < r["frame"]
                                    and read
                                    and read[2]
                                    and read[1] == code
                                ):
                                    votes.update(
                                        i for i, v in enumerate(read[4]) if v >= 0.95
                                    )
                            if len(votes) != 1 or max(votes.values()) < 2:
                                continue
                            source = next(iter(votes))
                        missing[tid] = {
                            "id": tid,
                            "key": f"play-{tid}",
                            "codes": [code],
                            "seat": source,
                            "frame": start,
                        }
                for p in missing.values():
                    values = {**river, p["key"]: (p["seat"], p["codes"][0])}
                    options.append(self.origin(e, p, values, True))
            confirmed = [x for x in options if x["result"]]
            if len(confirmed) == 1:
                for x in options:
                    if (
                        x["status"] == "unknown"
                        and x["label"] in river
                        and river[x["label"]][0] == seat
                    ):
                        x.update(status="conflict", reason="不可自取河牌")
            options.append(
                branch(
                    "retain",
                    rules.conflict("原位空、接收成组且唯一关联")
                    if confirmed
                    else rules.unknown("未排除保留原牌"),
                )
            )
            result = self.consider(
                "claim", e["key"], options, last["frame"] if prior else e["frame"]
            )
            if result:
                self.consumed.add(result["payload"]["source"]["key"])

    def origin(self, e, p, river, short):
        tid, code, seat = p["id"], p["codes"][0], e["seat"]
        codes = e["codes"]
        move = self.moves.get(tid)
        take = move and move[1:] == (seat, code) and p["frame"] < move[0] <= e["frame"]
        elapsed = e["frame"] - p["frame"]
        key = p["key"]
        if not 0 < elapsed <= 50:
            return branch(key, rules.unknown("间隔超出局部窗口"))
        holes = [
            (r["frame"], origin)
            for r in self.history
            if self.spatial
            for ref, c, origin in r["empty"]
            if ref == tid
            and c == code
            and p["frame"] - 1 <= origin < r["frame"] <= e["frame"]
            and r["frame"] - p["frame"] <= 15
        ]
        checks = [
            rules.claim(
                rule,
                river,
                key,
                seat,
                codes,
                consumed=self.consumed,
                taken=bool(holes or take),
                active=self.active,
            )
            for rule in rules.RULES
        ]
        verdict = checks[0]  # chow projection is only eligible in the CS branch
        if verdict.status == "conflict":
            return branch(key, verdict)
        supports = []
        if holes:
            supports.append("clear_empty")
        if take:
            supports.append("transfer")
        leads = [
            r["frame"]
            for r in self.history
            if self.spatial and r["frame"] <= e["frame"]
            for lead in r["leads"]
            if lead["ref"] == tid
            and lead["origin"] >= p["frame"] - 1
            and any(t["seat"] == seat and t["code"] == code for t in lead["spots"])
        ]
        if leads:
            supports.append("receiver")
        cells = [
            t for t in self.now["cells"] if t["seat"] == seat and t["code"] in codes
        ]
        complete = Counter(t["code"] for t in cells) == Counter(codes)
        group = any(
            g["seat"] == seat
            and g["code"] == code
            and g["regular"]
            and not g["ambiguous"]
            and len(g["positions"]) == len(codes)
            for g in self.now["groups"]
        )
        if self.spatial and complete and (group or len(set(codes)) == 3):
            supports.append("row")
        old = next((r for r in self.history if r["frame"] == e["frame"]), None)
        contributions = old and any(
            u["kind"] == "separate_row"
            and {a["id"] for a in u.get("arrivals", [])} == set(e["ids"])
            for u in old["updates"]
        )
        if contributions:
            supports.append("contributions")
        direct = (
            short
            and tid in e["ids"]
            and group
            and len(cells) >= 2
            and any(tid in c["ids"] and c["code"] == code for c in cells)
            and any(
                g["seat"] == seat
                and g["code"] == code
                and g["regular"]
                and len(g["positions"]) == 3
                and any(tid in x["ids"] for x in g["positions"])
                for g in self.now["groups"]
            )
        )
        if direct:
            supports.append("linked_triple")
        if (
            not holes
            or not (direct or "row" in supports and (take or leads and contributions))
            or short
            and not (direct or leads and contributions)
            or self.now["conflicts"]
            or self.now["frame"] - holes[0][0] > 60
            or any(t["zone"] == "river" and t["id"] == tid for t in self.now["items"])
            or any(
                t["seat"] == seat and t["pack"] != e["pack"] and code in t["codes"]
                for t in self.now["packs"]
            )
        ):
            return branch(key, rules.unknown("缺少原位、接收或唯一贡献证据"), supports)
        if verdict.status != "pass":
            return branch(key, verdict, supports)
        if len(set(codes)) == 1 and any(c.status != "pass" for c in checks):
            return branch(key, rules.unknown("规则不一致"), supports)
        if rules.conservation(t["code"] for t in self.now["items"]).status != "pass":
            return branch(key, rules.unknown("可见张数不可靠"), supports)
        frame = move[0] if take else holes[0][0]
        src = {
            "id": tid,
            "code": code,
            "seat": p["seat"],
            "key": key,
            "frame": p["frame"],
            "short": short,
        }
        r = revision(
            "claim_origin_resolved",
            e,
            self.now,
            {
                "source": src,
                "pack": e["pack"],
                "seat": seat,
                "codes": codes,
                "action": frame,
                "rules": [
                    rule
                    for rule, check in zip(rules.RULES, checks)
                    if check.status == "pass"
                ],
            },
            [key] + ([f"move-{tid}"] if take else []),
            {"empty": holes[0], "receiver": leads[:1], "support": supports},
        )
        return branch(key, verdict, supports, r)


def ledger(lines, patches=None):
    if patches:
        lines = list(lines)
        for f, delta in patches.items():
            lines[f] = wire({**json.loads(lines[f]), **delta})
    return json.loads(
        subprocess.check_output(
            ["node", HOME / "event_stream.cjs", "--base" if patches is None else "--trial"],
            cwd=HOME,
            input=b"\n".join(lines),
        )
    )


def decode(facts, states, width=4, spatial=True):
    states = dict(states)
    decoder = LocalDecoder(width, spatial)
    for t in facts:
        if t["frame"] in states:
            state = states[t["frame"]]
        decoder.step(t, state)
    return decoder


def interrupted(facts):
    """Require a direct recheck after a brief interruption. Stale rows wait for a new action.

    A pack confirmation can reconstruct an older hand. If a newer complete
    remainder has already been observed, that reconstruction cannot establish
    a pre-throw time. Keep the original ready prefix for earlier decisions.
    """
    ready_ids = None
    interrupted_at = previous = None
    stale = False
    for t in facts:
        boundary = t["reset"] or previous is None or t["segment"] != previous["segment"]
        if boundary:
            previous = None
        new_pack = any(
            u["kind"] in ("pack_confirmed", "pack_upgraded") for u in t["updates"]
        )
        if boundary or t["discard"] or new_pack:
            ready_ids = interrupted_at = None
            stale = False
        if t["turn"] in ("pending", "stale") and ready_ids:
            if interrupted_at is None:
                interrupted_at = t["frame"]
            stale |= t["turn"] == "stale"
        if t["turn"] == "ready":
            prior = (
                [u for u in previous["items"] if u["zone"] == "hand"]
                if previous
                else []
            )
            current = [u for u in t["items"] if u["zone"] == "hand"]
            rollback = (
                new_pack
                and prior
                and len(prior) + 1 == len(current)
                and all(u["frame"] == previous["frame"] for u in prior)
                and all(u["frame"] < previous["frame"] for u in current)
                and {u["id"] for u in prior} < {u["id"] for u in current}
            )
            current_ids = {(u["id"], u["code"]) for u in current}
            if (
                interrupted_at is not None
                and not stale
                and t["frame"] - interrupted_at <= 2
                and current_ids == ready_ids
                and current_ids == t["clear_ids"]
            ):
                # A brief pending read may be bridged by an exact, direct
                # re-observation of every earlier tile. A new ID cannot.
                interrupted_at = None
            if interrupted_at is not None or rollback:
                yield t["frame"]
            else:
                ready_ids = current_ids
        previous = t


def inputs(facts, decoder=None, hands=False):
    patches = defaultdict(dict)
    if decoder:
        for f, revisions in decoder.deltas.items():
            patches[f]["revisions"] = revisions
        for f in interrupted(facts):
            patches[f]["action_in_progress"] = True
        # A corrected history cannot certify the time of an inherited
        # hand assembled entirely out of stale readings during a throw.
        pending = False
        for t in facts:
            if t["reset"]:
                pending = False
            pending |= bool(decoder.deltas.get(t["frame"]))
            if pending and not t["visible_hand"] and t["turn"] == "ready":
                patches[t["frame"]]["action_in_progress"] = True
    if hands:
        for t in facts:
            if t["hand"]:
                # Even an incomplete public history must not delete the proposal.
                # Evaluate the actual ledger projection, not a speculative pack count.
                patches[t["frame"]]["hand_candidate"] = dict(
                    t["hand"], segment=t["segment"], verified=True
                )
    return dict(patches)


FEATURES = ("strip_corroborated", "post_call_ready", "early_table_seat")


def direct_hand(row):
    tiles = [t for t in row["tiles"] if t["zone"] == "hand" and t["seat"] == 0]
    if (row.get("duplicate") or row["memory"].get("hand_pending")
            or len({t["id"] for t in tiles}) != len(tiles)
            or any(t["state"] != "clear" or not t.get("code")
                   or min(t["confidence"], t["zone_score"], t["seat_score"]) < .95
                   or any(t.get(k) for k in ("border", "inferred_link", "seat_pending",
                                             "region_conflict", "event_uncertain"))
                   for t in tiles)):
        return ()
    return tuple(sorted((t["id"], t["code"]) for t in tiles))


def observe_trials(pairs):
    """The V22.7 detector sees only anonymous pixels. Discard PackGate's
    rewritten memory entirely. A proposal is only a set of three slots."""
    import strip_reader as strip

    cv2.setNumThreads(1)
    reader = strip.StripReader(strip.selected())
    gate = strip.PackGate()
    proposals = {}

    def stream():
        for row, image in pairs:
            size = len(gate.issued)
            gate.step(row, reader.step(row, image))
            if len(gate.issued) > size:
                proposals[row["frame"]] = gate.issued[size:]
            yield row, image

    try:
        lines, hashes, facts = observe(stream())
    finally:
        reader.close()
    for t in facts:
        t["strips"] = proposals.get(t["frame"], [])
    return lines, hashes, facts


def strip_claim(history, state, group, consumed):
    """Wait for the receiving player's next discard, leaving the entire
    normal call window to native packs. Never infer a missing source."""
    now = history[-1]
    seat, codes = group["seat"], group["codes"]
    actions = state["actions"]
    if (len(actions) < 2 or now["conflicts"] or len(codes) != 3
            or len(set(group["ids"])) != 3 or len(group["slots"]) != 3
            or len({wire(s["quad"]) for s in group["slots"]}) != 3
            or codes != [s["code"] for s in group["slots"]]
            or any(p["seat"] == seat for p in now["packs"])
            or any(e["seat"] == seat and e["type"] == "set" for e in actions)):
        return
    p, following = actions[-2:]
    if (p["type"] != "play" or following["type"] != "play" or p.get("taken")
            or following["seat"] != seat or following["frame"] != now["frame"]
            or not p["frame"] < group["first_frame"] < group["frame"] < now["frame"]
            or now["frame"] - p["frame"] > 40):
        return
    river = {e["key"]: (e["seat"], e["codes"][0]) for e in actions[:-1]
             if e["type"] == "play" and not e.get("taken")}
    code = p["codes"][0]
    holes = [(r["frame"], start) for r in history for tid, face, start in r["empty"]
             if tid == p["id"] and face == code and p["frame"] - 1 <= start
             and p["frame"] < r["frame"] <= group["frame"]]
    if not holes or any(r["reads"].get(p["id"], (None,))[0] is not None
                        for r in history if r["frame"] >= holes[0][0]):
        return
    allowed = [rule for rule in rules.RULES if rules.claim(
        rule, river, p["key"], seat, codes, taken=True, consumed=consumed,
        active=state["active"]).status == "pass"]
    if not allowed:
        return
    source = dict(key=p["key"], frame=p["frame"], code=code, id=p["id"],
                  seat=p["seat"], short=False)
    pack = "strip-" + p["key"]
    return revision("claim_origin_resolved", dict(key=pack, frame=group["frame"]), now,
                    dict(source=source, action=holes[0][0], seat=seat, codes=codes,
                         rules=allowed, supplement=group["ids"], pack=pack),
                    [p["key"], following["key"]],
                    dict(empty=holes[0], receiver=[group["first_frame"], group["frame"]],
                         support=["clear_empty", "strip_corroborated", "receiver_discard"]))


def post_call(history, state):
    if len(history) < 2 or not state["actions"] or not state["clean"]:
        return
    prev, now = list(history)[-2:]
    e = state["actions"][-1]
    own = [p for p in now["packs"] if p["seat"] == 0]
    if (e["type"] != "set" or e["seat"] != 0 or len(e["codes"]) != 3
            or not e.get("from") or e.get("pending")
            or not any(p["pack"] == e["pack"] and not p.get("disputed") for p in own)
            or e["frame"] > prev["frame"] or now["frame"] - e["frame"] > 15
            or len(now["direct"]) + 3 * len(own) != 14 or not now["direct"]
            or prev["direct"] != now["direct"]
            or any(t["conflicts"] or t["discard"] or t["turn"] in ("stale","played")
                   for t in (prev, now))
            or any(t["turn"] == "ready" or t["hand"] for t in history
                   if t["frame"] >= e["frame"])):
        return
    return dict(frame=now["frame"], segment=now["segment"], verified=True,
                basis="post_call_ready", invalidated_by=[e["key"], e["from"]],
                first_frame=prev["frame"], hand=[c for _, c in now["direct"]])


def visual_confirmation(history, state, r, active):
    """A registered challenge alone cannot override memory. Bind only a
    stale single location after both rotation edges and fresh direct reads."""
    now, p, pos = history[-1], r["payload"], r["basis"]["position"]
    reads = pos["reads"]
    if (pos["anchors"] < 12 or pos["error"] > .05 or len(reads) < 3
            or [v["frame"] for v in reads[-3:]] != list(range(pos["frame"]-2,pos["frame"]+1))
            or any(v["seat"] != p["seat"] or v["vote"] < .95 for v in reads)
            or now["conflicts"] or state["holes"]):
        return
    i = next((j for j,e in enumerate(state["actions"]) if e["key"] == r["target_key"]), -1)
    if not 0 < i < len(state["actions"]) - 1:
        return
    a, b, c = state["actions"][i-1:i+2]
    if (a["key"] != r["basis"]["previous"] or b.get("taken")
            or c["type"] != "play" or c["frame"] - b["frame"] > 25
            or [s for s in active if rules.rotation(a["seat"], s, active).status == "pass"
                and rules.rotation(s, c["seat"], active).status == "pass"] != [p["seat"]]):
        return
    matches = [x for x in now["items"] if x["id"] == p["id"]]
    if len(matches) != 1:
        return
    t = matches[0]
    if (t["zone"] != "river" or t["code"] != p["code"] or t["seat"] != p["from_seat"]
            or t["frame"] >= r["evidence_frame"] or len(history) < 3):
        return
    for step in list(history)[-3:]:
        z = step["reads"].get(p["id"])
        if not z or z[:3] != (p["seat"], p["code"], True) or z[3] < .95:
            return
    return dict(frame=now["frame"], segment=now["segment"], verified=True,
                revision_id=r["revision_id"], following=c["key"], stale=t["frame"])


def enhancements(facts, states, decoder):
    """Independent additive streams. All tests are on the current prefix."""
    strip, post, seat = FEATURES
    out = {k: {} for k in FEATURES}
    states = dict(states)
    history = deque(maxlen=45)
    for t in facts:
        f = t["frame"]
        if not history or t["reset"] or history[-1]["segment"] != t["segment"]:
            history.clear()
            calls, used, positions = set(), set(), []
        history.append(t)
        if f in states:
            state = states[f]
        for r in decoder.deltas.get(f, ()):
            if r["kind"] == "seat_rechecked":
                positions.append((r, state["active"]))
            if r["kind"] == "claim_origin_resolved":
                used.add(r["payload"]["source"]["key"])
        if t["discard"]:
            options = [rev for prior in history for group in prior["strips"]
                       if (rev := strip_claim(history, state, group, used))]
            if len(options) == 1:
                out[strip][f] = dict(revisions=options)
                used.add(options[0]["payload"]["source"]["key"])
        if h := post_call(history, state):
            key = h["invalidated_by"][0]
            if key not in calls:
                calls.add(key)
                out[post][f] = dict(hand_candidate=h)
        for r, active in positions:
            if v := visual_confirmation(history, state, r, active):
                out[seat][f] = dict(visual_confirmation=v)
    return out


def combine(base, extras, enabled):
    patches = dict(base)
    for kind in enabled:
        for f, msg in extras[kind].items():
            old = patches.get(f, {})
            patch = {**old, **msg}
            if "revisions" in msg:
                patch["revisions"] = old.get("revisions", []) + msg["revisions"]
            patches[f] = patch
    return patches


def variants(pairs, matrix):
    """The original book is also run on unpatched bytes. Coalesce identical
    evidence streams, never coalesce different messages based on their score."""
    t0 = time.perf_counter()
    lines, hashes, facts = observe(pairs)
    t1 = time.perf_counter()
    base = ledger(lines)
    t2 = time.perf_counter()
    states = base.pop("states")
    full = decode(facts, states)
    decoders = {FULL: full}
    configs = {FULL: (full, True)}
    if matrix:
        decoders[ARMS[2]] = decode(facts, states, spatial=False)
        configs.update(
            {
                ARMS[1]: (None, True),
                ARMS[2]: (decoders[ARMS[2]], False),
                ARMS[3]: (full, False),
            }
        )
        for w in WIDTHS:
            name = f"beam_{w}"
            decoders[name] = full if w == 4 else decode(facts, states, w)
            configs[name] = (decoders[name], True)
    t3 = time.perf_counter()
    cache = {b"{}": base}
    books, patches = {}, {}
    for name, (dec, hands) in configs.items():
        p = inputs(facts, dec, hands)
        signature = wire(p)
        if signature not in cache:
            cache[signature] = ledger(lines, p)
        books[name] = cache[signature]
        patches[name] = p
    timing = {
        "observe": t1 - t0,
        "book": t2 - t1,
        "decoder": t3 - t2,
        "variants": time.perf_counter() - t3,
    }
    for book in cache.values():
        for play in book["plays"]:
            for candidate in play["candidates"].values():
                if (
                    candidate.get("view")
                    and rules.validate(**candidate["view"]).status != "pass"
                ):
                    raise ValueError("illegal comparison input")
    original = json.loads(
        subprocess.check_output(
            ["node", HOME / "public_stream.cjs"], input=b"\n".join(lines)
        )
    )["source"]
    books["v21"] = original
    return books, hashes, patches, decoders, timing, base


# ------------------------- Offline grading only --------------------------


def sources(games):
    from resume_score import jobs

    dirs = {g["clip"]: root / g["group"] / g["clip"] for _, g, _, root in jobs()}
    for root in (table.NEW, table.OLD):
        for p in root.glob("*/*/video.mp4"):
            dirs[p.parent.name] = p.parent
    result = {}
    for g in games:
        obs = g["observations"]
        if not obs.get("verified"):
            raise ValueError(f"unverified input {obs}")
        result[g["clip"]] = (
            dirs[g["clip"]] / "video.mp4",
            ROOT / obs["path"],
            obs["profile"],
        )
    return result


def grade_revision(r, events, viewer):
    from replay_score import side

    p = r["payload"]
    if r["kind"] == "seat_rechecked":
        return any(
            e["action"] == "PLAY"
            and side(e["seat"], viewer) == p["seat"]
            and e["code"] == p["code"]
            and abs(e["end"] * 5 - r["occurred_frame"]) <= 6
            for e in events
        )
    if r["kind"] == "seat_exit_resolved":
        return any(
            e["action"] == p["mode"].upper()
            and side(e["seat"], viewer) == p["seat"]
            and abs(e["end"] * 5 - r["basis"]["start"]) <= 7
            for e in events
        )
    s = p["source"]
    for a, b in itertools.pairwise(events):
        if (
            a["action"] == "PLAY"
            and b["action"] in ("PENG", "CHI", "GANG", "OPEN", "BU")
            and side(a["seat"], viewer) == s["seat"]
            and side(b["seat"], viewer) == p["seat"]
            and a["code"] == s["code"]
            and abs(a["end"] * 5 - s["frame"]) <= 7
            and a["tiles"][0] in b["tiles"]
            and b["time"] * 5 - 7 <= p["action"] <= b["end"] * 5 + 7
        ):
            return True
    return False


def frame_truth(job, viewer):
    from replay_score import bag, side

    path = job / "frames.jsonl"
    with open(path, "rb") if path.is_file() else gzip.open(str(path) + ".gz") as fp:
        for line in fp:
            yield bag(
                dict(t, seat=side(t["seat"], viewer)) for t in json.loads(line)["tiles"]
            )


def compare_frames(book, truth, rule, lack, old):
    from replay_score import hand, public

    result = Counter(
        frames=len(truth),
        wrong_removal_frames=0,
        new_stable_error=0,
        new_allowed_error=0,
    )
    for rec, actual, prev in zip(book["records"], truth, old["records"], strict=True):
        q = rec[rule]
        mismatch = public(q) != actual - hand(actual)
        result["raw_error"] += mismatch
        if q["rivers"] != prev[rule]["rivers"]:
            before, after = public(prev[rule]), public(q)
            for key, n in (before - after).items():
                if key[0] == "river":
                    result["river_reductions"] += n
                    if after[key] < actual[key]:
                        result["wrong_removal_frames"] += 1
        if "gates" in rec:
            g = rec["gates"][lack]
            stable = g["current_action_stable"] and g["history_resolved"]
            h = Counter(("hand", 0, c) for c in rec["hand"])
            stable_error = stable and mismatch
            compare_error = g["comparison_allowed"] and (mismatch or h != hand(actual))
            result["stable_error"] += stable_error
            result["allowed_error"] += compare_error
            result["allowed"] += g["comparison_allowed"]
            if compare_error and not prev["gates"][lack]["comparison_allowed"]:
                result["new_allowed_error"] += 1
            if (
                mismatch
                and stable
                and not (
                    prev["gates"][lack]["current_action_stable"]
                    and prev["gates"][lack]["history_resolved"]
                )
            ):
                result["new_stable_error"] += 1
    return dict(result)


def seal(hashes, patches, book):
    return [
        {"frame": i, "input_sha256": h, "emitted": sha(wire([patches.get(i), rec]))}
        for i, (h, rec) in enumerate(zip(hashes, book["records"], strict=True))
    ]


def process(args):
    from public_audit import verify_transfers
    from resume_score import score

    baseline, source, matrix, counterexample = args
    job = source[0].parent
    books, hashes, patches, decoders, timing, base = variants(pictures(source), matrix)
    graded = score(job, books)
    graded["group"] = baseline["group"]
    if graded["wall"] != baseline["wall"]:
        raise ValueError("wall mismatch")
    events = audit.read(job / "events.json")["events"]
    viewer, rule = graded["viewer"], graded["rule"]
    lack = next(
        (e["code"] for e in events if e["action"] == "LACK" and e["seat"] == viewer), ""
    )
    truth = list(frame_truth(job, viewer))
    games, frames, counter, checks = {}, {}, {}, []
    frame_cache = {}
    for name, book in books.items():
        b = graded[name]
        b["input_sha256"] = baseline["input_sha256"]
        b["unverified"] = verify_transfers(events, viewer, book)
        b["corrections"] = [
            dict(r, correct=grade_revision(r, events, viewer))
            for rec in book["records"]
            for r in rec.get("receipts", [])
            if r.get("applied_frame") == rec["frame"] and r["kind"] != "hand_candidate"
        ]
        g = games[name] = audit.scored_game(graded, baseline["cohort"], name)
        if id(book) not in frame_cache:
            frame_cache[id(book)] = compare_frames(book, truth, rule, lack, base)
        frames[name] = frame_cache[id(book)]
        if counterexample and name != "v21":
            counter[name] = [
                f
                for f in counterexample
                if book["records"][f]["gates"][lack]["current_action_stable"]
                or book["records"][f]["gates"][lack]["comparison_allowed"]
            ]
        if name == "v21":
            for old, new in zip(baseline["turns"], g["turns"], strict=True):
                if any(
                    old[k] != new[k]
                    for k in ("frame", "ok", "status", "unsafe", "wrong", "source")
                ):
                    raise ValueError(("v21 drift", job.name, old, new))
            continue
        for old, new in zip(baseline["turns"], g["turns"], strict=True):
            if old["ok"] and new["ok"]:

                def view(arm, turn):
                    return next(
                        p for p in books[arm]["plays"] if p["frame"] == turn["reported"]
                    )["candidates"][lack]["view"]

                if (
                    view(name, new) != view("v21", old)
                    or new["source"] != old["source"]
                ):
                    raise ValueError(("replaced", job.name, name, old, new))
            if new["ok"] and not old["ok"]:
                checks.append((name, new["frame"], new["source"], new["reported"]))
    prefixes = {}
    for name, _, _, _ in checks:
        if name not in prefixes:
            prefixes[name] = seal(hashes, patches[name], books[name])
    # Localize the mismatching fields only after all predictions are sealed.
    if matrix:
        from replay_score import decisions, match_plays, public

        plays = books[FULL]["plays"]
        matched = match_plays(decisions(events, viewer, 5), plays)
        for t in games[FULL]["turns"]:
            if t["status"] != "局面不符":
                continue
            at = t["frame"]
            raw = plays[matched[at]]["candidates"][lack]["raw"]
            expected = truth[at]
            actual = public(raw) + Counter(("hand", 0, c) for c in raw["hand"])
            t["missing"] = [list(k) for k in (expected - actual).elements()]
            t["surplus"] = [list(k) for k in (actual - expected).elements()]
    trace = decoders[FULL].log
    for entry in trace:
        # Offline attribution only. Missing or ambiguous time matches stay unknown.
        if entry["family"] == "seat":
            matches = [
                e
                for e in events
                if e["action"] == "PLAY" and abs(e["end"] * 5 - entry["start"]) <= 5
            ]
            if len(matches) == 1:
                correct = str((matches[0]["seat"] - viewer) % 4)
                entry["correct_branch"] = correct
                entry["generated_correct"] = any(
                    x["label"] == correct for x in entry["branches"]
                )
                entry["cut_correct"] = correct in entry["pruned"]
    cut = {
        name: [
            (r["family"], r["target"], r["generated"], r["pruned"])
            for r in d.log
            if r["pruned"]
        ]
        for name, d in decoders.items()
    }
    witnesses = [
        p["hand_candidate"] for p in patches[FULL].values() if "hand_candidate" in p
    ]
    return {
        "games": games,
        "frames": frames,
        "base_gate_audit": compare_frames(base, truth, rule, lack, base),
        "counter": counter,
        "checks": checks,
        "prefixes": prefixes,
        "trace": trace,
        "cut": cut,
        "timing": timing,
        "witnesses": witnesses,
    }


def fork(source, donor, cut):
    """A genuinely different video tail with its corresponding detector stream.

    Use the first frames of another independent segment and retime the first
    decoded frames to the splice point. No labels or fabricated image data.
    """
    yield from pictures(source, cut)
    cap = cv2.VideoCapture(str(donor[0]))
    try:
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if length >= cut + 9 and donor[2] == "candidate":
            cap.set(cv2.CAP_PROP_POS_FRAMES, cut + 1)
            for row in itertools.islice(
                signals(donor[1], donor[2], cut + 8), cut + 1, None
            ):
                ok, image = cap.read()
                if not ok:
                    raise ValueError("short fork video")
                yield row, image
            return
    finally:
        cap.release()
    offset = cut + 1
    for row, image in pictures(donor, 7):

        def shift(obj):
            if isinstance(obj, list):
                return [shift(x) for x in obj]
            if not isinstance(obj, dict):
                return obj
            out = {}
            for k, v in obj.items():
                if isinstance(v, (float, int)) and (
                    k == "frame" or k.endswith("_frame")
                ):
                    v += offset
                elif isinstance(v, (float, int)) and (k == "ms" or k.endswith("_ms")):
                    v += offset * 200
                out[k] = shift(v)
            return out

        yield dict(shift(row), reset=row["frame"] == 0 or row["reset"]), image


def prefix_run(pairs, names):
    lines, hashes, facts = observe(pairs)
    base = ledger(lines)
    states = base.pop("states")
    cache = {b"{}": base}
    result = {}
    for name in names:
        w = int(name.split("_")[-1]) if name.startswith("beam_") else 4
        d = None if name == ARMS[1] else decode(facts, states, w, name != ARMS[2])
        patches = inputs(facts, d, name not in ARMS[2:4])
        key = wire(patches)
        if key not in cache:
            cache[key] = ledger(lines, patches)
        result[name] = seal(hashes, patches, cache[key])
    return result


def verify_cut(args):
    source, donor, cut, full = args
    truncated = prefix_run(pictures(source, cut), full)
    alternate = prefix_run(fork(source, donor, cut), full)
    return {
        name: {
            "cut": cut,
            "donor": donor[0].parent.name,
            "suffix": len(alternate[name]) - cut - 1,
            "digest": sha(wire(truncated[name])),
            "passed": audit.prefix_invariance_check(
                stream, truncated[name], alternate[name]
            ),
        }
        for name, stream in full.items()
    }


class SnapshotDecoder:
    """Sparse public-snapshot input. Never feed repairs back into a sealed row.

    No table geometry exists here. A hand-off is provable only with the next
    confirmed removal and a unique receiver. No identity inference across a
    track switch without positions. No suggestions are issued by this mode.
    """

    def __init__(self):
        self.rows = deque(maxlen=3)
        self.detected = None
        self.revisions = []
        self.unknown = False
        self.log = []

    def step(self, row):
        if self.rows and row["segment"] != self.rows[-1]["segment"]:
            self.rows.clear()
        if row["memory"] is None:
            self.rows.clear()
            self.unknown = True
            self.detected = self.detected or row["frame"]
            return
        self.rows.append(row)
        if len(self.rows) < 3:
            return
        a, b, c = self.rows
        first, mid, last = [r["memory"] for r in self.rows]
        x, y, z = [{t["id"]: t for t in m["items"]} for m in (first, mid, last)]
        options = []
        consecutive = c["frame"] - a["frame"] == 2
        if (
            consecutive
            and len(x) == len(y) == len(z) == 1
            and not any(r["memory"]["packs"] for r in self.rows)
        ):
            left, center, right = [next(iter(m.values())) for m in (x, y, z)]
            if left["code"] == center["code"] == right["code"] and all(
                t["zone"] == "river" and t["frame"] == r["frame"]
                for t, r in zip((left, center, right), self.rows)
            ):
                if (
                    x.keys() == y.keys() == z.keys()
                    and left["seat"] == right["seat"] != center["seat"]
                ):
                    repair = deepcopy(mid)
                    repair["items"][0]["seat"] = left["seat"]
                    options.append(
                        branch(
                            "seat",
                            rules.passed("同一槽位前后读数相符"),
                            ["continuity"],
                            repair,
                        )
                    )
                elif x.keys() == y.keys() != z.keys():
                    options.append(
                        branch("identity", rules.unknown("编号变化，无几何位置"))
                    )
        # A pack confirmed in two successive observations and the explicit
        # disappearance of exactly one stale source, never a name-only drop.
        for p in mid["packs"]:
            if any(q["pack"] == p["pack"] for q in first["packs"]):
                continue
            if (
                len(set(p["ids"])) != len(p["ids"])
                or not all(i in z and i in y for i in p["ids"])
                or not any(
                    q["pack"] == p["pack"]
                    and q["ids"] == p["ids"]
                    and q["codes"] == p["codes"]
                    and q["seat"] == p["seat"]
                    for q in last["packs"]
                )
            ):
                continue
            removed = set(y) - set(z)
            if len(removed) != 1 or set(z) - set(y) or c["frame"] != b["frame"] + 1:
                continue
            key = next(iter(removed))
            t = y[key]
            if (
                t["zone"] != "river"
                or t != x.get(key)
                or t["frame"] >= p["first_frame"]
            ):
                continue
            if not all(
                y[i]["zone"] == z[i]["zone"] == "meld"
                and y[i]["code"] == z[i]["code"] == code
                and y[i]["seat"] == z[i]["seat"] == p["seat"]
                for i, code in zip(p["ids"], p["codes"])
            ):
                continue
            verdict = rules.claim(
                "cs-v1",
                {key: (t["seat"], t["code"])},
                key,
                p["seat"],
                p["codes"],
                taken=True,
            )
            repair = deepcopy(mid)
            repair["items"] = [u for u in repair["items"] if u["id"] != key]
            options.append(
                branch("pickup", verdict, ["new_group", "single_departure"], repair)
            )
        for p in last["packs"]:
            if any(q["pack"] == p["pack"] for q in mid["packs"] + first["packs"]):
                continue
            if not p["first_frame"] <= b["frame"] < c["frame"] == b["frame"] + 1:
                continue
            sources = [i for i in p["ids"] if i in x and x[i]["zone"] == "river"]
            if len(sources) != 1 or not all(
                i in y
                and y[i]["zone"] == "meld"
                and y[i]["seat"] == p["seat"]
                and y[i]["code"] == code
                and y[i]["frame"] == b["frame"]
                for i, code in zip(p["ids"], p["codes"])
            ):
                continue
            k = sources[0]
            verdict = rules.claim(
                "cs-v1",
                {k: (x[k]["seat"], x[k]["code"])},
                k,
                p["seat"],
                p["codes"],
                taken=True,
            )
            repair = deepcopy(mid)
            repair["packs"].append(dict(p, frame=b["frame"], ms=b["t_ms"]))
            options.append(
                branch("pack", verdict, ["receiver", "transferred_id"], repair)
            )
        if options:
            self.detected = c["frame"]
            winner, live, pruned = choose(options, 4)
            self.log.append(
                {
                    "frame": c["frame"],
                    "live": live,
                    "pruned": pruned,
                    "reasons": [t["reason"] for t in options],
                }
            )
            if winner:
                self.revisions.append((c["frame"], b["frame"], winner["result"]))
            else:
                self.unknown = True


def faults():
    pairs = audit.read(ROOT / "build/v22/01-baseline/fault-pairs.json")
    output = []
    for pair in pairs:
        row = {"kind": pair["answer"]["kind"], "clip": pair["answer"]["clip"]}
        for arm in ("control", "variant"):
            d = SnapshotDecoder()
            audit.replay_fixture(pair[arm], d.step)
            row[arm] = dict(
                audit.grade_fixture(
                    pair, arm, d.revisions, detected_at=d.detected, unknown=d.unknown
                ),
                trace=d.log,
            )
        output.append(row)
    return {
        "false_control": sum(r["control"]["false_correction"] for r in output),
        "false_clean_occluded": sum(
            r["variant"]["false_correction"]
            for r in output
            if r["kind"] in ("clean", "occluded")
        ),
        "total": len(output),
        "repairable": sum(p["answer"]["expected"] == "repair" for p in pairs),
        "repaired": sum(r["variant"]["first_repair"] is not None for r in output),
        "false_correction": sum(
            r[k]["false_correction"] for r in output for k in ("control", "variant")
        ),
        "controls": len(output),
        "pairs": output,
    }


def fixed_pairs(before, after):
    pairs = []
    for a, b in zip(before, after, strict=True):
        rows = audit.audit_turns(a)
        for i, r in enumerate(rows[:-1]):
            if r["first_gap"] == audit.PAUSED:
                pairs.append(
                    dict(
                        seed=a["seed"],
                        frame=r["frame"],
                        next=b["turns"][i + 1]["frame"],
                        avoided=b["turns"][i]["ok"],
                        **audit.recovery(b["turns"], i),
                    )
                )
    return dict(
        audit.recovery_summary(pairs),
        recovered=[
            [r["seed"], r["frame"], r["next"]]
            for r in pairs
            if r["next_turn_recovered"]
        ],
    )


def summarize(old, runs, name):
    trial = [r["games"][name] for r in runs]
    result = audit.compare(old, trial)
    result["fixed_paused"] = fixed_pairs(old, trial)
    counts = Counter()
    for r in runs:
        counts.update(r["frames"][name])
    result["frame_audit"] = dict(counts)
    result["fixed_counterexamples_failed"] = sum(
        len(r["counter"].get(name, [])) for r in runs
    )
    checks = [c for g in trial for c in g.get("prefix_checks", [])]
    result["cuts"] = len(checks)
    result["prefix_invariance_check"] = (
        all(x is True for x in checks) if checks else None
    )
    result["lost_count"] = len(result["lost_v21_turns"])
    result["retained_original"] = result["auto_ok"] - len(result["added_turns"])
    result["original_extras"] = sum(g["extras"] for g in old)
    result["correction_counts"] = dict(
        Counter(c["kind"] for g in trial for c in g["corrections"])
    )
    return result


def evaluate(workers):
    start = time.monotonic()
    baseline = audit.load_baseline(verify_inputs=True)
    if len(baseline) != 170 or sum(len(x["turns"]) for x in baseline) != 796:
        raise ValueError("baseline denominator")
    src = sources(baseline)
    fixtures = audit.read(ROOT / "build/v22/02-ledger/summary.json")["interface_test"]
    unstable = [
        x["frame"]
        for x in audit.read(ROOT / "outputs/识别瓶颈复核-20261230/prefix.json")[
            "differences"
        ]
    ]
    if len(set(unstable)) != 30:
        raise ValueError("counterexamples")

    def length(path):
        cap = cv2.VideoCapture(str(path[0]))
        try:
            return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()

    donors = sorted(
        (s for s in src.values() if s[2] == "candidate"), key=length, reverse=True
    )
    jobs = [
        (
            b,
            src[b["clip"]],
            b["cohort"] == "A",
            unstable if b["clip"] == fixtures["clip"] else [],
        )
        for b in baseline
    ]
    runs = []
    with ProcessPoolExecutor(workers) as pool:
        todo = []
        for i, r in enumerate(pool.map(process, jobs), 1):
            runs.append(r)
            old = baseline[i - 1]
            g = r["games"][FULL]
            cuts = defaultdict(set)
            for name, frame, evidence, reported in r["checks"]:
                for cut in (evidence, reported):
                    cuts[cut].add(name)
            donor = next(s for s in donors if s[0].parent.name != g["clip"])
            for cut, names in cuts.items():
                original = {k: r["prefixes"][k] for k in sorted(names)}
                todo.append(
                    (r, pool.submit(verify_cut, (src[g["clip"]], donor, cut, original)))
                )
            del r["prefixes"]
            r["prefix"] = []
            if (
                i % 10 == 0
                or cuts
                or any(t["wrong"] or t["unsafe"] for t in g["turns"])
            ):
                info = audit.compare([old], [g])
                print(
                    i,
                    g["cohort"],
                    g["seed"],
                    "net",
                    info["delta_vs_v21"],
                    "safety",
                    info["wrong_or_late"],
                    info["unpaused_public_error"],
                    info["false_correction"],
                    "cuts",
                    len(todo),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        for i, (r, future) in enumerate(todo, 1):
            result = future.result()
            for name, check in result.items():
                r["games"][name]["prefix_checks"].append(check["passed"])
                r["prefix"].append(dict(name=name, **check))
            print(
                "prefix",
                i,
                len(todo),
                all(t["passed"] is True for t in result.values()),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    report = {
        "implementation": {
            str(p.relative_to(ROOT)): audit.digest(p)
            for p in (
                HOME / "event_decode.py",
                HOME / "public_rules.py",
                HOME / "web/event_book.js",
                HOME / "event_stream.cjs",
                HOME / "draw_witness.py",
                HOME / "table_witness.py",
                HOME / "soft_faces.py",
                HOME / "event_audit.py",
                ROOT / "build/v18/core/mingju_review",
            )
        },
        "elapsed": round(time.monotonic() - start, 2),
        "workers": workers,
        "groups": {},
        "fixed_unstable": {"clip": fixtures["clip"], "frames": unstable},
        "physical_prefix_cuts": len(todo),
        "games": runs,
    }
    for cohort in "ABC":
        report["groups"][cohort] = {}
        for group in ("regular", "stress"):
            ids = [
                i
                for i, b in enumerate(baseline)
                if b["cohort"] == cohort and b["group"] == group
            ]
            report["groups"][cohort][group] = {
                name: summarize(
                    [baseline[i] for i in ids], [runs[i] for i in ids], name
                )
                for name in runs[ids[0]]["games"]
            }
    reg = [i for i, b in enumerate(baseline) if b["group"] == "regular"]
    report["fixed_regular"] = fixed_pairs(
        [baseline[i] for i in reg], [runs[i]["games"][FULL] for i in reg]
    )
    report["all"] = summarize(baseline, runs, FULL)
    return report


def run(out, workers=6):
    out.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    f = faults()
    save("fault_eval.json", f)
    report = evaluate(workers)
    save("ablation.json", report)
    audit.write_turns(
        out / "v22a_turns.csv", [r["games"][FULL] for r in report["games"]]
    )
    write_report(out, report, f)
    for cohort in report["groups"].values():
        for group in cohort.values():
            for name, arm in group.items():
                if any(
                    arm[k]
                    for k in (
                        "wrong_or_late",
                        "unpaused_public_error",
                        "lost_count",
                        "false_correction",
                        "fixed_counterexamples_failed",
                        "changed_after_report",
                    )
                ):
                    raise ValueError(("safety regression", name))
                if arm["added_turns"] and (
                    arm["prefix_invariance_check"] is not True
                    or arm["cuts"] != 2 * len(arm["added_turns"])
                ):
                    raise ValueError(("prefix failure", name))
                if any(
                    arm["frame_audit"].get(k)
                    for k in (
                        "wrong_removal_frames",
                        "new_stable_error",
                        "new_allowed_error",
                    )
                ):
                    raise ValueError(("frame regression", name))
    if f["false_correction"] or report["fixed_regular"]["anchors"] != 86:
        raise ValueError("control or denominator failure")


def explanation(turn, case):
    status = turn["status"]
    if status == "无候选":
        return {
            "unseen": "摸牌正面未见",
            "read_not_booked": "摸牌读到未核实",
            "PENG": "碰后余牌",
            "CHI": "吃后余牌",
        }.get(case, "整手未核实")
    if status == "未定位":
        return "碰后未定位" if case == "unlocated" else status
    if status == "时点过晚":
        return "吃后过晚"
    if status == "局面不符":
        zones = {t[0] for t in turn["missing"] + turn["surplus"]}
        return (
            "局面不符（"
            + "、".join(
                word
                for k, word in [("river", "牌河"), ("meld", "副露"), ("hand", "手牌")]
                if k in zones
            )
            + "）"
        )
    if any(p[0] == "gap" for p in turn["pending"]):
        return "吻合暂停（开局缺口）"
    if turn["pending"]:
        return "吻合暂停（动作待核对）"
    if turn["gaps"]:
        return "吻合暂停（轮转或长间隔）"
    return "吻合暂停（视觉分歧）"


def write_report(out, report, fault):
    groups = report["groups"]
    a = groups["A"]["regular"]
    full = a[FULL]
    total = report["all"]
    fixed = report["fixed_regular"]
    n = total["frame_audit"]
    records = [x["games"][FULL] for x in report["games"]]
    cases = {
        (r["seed"], r["frame"]): r.get("case")
        for r in audit.read(ROOT / "build/v22/04-hand/draw_audit.json")["turns"]
    }

    remaining = Counter()
    lines = []
    attempts = 0
    for game in records:
        if (game["cohort"], game["group"]) != ("A", "regular"):
            continue
        seed = game["seed"]
        bad = [t for t in game["turns"] if not t["ok"]]
        lines.append(f"### {seed}　剩余 {len(bad)}/{len(game['turns'])} 手")
        lines.append("")
        if not bad:
            lines.extend(["全手合格。", ""])
            continue
        for t in bad:
            reason = explanation(t, cases.get((seed, t["frame"])))
            remaining[reason] += 1
            attempts += 1
            details = [t["blocked"]]
            for key, label in (("missing", "少记"), ("surplus", "多记")):
                if t.get(key):
                    details.append(
                        label + "、".join(f"{s}家{z}{c}" for z, s, c in t[key])
                    )
            if t["pending"]:
                details.append("待核对 " + "、".join(p[0] for p in t["pending"]))
            if t["gaps"]:
                details.append(
                    "缺口 "
                    + "、".join(
                        dict.fromkeys(
                            f"{g['start']}–{g['frame']} {g['reason']}"
                            for g in t["gaps"]
                        )
                    )
                )
            info = "。".join(d for d in details if d)
            lines.append(
                f"- 截止 {t['frame']}，取证 {t['source'] if t['source'] is not None else '无'}，{reason}。{info}。"
            )
        lines.append("")
    if attempts != 81 - full["auto_ok"]:
        raise ValueError("residual denominator")
    report_lines = [
        "# 明局 V22.6 公开动作局部解码与 V22A 同片消融",
        "",
        f"常规 A 组从 {a['v21']['auto_ok']}/81 到 **{full['auto_ok']}/81（{full['auto_ok'] / 81:.1%}）**。固定的 86 对历史暂停后下一手恢复 {fixed['next_turn_recovered']} 对。结果限于已开分的合成开发片。V14 入口、模型、原始观测、5 fps 和 B10 保持原样。",
        "",
        "## A 组常规消融",
        "",
        "|方案|合格|净增|获益盘|去最佳盘|固定暂停后下一手|三手内|本版暂停后下一手|错或迟|漏停|丢失|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in (*ARMS, *(f"beam_{w}" for w in WIDTHS)):
        r = a[name]
        x, y = r["fixed_paused"], r["paused_followups"]
        report_lines.append(
            f"|{name}|{r['auto_ok']}/81|{r['delta_vs_v21']:+}|{r['helped_games']}|{r['drop_best_game_delta']:+}|{x['next_turn_recovered']}/{x['anchors']}|{x['within_3_recovered']}/{x['anchors']}|{y['next_turn_recovered']}/{y['pairs']}|{r['wrong_or_late']}|{r['unpaused_public_error']}|{r['lost_count']}|"
        )
    report_lines.extend(
        [
            "",
            "固定暂停按原 V21 吻合仍暂停且有下一手的全部机会计。同盘可有多个起点。另按各版自身暂停重新选取，分母会改变。按盘首错的避免、下一手、三手内和直至终盘未恢复见 JSON 的 recovery_after_v21_first_issue。宽度对照包含 04、05 和 06，主列取 4。分支按独立证据种类排序，曾因宽度截断的争议不自动更正。相同消息流复用同一份牌谱结果。",
            "",
            "## 全组完整回放",
            "",
            "|组别|盘|V21|V22A|净增|获益盘|去最佳盘|原暂停后下一手|错或迟|漏停|丢失|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cohort in "ABC":
        for group, title in [("regular", "常规"), ("stress", "专项")]:
            subset = groups[cohort][group]
            r = subset[FULL]
            x = r["fixed_paused"]
            report_lines.append(
                f"|{cohort} {title}|{r['games']}|{subset['v21']['auto_ok']}/{r['turns']}|{r['auto_ok']}/{r['turns']}|{r['delta_vs_v21']:+}|{r['helped_games']}|{r['drop_best_game_delta']:+}|{x['next_turn_recovered']}/{x['anchors']}|{r['wrong_or_late']}|{r['unpaused_public_error']}|{r['lost_count']}|"
            )
    base_gate = Counter()
    for r in report["games"]:
        base_gate.update(r["base_gate_audit"])
    winners = [f"{seed} 的 {start} → {end}" for seed, start, end in fixed["recovered"]]
    cut = report["physical_prefix_cuts"]
    report_lines.extend(
        [
            "",
            f"常规固定暂停对从 0/86 到 {fixed['next_turn_recovered']}/86。恢复位置为{'、'.join(winners) or '无'}。三手内 {fixed['within_3_recovered']}/86，至终盘未恢复 {fixed['never_recovered']}/86。专项不进入这 86 对。",
            "",
            "## 安全与前缀",
            "",
            f"- 未修订的 02 共有 {base_gate['stable_error']} 帧错误稳定公开局面，{base_gate['allowed_error']} 帧允许取证但局面不符。06 拦截失去连续依据的整手、余牌回退到更早缓存和修订后整手不可见的情况。短暂待定后需全手同号同面直接复读，原取证帧保留。",
            f"- 全链路 {total['turns']} 手，错误或迟到比较 {total['wrong_or_late']}，弃牌截止未暂停的错误公开局面 {total['unpaused_public_error']}，丢失合格手 {total['lost_count']}，多报 {total['extras']}（原版 {total['original_extras']}），已报变化 {total['changed_after_report']}，修订错误 {total['false_correction']}。原合格手逐手核对取证时刻和完整比较输入。",
            f"- 共 {n['frames']} 帧，原始牌谱不符 {n['raw_error']} 帧。错误稳定公开局面 {n.get('stable_error', 0)} 帧，其中新增 {n.get('new_stable_error', 0)} 帧。门控允许但手牌或公开牌不符 {n.get('allowed_error', 0)} 帧，其中新增 {n.get('new_allowed_error', 0)} 帧。上述逐帧指标与实际弃牌错误比较分开。修订后同座同名河牌数低于原牌谱且低于当帧真值 {n.get('wrong_removal_frames', 0)} 帧。",
            f"- 02 固定 30 帧逐一复核，动作稳定或允许比较的帧数 {total['fixed_counterexamples_failed']}。全链路新增 {len(total['added_turns'])} 手，取证及报出共 {total['cuts']} 次检查，结果 {total['prefix_invariance_check']}。含消融共 {cut} 个去重切点，逐切点重新解码至当帧，另从头重放相同前缀拼接另一盘 8 帧像素与观测。逐帧比对图像和底层观测摘要、修订、公开计数、整手、四种门控和首次报出。",
            f"- 18 对可控造错中有 {fault['repairable']} 个可修，修复 {fault['repaired']} 个。各 3 例的座位错、滞留弃牌、漏副露已修复。3 个换号缺少坐标，保留未知。3 个干净与 3 个遮挡反例、全部 18 条原始对照合计误改 {fault['false_correction']}。稀疏快照的诊断不计入整手。",
            "",
            "## 获益与限制",
            "",
            "以下按真实弃牌截止帧列出全链路净新增，不重复累加单项效果。",
            "",
            *[
                f"- {g['cohort']} 组{'常规' if g['group'] == 'regular' else '专项'} {g['seed']}，新增 {', '.join(str(f) for w, f in total['added_turns'] if w == g['wall'])}。"
                for g in records
                if any(w == g["wall"] for w, f in total["added_turns"])
            ],
            "",
            "A 组原暂停后的恢复与全组历史恢复分开。宽度 4 到 8 收益相同时保留 4。宽度更小的回放可能在几何证据抵达前已剪枝，之后即使剩一条，也不能据此证明唯一性。这个差异包括截断后保留暂停的代价。相关修订、分支与原有缺口见 ablation.json 的 games、trace、cut。",
            "",
            "通过 event_stream.cjs 发送声明式修订和增量手牌，评分与观测分离。",
            "",
            "## 剩余手数与下一步",
            "",
            "按第一项不合格条件互斥计数。局面不符按实测字段组合分组，吻合仍暂停按开局、待核对动作、轮转间隔、视觉分歧依次归类。同手可能还有其他疑点，见逐手明细。",
            "",
            "|原因|手数|",
            "|---|---:|",
            *[f"|{reason}|{count}|" for reason, count in remaining.most_common()],
            f"|合计|{attempts}|",
            "",
            "建议先试 07 的接收区整排与手臂取放轨迹，检查小副露、同名来源和漏定位，单列原有历史缺口仍在的手。08 先对摸牌未见正面与过晚窗口做同墙清晰帧缓存对照。历史不完整仍需独立证据。增加宽度不能补回缺失观测。",
            "",
            "## A 组常规逐盘",
            "",
            "座位 0、1、2、3 分别为本人、右家、对家、左家。river 为牌河，meld 为副露，hand 为手牌。截止和取证均为原片零基帧。",
            "",
            *lines,
            "## 复算范围",
            "",
            f"本机 {report['workers']} 个进程，含前缀复算约 {report['elapsed']:.1f} 秒。A 使用封存 candidate。B 从 v19、C 从 v16/v17/v182 观测恢复 V21 占位与成组处理，170 盘均复核原片和观测摘要。04 使用冻结温度 1.5，05 取 6 秒窗。局部输入只有当前及既往画面与封存观测。按四种规则与定缺分支封存后，评分端才选择实际规则、读标注和调用 lesson.py/B10。稀疏快照、常规和专项分别计分。",
            "",
            "` .venv/bin/python -B brain/vision/tiles/event_decode.py --out build/v22/06-decode `",
            "",
        ]
    )
    (out / "report.md").write_text("\n".join(report_lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.out, args.workers)

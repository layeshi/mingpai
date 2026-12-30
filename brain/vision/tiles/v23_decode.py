"""V23 core. Anonymous video/track pairs in, sealed first publications out.

No training, model loading, or label access on the observation/decoder path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import continuity_witness as cw
import event_decode as d
import event_trials as trials
import public_rules as rules
import table_witness as table
from draw_witness import DrawWitness
from action_memory import PUBLIC_MS
from event_trials import require

audit = d.audit
ROOT = d.ROOT
FULL = "v23_core_full"
FEATURES = ("opening", "upgrade", "self_hu", "slow_gap", "late")
ARMS = {"v21": (), "v22": (), **{"v22+" + f: (f,) for f in FEATURES}, FULL: FEATURES,
        **{"without_"+f:tuple(x for x in FEATURES if x!=f) for f in FEATURES}}


def point(tile):
    return np.mean(tile["quad"], axis=0)


def direct(t):
    return t.get("state") == "clear" and not any(t.get(k) for k in
        ("inferred_link", "region_conflict", "border", "event_uncertain"))


def carried_slots(row, image, anchors):
    """Probe the old footprint, never the moving destination. No face inference."""
    f = row["frame"]
    moving = [t for t in row["tiles"] if t["state"] == "carried" and
              t["surface"] == "face" and not t["border"] and t["score"] >= .4]
    anchors[:] = [(v, t) for v,t in anchors if f-v.frame <= 6]
    if not anchors and not moving:
        return []
    now = table.observe(row, image)
    holes = []
    for old,t in anchors:
        reg = cw.TRACKER.register(old, now, exclude=(t["id"],))
        q = np.float32(t["quad"])
        ev = cw.SLOT.check(image, q, reg, now)
        if not ev.get("xy") or ev["support"] < 10 or ev["fit_rms"] > .10:
            continue
        xy = np.array(ev["xy"])
        width = ev["scale"]
        if any(math.dist(p.p,xy) < .70*width for p in now.patches.values()):
            continue
        # The centre of an airborne tile can be over felt even when its
        # projected skirt is masked. Record this separately from clear_empty.
        x,y = map(round,xy)
        radius = max(3,round(width*.25))
        patch = image[y-radius:y+radius+1,x-radius:x+radius+1]
        if not patch.size or not now.felt:
            continue
        h,s,v = cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
        cloth = abs(float(np.median(h))-now.felt[0]) <= 5 and s.min() > 85 and v.std() < 8
        if ev["state"] != "clear_empty" and not cloth:
            continue
        rows = []
        for seat in rules.SEATS:
            points = [z.p for z in now.patches.values() if z.zone == "river" and z.seat == seat]
            if len(points) < 3:
                continue
            line = sorted(points, key=lambda p: math.dist(p,xy))
            step = line[0]-line[1]
            if (.65*width < np.linalg.norm(step) < 2.3*width and
                math.dist(line[0]+step,xy) < .55*width and
                math.dist(line[1]-step,line[2]) < .6*width):
                rows.append(seat)
        holes.append(dict(id=t["id"], origin=old.frame, frame=f, xy=ev["xy"],
                          state=ev["state"], support=ev["support"], cloth=bool(cloth), rows=rows))
    anchors.extend((now,t) for t in moving)
    return holes


def face_rows(tiles):
    """Only row geometry and IDs, never opponents' private face values."""
    result = {}
    for seat in (1,2,3):
        group = [t for t in tiles if t["zone"]=="hand" and t["seat"]==seat and
                 t["surface"]=="face" and not t["border"] and not t.get("inferred_link") and
                 (t.get("seat_score") or 0)>.90 and (t.get("zone_score") or 0)>.55]
        if len(group)<7:
            continue
        points = np.array([point(z) for z in group])
        order = np.argsort(points[:,np.ptp(points,axis=0).argmax()])
        pts = points[order]
        delta = pts[-1]-pts[0]
        pitch = np.linalg.norm(delta)/(len(pts)-1)
        if pitch < 4:
            continue
        steps = np.linalg.norm(np.diff(pts,axis=0),axis=1)/pitch
        error = abs((pts-pts[0])@np.array([-delta[1],delta[0]]))/np.linalg.norm(delta)/pitch
        if .5<steps.min() and steps.max()<2.25 and error.max()<.45:
            result[seat] = [group[i]["id"] for i in order]
    return result


def observe(pairs):
    """Same six-second V22 table features and direct hand reader, plus V23.1."""
    cv2.setNumThreads(1)
    opening, gap, hand = cw.OpeningWitness(), cw.SlowGapWitness(), DrawWitness()
    lines, hashes, facts, anchors = [], [], [], []
    current = []
    def feed():
        for row,image,book in cw.snapshots(pairs):
            if not facts or row["reset"] or row["segment"] != facts[-1]["segment"]:
                anchors.clear()
            line = d.wire(row)
            lines.append(line)
            stamp = hashlib.sha256(image)
            stamp.update(line)
            hashes.append(stamp.hexdigest())
            current.append((row, hand.step(row), opening.step(row,image,book),
                            gap.step(row,image,book), carried_slots(row,image,anchors)))
            yield row,image
    for view in table.replay(feed(), windows=(6,), compare=False):
        row, proposal, start, slow, carried = current.pop()
        m = row["memory"]
        tiles = row["tiles"]
        own = [z for z in tiles if z["zone"]=="hand" and z["seat"]==0]
        public = [z for z in tiles if z["zone"] in cw.PUBLIC and z.get("code")]
        river = [z for z in public if z["zone"]=="river"]
        slots = [x for x in view["windows"][6] if x["zone"]=="river"]
        facts.append(dict(frame=row["frame"], segment=row["segment"], reset=row["reset"],
            hand=proposal, direct=d.direct_hand(row), strips=[],
            reads={z["id"]:(z["seat"],z["code"],direct(z),z.get("seat_score") or 0,
                              z.get("river_scores") or []) for z in river},
            discard=any(u["kind"]=="discard" for u in row["changes"]),
            clear_ids={(z["id"],z["code"]) for z in own if z["state"]=="clear" and
                       z.get("code") and not z.get("inferred_link")},
            visible_hand=any(z["code"] and z["state"]=="clear" for z in own),
            back=Counter(z["seat"] for z in tiles if z["zone"]=="hand" and z["seat"]!=0
                         and z["surface"]=="back" and not z["border"]),
            flip=view["flip"], challenges=view["challenges"],
            empty=[(x["ref"],x["code"],x["origin"]) for x in slots if x["state"]=="clear_empty"],
            occupied={(x["ref"],x["code"]) for x in slots if x["state"]=="occupied"},
            groups=view["melds"], cells=[x for x in view["maps"][6] if x["zone"]=="meld"],
            leads=view["leads"][6], items=m["items"], updates=m["updates"], packs=m["packs"],
            conflicts=m["conflict"], turn=m["turn"]["state"], opening=start, slow_gap=slow,
            rows=face_rows(tiles),
            questions={z["id"] for z in tiles if z.get("seat_pending") and z.get("code")},
            carried=carried, public={t["id"]:t for t in public}))
    return lines, hashes, facts, dict(openings=opening.results, gaps=gap.results)


def ledger(lines, patch):
    data = list(lines)
    for f,msg in patch.items():
        data[f] = d.wire({**json.loads(data[f]), **msg})
    return json.loads(subprocess.check_output(["node", HOME/"v23_stream.cjs", "--trial"],
                                               input=b"\n".join(data)))


def seat_exit(history, state, resolved):
    if len(state["actions"])<2 or not history:
        return
    a,b = state["actions"][-2:]
    if a["type"] != "play" or b["type"] != "play" or a.get("taken") or a.get("pending"):
        return
    if b["frame"] != history[-1]["frame"] or not 0 < b["frame"]-a["frame"] <= 50:
        return
    turns = [e for e in state["exits"] if a["frame"] < e["start"] < b["frame"]]
    if len(turns) != 1 or turns[0]["kind"] != "unknown":
        return
    e, start = turns[0], turns[0]["start"]
    # HU can also leave the winning discard visible. The frozen turnover
    # protocol defines a 2200 ms response window. Inside it abstain.
    if (not 11 < start-a["frame"] <= 25 or e["key"] in resolved or
        e["frame"] >= b["frame"] or b["frame"]-e["frame"]>25):
        return
    window = [t for t in history if a["frame"] < t["frame"] <= b["frame"]]
    signal = [t["frame"] for t in window if e["seat"] in t["flip"] and
              start <= t["frame"] <= e["frame"]+2]
    active = [s for s in state["active"] if s not in resolved.values()]
    if rules.exit_seat("sc-v1",a["seat"],e["seat"],b["seat"],active,len(signal)>=2).status != "pass":
        return
    tid,code = a["id"],a["codes"][0]
    if any(ref==tid and c==code for t in window for ref,c,_ in t["empty"]):
        return
    seen = [t["frame"] for t in window if (tid,code) in t["occupied"]]
    if (len(seen)<6 or not any(start<=f<=e["frame"] for f in seen) or
        any(y-x>3 for x,y in itertools.pairwise([a["frame"],*seen,b["frame"]]))):
        return
    return d.revision("self_hu_exit_resolved",e,history[-1],
        dict(rule="sc-v1",seat=e["seat"],prior=a["key"],following=b["key"]),
        [a["key"],b["key"]],dict(start=start,row_turnover=signal,occupied=seen,slot=tid,
                                  active=active,code=code))


def fourth(history, actions, known, active=rules.SEATS):
    t = history[-1]
    for u in t["updates"]:
        if u["kind"]!="pack_upgraded":
            continue
        pack = u["pack"]
        chain = [e for e in actions if e.get("pack")==pack]
        if len(chain)!=2:
            continue
        old,up = chain
        if (old["type"]!="set" or up["type"]!="change" or up["frame"]!=t["frame"] or
            rules.upgrade((old["seat"],old["codes"]),up["seat"],up["codes"]).status!="pass"):
            continue
        origin = known.get(old["key"]) or old.get("from")
        if not origin or origin=="self":
            continue
        code = old["codes"][0]
        check = next((x for x in t["updates"] if x["kind"]=="fourth_checked" and x["pack"]==pack),None)
        if not check or len(set(up["ids"]))!=4:
            continue
        # A direct open kong can first be detected as a triple. Require an
        # independent discard by its owner, then a new legal turn. Leave
        # already linked upgrades alone unless their verified first sighting
        # actually closes the confirmation delay.
        between = [a for a in actions if old["frame"]<a["frame"]<up["frame"]]
        if (not any(a["type"]=="play" and a["seat"]==old["seat"] for a in between) or
            between[-1]["type"]!="play" or between[-1].get("taken") or
            rules.rotation(between[-1]["seat"],old["seat"],active).status!="pass" or
            not between[-1]["frame"]<check["first_frame"]<=up["frame"]):
            continue
        if up.get("from") and not (check["first_frame"]<=between[-1]["frame"]+25<up["frame"]):
            continue
        payload = dict(pack=pack,seat=old["seat"],prior=old["key"],origin=origin,code=code,
                       action=check["first_frame"])
        deps = [old["key"],origin]
        # A different track can briefly be labelled as a fifth copy while
        # crossing to another set. Require its exact ID, an independent source,
        # repeated reception and absence from river memory, never face alone.
        shadows = [x for x in actions if x["type"]=="play" and old["frame"]<x["frame"] and
                   not x.get("taken") and x["codes"]==[code] and x["key"]!=origin]
        if len(shadows)==1:
            x = shadows[0]
            for y in actions:
                if (y["type"]!="set" or not y.get("from") or y.get("pending") or
                    y["seat"]!=x["seat"] or x["id"] not in y["ids"] or code in y["codes"] or
                    not x["frame"]<y["frame"]<up["frame"] or y["frame"]-x["frame"]>25 or
                    not any(z["key"]==y["from"] and z["frame"]<x["frame"] for z in actions)):
                    continue
                received = [h["frame"] for h in history if x["frame"]<h["frame"]<=y["frame"]
                    and (z:=h["public"].get(x["id"])) and z["zone"]=="meld"
                    and z["seat"]==y["seat"] and z["code"] in y["codes"] and direct(z)]
                if len(received)>=2 and not any(z["zone"]=="river" and z["id"]==x["id"] for z in t["items"]):
                    payload.update(shadow=x["key"],receiver=y["key"],received=received)
                    deps.extend([x["key"],y["key"],y["from"]])
        yield d.revision("upgrade_origin_inherited",up,t,payload,deps,
                         dict(fourth=check["observation"],first=check["first_frame"]))


def triple(e,t):
    if len(set(e["ids"]))!=3:
        return False
    return all((x:=t["public"].get(i)) and x["zone"]=="meld" and x["seat"]==e["seat"]
               and x["code"]==c and direct(x) for i,c in zip(e["ids"],e["codes"]))


def claim(e, t, s, action, basis, **extras):
    river = {s["key"]:(s["seat"],s["code"])}
    allowed = [rule for rule in rules.RULES if
               rules.claim(rule,river,s["key"],e["seat"],e["codes"],taken=True).status=="pass"]
    if not allowed:
        return
    return d.revision("claim_origin_resolved",e,t,dict(source=s,seat=e["seat"],pack=e["pack"],
        codes=e["codes"],action=action,rules=allowed,**extras),
        [s["key"]]+[k for x in extras.get("duplicates",[]) for k in (x["key"],x["pack_key"])],basis)


def duplicate_drop(x,actions,t):
    """An apparent discard occupies one slot of a previously confirmed meld."""
    tile = t["public"].get(x["id"])
    if not tile or not direct(tile) or (tile.get("zone_score") or 0) >= .75:
        return
    for p in actions:
        if p["type"]!="set" or not p.get("from") or p.get("pending") or p["seat"]!=x["seat"]:
            continue
        others = [z for z in t["public"].values() if z["zone"]=="meld" and z["seat"]==x["seat"]]
        if Counter(z["code"] for z in others)+Counter(x["codes"])!=Counter(p["codes"]):
            continue
        pts = np.array([point(z) for z in others+[tile]])
        size = math.sqrt(cv2.contourArea(np.float32(tile["quad"])))
        distances = sorted(math.dist(a,b)/size for a,b in itertools.combinations(pts,2))
        if len(pts)==3 and .65<distances[0] and distances[1]<1.55 and sum(distances[:2])-distances[2]<.08:
            return dict(**cw.endpoint(x),id=x["id"],pack_key=p["key"],zone="river")


def late_origin(history, state, e, used):
    """Two independent paths: a tracked dropped tile or a short airborne pickup."""
    actions = state["actions"]
    t = history[-1]
    before = actions[:actions.index(e)]
    if not before or before[-1]["type"]!="play" or t["conflicts"]:
        return
    prior = before[-1]
    if e["frame"]-prior["frame"]>50 or prior.get("taken"):
        return
    now = t["frame"]
    index = {h["frame"]:h for h in history}
    if e["frame"] not in index:
        return
    seen = [h for h in history if e["frame"]-2<=h["frame"]<=e["frame"]+4 and triple(e,h)]
    if len(seen)<2:
        return
    # Direct receipt wins only if the exact same track was vacated and no
    # other action intervenes. A conflicting reading must itself be proven.
    possible = [x for x in before if x["type"]=="play" and x["id"] in e["ids"] and
                x["codes"][0] in e["codes"] and not x.get("taken") and x["key"] not in used]
    if len(possible)==1:
        x = possible[0]
        between = before[before.index(x)+1:]
        if len(between)>1 or e["frame"]-x["frame"]>30:
            return
        duplicates = []
        for other in between:
            if (other["type"]!="play" or other["frame"] not in index or
                other["frame"]-x["frame"]>5 or other["seat"]==e["seat"] or
                not (shadow:=duplicate_drop(other,actions,index[other["frame"]]))):
                return
            duplicates.append(shadow)
        holes = [(h["frame"],start) for h in history for i,c,start in h["empty"]
                 if i==x["id"] and c==x["codes"][0] and x["frame"]-1<=start<h["frame"]<=e["frame"]
                 and 0<h["frame"]-x["frame"]<=12]
        if not holes or any(z["zone"]=="river" and z["id"]==x["id"] for z in t["items"]):
            return
        if not any(h["frame"] in range(x["frame"]-1,x["frame"]+3) and
                   h["reads"].get(x["id"],())[:3]==(x["seat"],x["codes"][0],True) for h in history):
            return
        if not any(h["frame"]>=holes[0][0] and h["frame"]<seen[0]["frame"] and
                   (z:=h["public"].get(x["id"])) and z["zone"]=="meld" and z["seat"]==e["seat"]
                   and z["code"]==x["codes"][0] and direct(z) for h in history):
            return
        src = dict(**cw.endpoint(x),id=x["id"],short=False)
        return claim(e,t,src,holes[0][0],dict(empty=holes[0],receipt=[h["frame"] for h in seen]),
                     duplicates=duplicates)
    if possible or e["seat"]==0 or prior.get("pending"):
        return
    active = state["active"]
    seats = [s for s in active if rules.rotation(prior["seat"],s,active).status=="pass"]
    if len(seats)!=1 or seats[0]==e["seat"]:
        return
    s = seats[0]
    reads = [(h["frame"],z) for h in history if prior["frame"]<h["frame"]<=e["frame"]
             for z in h["public"].values() if z["id"] in e["ids"] and z["zone"]=="meld"
             and z["seat"]==e["seat"] and z["code"] in e["codes"] and direct(z)]
    if not reads or len({z["id"] for f,z in reads if f==reads[0][0]})!=1:
        return
    first,z = reads[0]
    code = z["code"]
    if sum(x["id"]==z["id"] and x["code"]==code for f,x in reads)<3:
        return
    candidates = defaultdict(list)
    for h in history:
        for slot in h["carried"]:
            if (prior["frame"]+8 <= slot["origin"] <= prior["frame"]+25 and
                0<first-slot["origin"]<=5 and slot["frame"]<=e["frame"] and
                not any(a.get("id")==slot["id"] for a in actions)):
                candidates[slot["origin"],slot["id"]].append(slot)
    options = []
    for (start,tid), slots in candidates.items():
        basis = dict(landing=slots, first_receipt=first, triple=[h["frame"] for h in seen])
        key = "play-"+str(tid)
        if key in used or any(h["reads"].get(tid) for h in history):
            continue
        if s:
            if (len(set(e["codes"]))!=1 or len([p for p in slots if p["state"]=="clear_empty"])<2
                or not any(p["rows"]==[s] and p["state"]=="clear_empty" for p in slots)):
                continue
        else:
            # A missing own discard cannot generate a lesson. Require a
            # unique hand loss and the same first recipient face after flight.
            if (len(set(e["codes"]))!=3 or e["seat"]!=1 or sum(p["cloth"] for p in slots)<2
                or t["turn"]!="ready" or not e["frame"]<now or start not in index):
                continue
            old = Counter(a["code"] for a in index[start]["items"] if a["zone"]=="hand")
            new = Counter(a["code"] for a in t["items"] if a["zone"]=="hand")
            after = actions[actions.index(e)+1:]
            if (old.total()!=13 or new.total()!=14 or old-new!=Counter([code]) or
                [x["seat"] for x in after if x["type"]=="play"]!=[1,2,3] or len(after)!=3):
                continue
            basis["hand_loss"] = code
        options.append((dict(id=tid,key=key,seat=s,code=code,frame=start,short=True),basis))
    if len(options)==1:
        src,basis = options[0]
        return claim(e,t,src,src["frame"]+1,basis)


def exposed_checks(history,state,questions,confirmed):
    """Resolve a tentative river ID only after its return to a turned row."""
    t = history[-1]
    for tid in t["questions"]:
        questions.setdefault(tid,t["frame"])
    for tid in list(questions):
        if any(a.get("id")==tid or tid in a.get("ids",[]) for a in state["actions"]):
            questions.pop(tid)
            confirmed.pop(tid,None)
            continue
        if tid in confirmed or t["frame"]-questions[tid]>35 or len(history)<3:
            continue
        for e in state["exits"]:
            seat = e["seat"]
            if e["kind"]!="hu" or seat in state["active"] or e["frame"]>=questions[tid]:
                continue
            rows = [a["rows"].get(seat,[]) for a in history[-3:]]
            if not all(tid in ids for ids in rows):
                continue
            common = set.intersection(*map(set,rows))
            chains = [[i for i in ids if i in common] for ids in rows]
            if len(common)>=6 and chains[0]==chains[1]==chains[2]:
                confirmed[tid] = dict(id=tid,key="question-"+str(tid),frame=questions[tid],
                    seat=seat,exit=e["key"],start=e["start"],rechecked=t["frame"],row=chains[0])
    return list(confirmed.values())


def features(facts,states,decoder):
    states = dict(states)
    extra = {k:{} for k in FEATURES}
    def add(k,r):
        extra[k].setdefault(r["evidence_frame"],dict(revisions=[]))["revisions"].append(r)
    history = []
    for t in facts:
        f = t["frame"]
        if not history or t["reset"] or t["segment"]!=history[-1]["segment"]:
            history, known, resolved, used = [], {}, {}, set()
            questions, confirmed = {}, {}
        history.append(t)
        if f in states:
            state = states[f]
        for k in ("opening","slow_gap"):
            if t[k]:
                add(k,t[k])
        for r in decoder.deltas.get(f,()):
            if r["kind"]=="claim_origin_resolved":
                known[r["target_key"]] = r["payload"]["source"]["key"]
                used.add(known[r["target_key"]])
            if r["kind"]=="seat_exit_resolved":
                resolved[r["target_key"]] = r["payload"]["seat"]
        actions = state["actions"]
        if len(actions)>=2 and (r:=seat_exit(history,state,resolved)):
            add("self_hu",r)
            resolved[r["target_key"]] = r["payload"]["seat"]
        for e in actions:
            if (e["type"]=="set" and e.get("pending") and not e.get("from") and
                e["key"] not in known and len(e["codes"])==3 and
                (f-e["frame"]<=4 or f-e["frame"]<=100 and t["turn"]=="ready")):
                r = late_origin(history,state,e,used)
                if r:
                    add("late",r)
                    known[e["key"]] = r["payload"]["source"]["key"]
                    used.add(known[e["key"]])
            if (e["type"]=="set" and e.get("from") and e["key"] not in known and not e.get("pending")
                and (f==e["frame"] or any(z["zone"]=="meld" and z.get("pack") is None and
                     z["seat"]==e["seat"] for z in t["items"]) or any(u["kind"]=="kong_pending"
                     for a in history[-5:-2] for u in a["updates"]))):
                if r:=review(history,actions,e):
                    add("late",r)
                    known[e["key"]] = e["from"]
        exposed = exposed_checks(history,state,questions,confirmed)
        v = retention(history,state)
        if exposed:
            v = dict(v or {},frame=f,segment=t["segment"],verified=True,exposed=exposed,
                     first_frame=min(x["frame"] for x in exposed))
        if v:
            extra["late"].setdefault(f,{})["visual_confirmation"] = v
        for r in fourth(history,actions,known,state["active"]):
            add("upgrade",r)
    return extra


def review(history, actions, e):
    """Recheck a native, already sourced pung without changing its action time."""
    t = history[-1]
    src = next((a for a in actions if a["key"]==e.get("from") and a["type"]=="play"),None)
    if not src or src.get("taken")!=e["key"] or len(set(e["codes"]))!=1 or len(e["codes"])!=3:
        return
    seat,code = e["seat"],e["codes"][0]
    move = next((h["frame"] for h in history if src["frame"]<h["frame"]<=e["frame"] and any(
        u["kind"]=="river_to_meld" and u["id"]==src["id"] and u["seat"]==seat and
        u["code"]==code for u in h["updates"])),None)
    if not move:
        return
    source = dict(**cw.endpoint(src),id=src["id"],short=False)
    for h in history[-5:-2]:
        for u in h["updates"]:
            if u["kind"]!="kong_pending" or u["pack"]!=e["pack"]:
                continue
            prior = set(u.get("previous_set",{}).get("ids",[]))
            fourth = {a["id"] for a in u.get("arrivals",[])}-prior
            if len(prior)!=3 or len(fourth)!=1 or not prior|fourth <= h["public"].keys():
                continue
            extra = h["public"][next(iter(fourth))]
            if any((h["public"][i]["seat"],h["public"][i]["zone"],h["public"][i]["code"])!=
                   (seat,"meld",code) for i in prior|fourth):
                continue
            size = math.sqrt(cv2.contourArea(np.float32(extra["quad"])))
            separation = min(math.dist(point(extra),point(h["public"][i])) for i in prior)/size
            q = np.float32(extra["quad"])
            overlap = max(cv2.intersectConvexConvex(q,np.float32(h["public"][i]["quad"]))[0]
                          /cv2.contourArea(np.float32(h["public"][i]["quad"])) for i in prior)
            if separation>=.75 or overlap<.35:
                continue
            if not all({i for i,z in a["public"].items() if z["seat"]==seat and z["zone"]=="meld"
                        and z["code"]==code}==prior for a in history[-2:]):
                continue
            key = f"kong_pending-{e['pack']}-"
            r = claim(e,t,source,move,dict(separation=separation,overlap=overlap,rechecked=[a["frame"] for a in history[-2:]]),
                      overlap=key,check_frame=h["frame"])
            r["invalidated_by"].append(key)
            return r
    # A stale singleton outside all packs is admissible only with an
    # independent contradictory reading and a re-observed group.
    orphan = [x for x in t["items"] if x["zone"]=="meld" and x["seat"]==seat and
              x.get("pack") is None and x["code"]!=code]
    if len(orphan)!=1:
        return
    x = orphan[0]
    if not move<x["frame"]<t["frame"]-10 or x["id"] in t["public"]:
        return
    old = [a for a in history if move<=a["frame"]<=x["frame"]]
    z = old[-1]["public"].get(x["id"])
    if not z or z["code"]!=x["code"]:
        return
    def complete(a):
        return any(g["seat"]==seat and g["code"]==code and g["regular"] and
                   not g["ambiguous"] and len(g["positions"])==3 for g in a["groups"])
    if e["frame"]<x["frame"]:
        if (not z.get("distant_read") or not z.get("previous_code") or z["score"]>=.6 or
            not complete(old[-1]) or not all(map(complete,history[-2:])) or
            not any(a["type"]=="set" and a.get("from") and a["seat"]!=seat and
                    x["frame"]<a["frame"]<=x["frame"]+12 for a in actions)):
            return
    else:
        if not (e["frame"]-move>25 and t["frame"]==e["frame"] and
                any(a["type"]=="play" and a["seat"]==seat and
                    x["frame"]<a["frame"]<e["frame"] for a in actions)):
            return
        same = [a for a in old if (y:=a["public"].get(x["id"])) and y["code"]==code
                and y["seat"]==seat and y["zone"]=="meld"]
        if len(same)<2 or not any(
            (y:=a["public"].get(src["id"])) and y["zone"]=="meld" and y["seat"]==seat and
            math.dist(point(y),point(a["public"][x["id"]])) <
            2*math.sqrt(cv2.contourArea(np.float32(y["quad"]))) for a in same):
            return
    return claim(e,t,source,move,dict(original=move,recheck=t["frame"]),stale=x)


def retention(history, state):
    """Distinguish the inventory TTL from a pickup. Attest one exact key per frame."""
    t = history[-1]
    if t["turn"]!="ready" and not t["hand"]:
        return
    frames = PUBLIC_MS//200
    if len(history)<=frames:
        return
    by_frame = {h["frame"]:h for h in history}
    for x,y in itertools.pairwise(state["actions"]):
        if (x["type"]!="play" or y["type"]!="play" or x.get("taken") or x.get("pending")
            or t["frame"]-x["frame"]<=frames or not 0<y["frame"]-x["frame"]<=25 or
            x["frame"] not in by_frame or rules.rotation(x["seat"],y["seat"],state["active"]).status!="pass"):
            continue
        i,c,s = x["id"],x["codes"][0],x["seat"]
        if any(z["id"]==i or (z["zone"],z["seat"],z["code"])==("river",s,c) for z in t["items"]):
            continue
        if any(a!=x and c in a["codes"] and (a["type"]!="play" or a["seat"]==s)
               for a in state["actions"]):
            continue
        def match(z):
            return (z["zone"],z["seat"],z["code"],z["id"])==("river",s,c,i)
        last = by_frame[x["frame"]+frames]
        if not any(match(z) and z["frame"]==x["frame"] for z in last["items"]):
            continue
        window = [h for h in history if x["frame"]<=h["frame"]<=y["frame"]]
        occupied = [h["frame"] for h in window if (i,c) in h["occupied"]]
        reads = [h["frame"] for h in window if (z:=h["reads"].get(i)) and z[:3]==(s,c,True)
                 and z[3]>=.95 and len(z[4])==4 and z[4][s]>=.95]
        if (len(reads)<2 or len(occupied)<6 or occupied[-1]!=y["frame"] or
            any(b-a>3 for a,b in itertools.pairwise([x["frame"],*occupied])) or
            any(ref==i for h in history if h["frame"]>=x["frame"] for ref,_,_ in h["empty"]) or
            any(i in h["public"] or any(match(z) for z in h["items"]) for h in history
                if h["frame"]>last["frame"])):
            continue
        return dict(frame=t["frame"],segment=t["segment"],verified=True,first_frame=x["frame"],
                    retained=dict(**cw.endpoint(x),id=i),occupied=occupied,reads=reads)


def predict(pairs, names=tuple(ARMS), *, projections=None):
    lines, hashes, facts, continuity = observe(pairs)
    base = d.ledger(lines)
    states = base.pop("states")
    decoder = d.decode(facts,states)
    v22 = d.combine(d.inputs(facts,decoder,True),d.enhancements(facts,states,decoder),
                    ("early_table_seat",))
    extra = features(facts,states,decoder)
    variants = projections(lines,facts,states,d.combine(v22,extra,FEATURES)) if projections else {}
    by_message, books, seals, aliases, evidence = {}, {}, {}, {}, {}
    for n in names:
        if n=="v21":
            patch = {}
            book = json.loads(subprocess.check_output(["node",HOME/"public_stream.cjs"],
                                                      input=b"\n".join(lines)))["source"]
        else:
            patch = variants[n] if n in variants else d.combine(v22,extra,ARMS[n])
            key = d.wire(patch)
            if key in by_message:
                aliases[n] = by_message[key]
                continue
            by_message[key] = n
            book = (d.ledger(lines,patch) if patch else base) if n=="v22" else ledger(lines,patch)
        aliases[n] = n
        books[n] = book
        seals[n] = d.seal(hashes,patch,book)
        evidence[n] = trials.check_evidence(patch,facts)
    return books,seals,aliases,evidence,base,continuity,extra


# Offline scoring only. No plan, viewer, wall or clip identifier enters predict().
def correct(r, events, viewer, rule, valid):
    p = r["payload"]
    if r["kind"] in ("opening_verified","gap_continuity_resolved"):
        return r["revision_id"] in valid
    if r["kind"]=="self_hu_exit_resolved":
        return rule=="sc" and d.grade_revision(dict(r,kind="seat_exit_resolved",
            payload=dict(p,mode="self")),events,viewer)
    if r["kind"]=="upgrade_origin_inherited":
        def matches(e,kind):
            return (e["action"]==kind and e["code"]==p["code"] and
                    (e["seat"]-viewer)%4==p["seat"])
        return any(matches(b,"UPGRADE") and abs(b["end"]*5-r["occurred_frame"])<=10 and
                   any(matches(a,"PENG") and a["end"]<b["time"] for a in events) for b in events)
    if any(a["action"]=="PLAY" and a["code"]==x["code"] and
           (a["seat"]-viewer)%4==x["seat"] and abs(a["end"]*5-x["frame"])<=7
           for x in p.get("duplicates",()) for a in events):
        return False
    return d.grade_revision(r,events,viewer)


def visual_audit(extra,truth,events,viewer,rule):
    seen, errors = {}, []
    for f,msg in extra["late"].items():
        v = msg.get("visual_confirmation",{})
        if "retained" in v:
            x = v["retained"]
            seen["retained",f] = x
            if not truth[f]["river",x["seat"],x["code"]]:
                errors.append([f,x])
        for q in v.get("exposed",[]):
            if rule!="sc" or ("exposed",q["id"]) in seen:
                continue
            seen["exposed",q["id"]] = q
            if not any(a["action"]=="HU" and (a["seat"]-viewer)%4==q["seat"]
                       and abs(a["end"]*5-q["start"])<=7 for a in events):
                errors.append([f,q])
    return dict(attestations=list(seen.values()),errors=errors)


def grade(job, *, predictor=predict):
    source,reference,archive,fixed,midgame = job
    books,seals,aliases,evidence,base,continuity,extra = predictor(d.pictures(source))
    receipts = {n:d.sha(d.wire([s,books[n]["plays"]])) for n,s in seals.items()}
    continuity["cut"] = cw.midgame(d.pictures(source)) if midgame else None
    continuity = cw.grade(continuity,(None,source,None,None))
    valid = {x["revision"]["revision_id"] for x in continuity["openings"]+continuity["gaps"]
             if "revision" in x and not x["grade"]["false_positive"]}
    directory = source[0].parent
    scored = trials.score(directory,books)
    scored.update(group=reference["group"],batch=reference["batch"])
    events = audit.read(directory/"events.json")["events"]
    viewer,rule = scored["viewer"],scored["rule"]
    lack = next((e["code"] for e in events if e["action"]=="LACK" and e["seat"]==viewer),"")
    truth = list(d.frame_truth(directory,viewer))
    frames,games,cuts,errors = {},{},defaultdict(list),[]
    confirmations = visual_audit(extra,truth,events,viewer,rule)
    if confirmations["errors"]:
        errors.append(["visual confirmation",confirmations["errors"]])
    for n,book in books.items():
        require(not any(rules.validate(**c["view"]).status!="pass" for play in book["plays"]
                        for c in play["candidates"].values() if c.get("view")), "invalid view")
        b = scored[n]
        b["input_sha256"] = reference["input_sha256"]
        b["unverified"] = trials.verify_transfers(events,viewer,book)
        b["corrections"] = [dict(r,correct=correct(r,events,viewer,rule,valid))
            for rec in book["records"] for r in rec.get("receipts",[]) if r.get("applied_frame")==rec["frame"]]
        g = games[n] = audit.scored_game(scored,reference["cohort"],n)
        g.update(receipt=receipts[n],observations=reference["observations"],manual=False,
                 cuts={},evidence=evidence[n])
        result = frames[n] = d.compare_frames(book,truth,rule,lack,base)
        result["fixed_failed"] = sum(any(book["records"][f]["gates"][lack][k] for k in
            ("comparison_allowed","current_action_stable")) for f in fixed if n!="v21")
        if any(result.get(k) for k in ("wrong_removal_frames","stable_error","allowed_error","fixed_failed")):
            errors.append([n,"frames",result])
        for r in g["corrections"]:
            if not r["correct"]:
                errors.append([n,"revision",r["kind"],r["target_key"],r["payload"]])
        if b["wrong_extra"] or b["changed"] or b["unverified"]:
            errors.append([n,"extra",b["wrong_extra"],b["changed"],b["unverified"]])
        matched = trials.match_plays(trials.decisions(events,viewer,5),book["plays"])
        for a,v,t in zip(reference["turns"],archive["turns"],g["turns"],strict=True):
            f = t["frame"]
            require(f==v["frame"]==a["frame"],"denominator drift")
            if t["ok"]:
                play = book["plays"][matched[f]]
                t["view_sha256"] = d.sha(d.wire(play["candidates"][lack]["view"]))
                require(book["records"][t["source"]]["segment"]==t["segment"]==
                        book["records"][t["reported"]]["segment"],"cross segment")
                if not a["ok"]:
                    for cut in (t["source"],t["reported"]):
                        cuts[cut].append(n)
            elif t["status"]=="局面不符":
                raw = book["plays"][matched[f]]["candidates"][lack]["raw"]
                actual = trials.public(raw)+Counter(("hand",0,c) for c in raw["hand"])
                t.update(missing=list((truth[f]-actual).elements()),surplus=list((actual-truth[f]).elements()))
            if n=="v21" and any(a[k]!=t[k] for k in ("frame","ok","status","source","wrong","unsafe")):
                errors.append([n,"drift",f])
            if n=="v22" and any(v[k]!=t[k] for k in ("frame","ok","status","source","reported")):
                errors.append([n,"drift",f,v["source"],t["source"]])
            if n!="v21" and v["ok"] and (not t["ok"] or v["input"]!=t["view_sha256"] or
                        any(v[k]!=t[k] for k in ("source","reported"))):
                errors.append([n,"lost",f])
            if t["wrong"] or t["unsafe"]:
                errors.append([n,"wrong/unsafe",f])
    intervals = continuity["physical_action_intervals"]
    stats = dict(visual=confirmations,physical=len(intervals),released=sum(x["released"] for x in intervals),
                 openings=sum("revision" in x for x in continuity["openings"]),
                 slow=sum("revision" in x for x in continuity["gaps"]),
                 midgame=continuity["cut"] and continuity["cut"]["false_positive"],
                 warnings=[(x["a"]["frame"],x["b"]["frame"],x["reason"]) for x in continuity["gaps"]
                           if x["warning"]],late_frames=list(extra["late"]))
    return dict(games=games,frames=frames,aliases=aliases,checks=[],errors=errors,continuity=stats),{
        f:{name:seals[a] for name,a in aliases.items() if a in names} for f,names in cuts.items()}


def prefix(job):
    source,donor,cut,original = job
    def run(pairs):
        _,s,a,*_ = predict(pairs,list(original))
        return {k:s[a[k]] for k in original}
    short = run(d.pictures(source,cut))
    other = run(d.fork(source,donor,cut))
    return {n:dict(cut=cut,donor=donor[0].parent.name,suffix=len(other[n])-cut-1,
                   digest=d.sha(d.wire(short[n])),passed=len(short[n])==cut+1 and
                   len(other[n])==cut+9 and audit.prefix_invariance_check(orig,short[n],other[n]) is True)
            for n,orig in original.items()}


def zero():
    return json.loads(subprocess.check_output(["node","-e",
        'require("./v23_stream.cjs").zero(process.argv[1]).then(r=>console.log(JSON.stringify(r)))',
        audit.SEALED],cwd=HOME))


def replay_all(ref, archive, workers):
    sources = d.sources(ref)
    fixed = archive["fixed_unstable"]
    require(len(set(fixed["frames"]))==len(fixed["frames"])==30,"missing counterexamples")
    old = {x["wall"]:x for x in archive["rounds"]}
    cuts = {s[0].parent.name for _,s,cut,_ in cw.recordings() if cut}
    require(len(cuts)==10,"midgame selection")
    start = time.monotonic()
    results = [None]*len(ref)
    pending = {}
    with ProcessPoolExecutor(workers) as pool:
        control = pool.submit(zero)
        tasks = {pool.submit(grade,(sources[g["clip"]],g,old[g["wall"]],
                    fixed["frames"] if g["clip"]==fixed["clip"] else [],g["clip"] in cuts)):i
                 for i,g in enumerate(ref)}
        for j,task in enumerate(as_completed(tasks),1):
            i = tasks[task]
            g = ref[i]
            r,checks = task.result()
            results[i] = r
            donor = next(s for k,s in sources.items() if k!=g["clip"] and s[2]=="candidate")
            for f,streams in checks.items():
                pending[pool.submit(prefix,(sources[g["clip"]],donor,f,streams))] = i
            if r["errors"] or j%10==0 or checks or len(r["games"])>2:
                print("replay",j,g["seed"],{n:sum(t["ok"] for t in b["turns"]) for n,b in r["games"].items()},
                      r["errors"],"cuts",len(pending),round(time.monotonic()-start,1),flush=True)
        for j,task in enumerate(as_completed(pending),1):
            result = task.result()
            results[pending[task]]["checks"].append(result)
            if j%5==0 or not all(v["passed"] for v in result.values()) or j==len(pending):
                print("prefix",j,len(pending),all(v["passed"] for v in result.values()),
                      round(time.monotonic()-start,1),flush=True)
        return results,control.result()


def ratio(n,m):
    return f"{n}/{m}（{n/m:.1%}）" if m else "无机会"


def metric(ref, baseline, games, frames):
    m = audit.compare(ref,games)
    m.pop("by_wall")
    change = audit.compare(baseline,games)
    m.update(delta_vs_v22=change["delta_vs_v21"],helped_vs_v22=change["helped_games"],
             drop_best_vs_v22=change["drop_best_game_delta"],lost_v22_turns=len(change["lost_v21_turns"]),
             retained_v22=sum(t["ok"] for g in baseline for t in g["turns"])-len(change["lost_v21_turns"]),
             added_vs_v22=change["added_turns"],fixed_paused=d.fixed_pairs(ref,games),
             fixed_v22=d.fixed_pairs(baseline,games),strict_rate=m["auto_ok"]/m["turns"],
             frame_audit=dict(sum_counters(frames)),
             correction_counts=dict(Counter(x["kind"] for g in games for x in g["corrections"])))
    checks = [c for g in games for c in g["prefix_checks"]]
    added = {(w,f) for w,f in change["added_turns"]}
    new_checks = [g["cuts"].get(f) for g in games for t in g["turns"] if (g["wall"],t["frame"]) in added
                  for f in (t["source"],t["reported"])]
    m.update(added_prefix_cuts=len(new_checks),
             added_prefix_passed=sum(c is True for c in new_checks),
             cuts=len(checks),prefix_invariance_check=all(x is True for x in checks) if checks else None)
    return m


def sum_counters(items):
    c = Counter()
    for item in items:
        c.update(item)
    return c


def summarize(ref,results,zero_checks):
    rows = []
    by_name = defaultdict(list)
    frames = defaultdict(list)
    prefix_checks = []
    errors = []
    for g,r in zip(ref,results,strict=True):
        errors.extend([[g["seed"],e] for e in r["errors"]])
        for entry in sorted(r["checks"],key=lambda e:next(iter(e.values()))["cut"]):
            prefix_checks.append(dict(clip=g["clip"],seed=g["seed"],checks=entry))
        for name,k in r["aliases"].items():
            cuts = {z[name]["cut"]:z[name]["passed"] for z in r["checks"] if name in z}
            b = dict(r["games"][k],cuts=cuts,prefix_checks=list(cuts.values()),branch=name)
            by_name[name].append(b)
            frames[name].append(r["frames"][k])
    groups = {k:[i for i,g in enumerate(ref) if g["cohort"]+"_"+g["group"]==k] for k in trials.GROUPS}
    groups.update({k:[i for i,g in enumerate(ref) if g["cohort"]==k] for k in "ABC"})
    groups.update(regular=[i for i,g in enumerate(ref) if g["group"]=="regular"],all=list(range(len(ref))))
    matrix = {}
    for name,games in by_name.items():
        trials.validate(ref,games)
        matrix[name] = {}
        for key,ids in groups.items():
            x = matrix[name][key] = metric(*[[ls[i] for i in ids] for ls in
                                             (ref,by_name["v22"],games,frames[name])])
            if key in trials.GROUPS:
                require((x["games"],x["turns"])==trials.GROUPS[key],"fixed denominator")
        m = matrix[name]["all"]
        require(m["frame_audit"]["frames"]==97692,"frame denominator")
        if name!="v21" and (m["lost_v21_turns"] or m["lost_v22_turns"]):
            errors.append([name,"lost turns"])
    missing = defaultdict(Counter)
    cases = {(x["seed"],x["frame"]):x.get("case") for x in
             audit.read(trials.BUILD/"04-hand/draw_audit.json")["turns"]}
    for i,g in enumerate(by_name[FULL]):
        key = g["cohort"]+"_"+g["group"]
        for j,t in enumerate(g["turns"]):
            row = dict(group=key,seed=g["seed"],clip=g["clip"],wall=g["wall"],rule=g["rule"],
                       **{k:t[k] for k in ("segment","frame","source","reported")})
            for name in ARMS:
                row[name] = int(by_name[name][i]["turns"][j]["ok"])
            reason = ""
            if not t["ok"]:
                case = cases.get((g["seed"],t["frame"]))
                reason = d.explanation(t,case) if case or t["status"] not in ("时点过晚","无候选") else t["status"]
                missing[key][reason] += 1
            row.update(status=t["status"],blocked=t["blocked"],reason=reason,
                       pending=d.wire(t["pending"]).decode(),gaps=d.wire(t["gaps"]).decode(),
                       view_sha256=t.get("view_sha256",""))
            rows.append(row)
    faults = d.faults()
    stats = [r["continuity"] for r in results]
    mid = [s["midgame"] for s in stats if s["midgame"] is not None]
    # Select the specified negative control only after sealing and grading.
    negative = [s for g,s in zip(ref,stats) if str(g["seed"])=="1740862"]
    require(len(negative)==1 and negative[0]["warnings"] and not negative[0]["slow"] and
            not negative[0]["released"],"missed claim control")
    require(len(mid)==10 and not any(mid) and not any(s["released"] for s in stats),"continuity controls")
    require(faults["total"]==18 and not faults["false_correction"],"fault control")
    require([matrix[n]["all"]["auto_ok"] for n in ("v21","v22")]==[409,427],"baseline mismatch")
    require(matrix[FULL]["all"]["prefix_invariance_check"] is True,"prefix")
    require(all(m["all"]["added_prefix_cuts"]==m["all"]["added_prefix_passed"] for m in matrix.values()),
            "V22 prefix checks")
    require(zero_checks["streams"]==60 and zero_checks["mismatches"]==0,"zero revisions")
    require(sum(x["clip"]==g["clip"] for x in [audit.read(trials.BUILD/"02-ledger/summary.json")["interface_test"]]
                for g in ref)==1,"missing fixed clip")
    return dict(arms=ARMS,results=matrix,zero_revisions=zero_checks,faults=faults,
                continuity=dict(midgame_rejected=len(mid),control=negative[0],
                   physical_action_intervals=sum(s["physical"] for s in stats),
                   released=sum(s["released"] for s in stats)),remaining=missing,prefix_checks=prefix_checks,
                errors=errors,rounds=[dict(seed=g["seed"],clip=g["clip"],wall=g["wall"],
                    **{k:r[k] for k in ("games","frames","aliases","continuity")}) for g,r in zip(ref,results)]),rows


def report(data):
    lines = ["# 明局 V23.3 开发回放","",
             "170 盘，796 个固定截止，5 fps。沿用 V21 严格比较与 B10。只用封存观测、原片和直接读数，未加载推理权重。",
             "同片开发回归，未进行新墙盲测或设备实测。","",
             "|方案|A 常规|A 专项|B 常规|B 专项|C 常规|C 专项|总计|较 V21|较 V22|获益盘|去最佳|下一手|三手内|",
             "|---|"+"---:|"*13]
    def recovery(m):
        p = m["fixed_paused"]
        return [ratio(p[k],p["anchors"]) for k in ("next_turn_recovered","within_3_recovered")]
    for n,groups in data["results"].items():
        m = groups["all"]
        cells = [n,*[ratio(groups[k]["auto_ok"],groups[k]["turns"]) for k in (*trials.GROUPS,"all")],
                 *[str(m[k]) for k in ("delta_vs_v21","delta_vs_v22","helped_vs_v22","drop_best_vs_v22")],
                 *recovery(m)]
        lines.append("|"+"|".join(cells)+"|")
    lines.extend(["","获益盘、去最佳盘净增以 V22 为对照。历史恢复固定在 V21 局面与时点吻合仍暂停且有后续手的起点。各单开增益不可相加。",
                  "","## 完整组合","",
                  "|组别|合格|较 V21|较 V22|获益盘|去最佳|保留 V22|下一手|三手内|","|---|"+"---:|"*8])
    for k,m in data["results"][FULL].items():
        cells = [k,ratio(m["auto_ok"],m["turns"]),*[str(m[x]) for x in
                 ("delta_vs_v21","delta_vs_v22","helped_vs_v22","drop_best_vs_v22","retained_v22")],*recovery(m)]
        lines.append("|"+"|".join(cells)+"|")
    m = data["results"][FULL]["all"]
    f = m["frame_audit"]
    lines.extend(["","## 机制贡献","",
                  "|机制|单开较 V22|完整组合去掉该项后减少|","|---|---:|---:|"])
    for key,title in zip(FEATURES,("空桌开局","补杠继承","自摸离场","慢间隔","跨帧来源和复核")):
        alone = data["results"]["v22+"+key]["all"]["delta_vs_v22"]
        marginal = m["auto_ok"]-data["results"]["without_"+key]["all"]["auto_ok"]
        lines.append(f"|{title}|{alone}|{marginal}|")
    lines.extend(["","同一手可能同时需要开局、来源与补杠证明。只在整条证据链闭合后计分。短暂来源只用于核账，不补发遗漏的本人比较。",
                  "当翻面后的下一手是本人弃牌，必须等它落地才可证实跳座，不能据此回填这手。已核实的离场座位只按四川规则处理。"])
    lines.extend(["","## 安全审计","",f"错误或迟到 {m['wrong_or_late']}，截止漏停 {m['unpaused_public_error']}，错误修订 {m['false_correction']}，发布后变化 {m['changed_after_report']}，丢失 V22 {m['lost_v22_turns']}。",
                  f"{f['frames']} 帧中，公开局面仍不符 {f['raw_error']} 帧。错误稳定 {f['stable_error']}，错误允许 {f['allowed_error']}，河牌误减 {f['wrong_removal_frames']}，允许取证 {f['allowed']}。固定不稳定帧拦截 {30-f['fixed_failed']}/30。",
                  f"原 V21 以外新增手按取证和首报分别截断，并从头重放拼接异盘 8 帧。共 {m['cuts']} 个切点，全部一致 {m['prefix_invariance_check']}。其中较 V22 新增手通过 {m['added_prefix_passed']}/{m['added_prefix_cuts']} 个切点。",
                  f"零修订流 {data['zero_revisions']['streams']} 条，差异 0。18 对稀疏快照沿用 V22 快照解码，误改 {data['faults']['false_correction']}，可修复中修复 {data['faults']['repaired']}/{data['faults']['repairable']}。",
                  f"中途开录拒绝 {data['continuity']['midgame_rejected']}/10。含动作长间隔 {data['continuity']['physical_action_intervals']} 段，误放 {data['continuity']['released']}，1740862 漏碰拒绝证清。","",
                  "## 剩余缺口",""])
    for k,counts in data["remaining"].items():
        lines.append(f"- {k} 共 {sum(counts.values())} 手，"+"，".join(f"{x} {n}" for x,n in counts.most_common()))
    lines.extend(["","## 较 V22 新增的截止帧",""])
    for g in data["rounds"]:
        added = [str(t["frame"]) for t,b in zip(g["games"][g["aliases"][FULL]]["turns"],
            g["games"]["v22"]["turns"]) if t["ok"] and not b["ok"]]
        if added:
            lines.append(f"- {g['seed']}　"+"、".join(added))
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    start = time.monotonic()
    implementation = {path.name:audit.digest(path) for path in (Path(__file__),HOME/"v23_stream.cjs",
        HOME/"web/v23_book.js",HOME/"web/event_book.js", HOME/"event_stream.cjs",HOME/"event_decode.py",
        HOME/"table_witness.py",HOME/"public_rules.py",HOME/"draw_witness.py",HOME/"continuity_witness.py")}
    ref = audit.load_baseline(verify_inputs=True)
    archive = audit.read(ROOT/"brain/evidence/vision-event-recovery/summary.json")
    require(len(ref)==170 and all(g["observations"]["verified"] for g in ref),"input receipt")
    args.out.mkdir(parents=True,exist_ok=True)
    results,control = replay_all(ref,archive,args.workers)
    data,rows = summarize(ref,results,control)
    data.update(implementation=implementation,elapsed_s=time.monotonic()-start,workers=args.workers,fixed_unstable=archive["fixed_unstable"])
    (args.out/"ablation.json").write_bytes(d.wire(data)+b"\n")
    require(not data["errors"],str(data["errors"])[:2000])
    with (args.out/"v23_core_turns.csv").open("w",encoding="utf-8-sig",newline="") as out:
        w = csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out/"report.md").write_text(report(data))
    print(report(data),flush=True)


if __name__=="__main__":
    main()

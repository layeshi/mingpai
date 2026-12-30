"""Anonymous, causal V23 OpenCV observations and public-event proofs.

The network sees only local crops or nine redacted masks. Neither model
gets the memory, game identity, calendar of actions or viewer's rule.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import event_decode as d
import public_rules as rules
import table_witness as table
from action_spotter import silhouette
from melds import public_face
from predict import Reader

WEIGHTS = HOME.parents[2] / "build/v23/weights"
STRIP, ACTION = "strip_v23", "action_v23"
LAYOUT_MIN, SLOT_MIN = .95, .90


def metadata(name, folder=WEIGHTS):
    path = folder / (name + ".onnx")
    meta = json.loads(path.with_suffix(".meta.json").read_bytes())
    if (meta["model"] != name or meta["smoke"] or
            hashlib.sha256(path.read_bytes()).hexdigest() != meta["export"]["sha256"]):
        raise ValueError("invalid weight receipt " + name)
    return meta


def softmax(logits, temperature):
    if temperature <= 0 or not np.isfinite(temperature) or not np.isfinite(logits).all():
        raise ValueError("invalid calibration or logits")
    x = np.asarray(logits, np.float64) / temperature
    p = np.exp(x - x.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


class Network:
    def __init__(self, name, folder=WEIGHTS):
        self.meta = metadata(name, folder)
        self.net = cv2.dnn.readNetFromONNX(str(folder / (name + ".onnx")))
        self.ms = []

    def forward(self, x):
        if list(x.shape) != self.meta["input_shape"] or x.dtype != np.uint8:
            raise ValueError("bad input tensor")
        start = time.perf_counter_ns()
        self.net.setInput(np.ascontiguousarray(x[None], np.float32) / 255)
        out = self.net.forward(self.meta["outputs"])
        self.ms.append((time.perf_counter_ns()-start)/1e6)
        return [v[0] for v in out]

    def strip(self, tensor, count):
        layout, slots = self.forward(tensor)
        cal = self.meta["calibration"]
        p = softmax(layout, cal["T_layout"])
        q = softmax(slots.reshape(4, -1), cal["T_slot"])
        kind = self.meta["layout"][p.argmax()]
        codes = [self.meta["slots"][i] for i in q.argmax(1)]
        confidence = float(q.max(1).min())
        accepted = (kind in ("triple_3", "quad_4") and count == int(kind[-1])
                    and p.max() >= LAYOUT_MIN and confidence >= SLOT_MIN
                    and "reject" not in codes[:count] and all(c=="reject" for c in codes[count:]))
        return dict(layout=kind, codes=codes[:count], layout_p=float(p.max()),
                    slot_min=confidence, accepted=bool(accepted))

    def action(self, tensor, frame):
        out = self.forward(tensor)
        cal = self.meta["calibration"]
        actor, action, source, target = [softmax(v, cal["temperatures"][k])
            for v,k in zip(out[:4],self.meta["outputs"])]
        seat, kind = int(actor.argmax()), int(action.argmax())
        src, dst = self.meta["routes"][kind]
        score = float(action[kind]*np.cbrt(actor[seat]*source[src]*target[dst]))
        if not kind or (seat==4 and kind!=6) or score < cal["threshold"]:
            return None
        lag = int(np.clip(np.rint(out[4].item()*8), 0, 8))
        return dict(frame=frame, contact=frame-lag, seat=seat, score=score,
                    kind=self.meta["action_type"][kind], source=self.meta["zones"][src],
                    target=self.meta["zones"][dst])


def anchors(row):
    return {t["id"]:np.float32(t["quad"]).mean(0) for t in row["tiles"]
            if t.get("zone") in ("wall","river","meld") and t.get("state")!="moving"
            and t.get("score",0)>=.55 and not t.get("border") and t.get("id") is not None
            and t.get("status") not in ("predicted","lost","deleted","missing")}


def register(a,b):
    ids = sorted(a.keys() & b.keys())
    return table.TablePlaneTracker().fit([a[i] for i in ids], [b[i] for i in ids], 16)


def masks(image, tiles):
    mask = np.zeros(image.shape[:2], np.uint8)
    for t in tiles:
        cv2.fillConvexPoly(mask, np.rint(np.float32(t["quad"])).astype(np.int32), 255)
    clean = cv2.bitwise_and(image,image,mask=cv2.bitwise_not(cv2.dilate(mask,np.ones((3,3),np.uint8))))
    return np.stack([cv2.resize(x,(96,64),interpolation=cv2.INTER_AREA)
                     for x in (silhouette(clean,tiles),mask)])


def priors():
    y,x = np.mgrid[:64,:96]
    x,y = (x+.5)/96-.5,(y+.5)/64-.5
    region = np.argmax(np.stack([y,x,-y,-x]),axis=0)
    return np.uint8(np.arange(4)[:,None,None]==region)*255


PRIORS = priors()


def action_tensor(history, size):
    if len(history)!=9:
        raise ValueError("nine causal frames required")
    w,h = size
    scale, inv = np.diag([96/w,64/h,1]),np.diag([w/96,h/64,1])
    aligned = []
    for pair, points in history:
        if points is not history[-1][1]:
            reg = register(points,history[-1][1])
            if reg.registration_valid:
                pair = [cv2.warpPerspective(x,scale@reg.H@inv,(96,64)) for x in pair]
        aligned.append(pair)
    hand, geometry = np.stack(aligned,axis=1)
    motion = np.abs(np.diff(hand.astype(np.int16),axis=0)).astype(np.uint8)
    return np.concatenate((hand,motion,geometry,PRIORS))


def upright(quads, seat, shape):
    """Detector corners have arbitrary cyclic origins. Orient the ledge by
    the viewer-relative seat, requiring a separate peak for every slot."""
    q = np.float32(quads)
    n = len(q)
    if (n not in (3,4) or q.shape!=(n,4,2) or not np.isfinite(q).all()
        or (q<0).any() or (q>=shape[1::-1]).any()
        or any(not cv2.isContourConvex(t) or cv2.contourArea(t)<60 for t in q)):
        return
    centres = q.mean(1)
    _,_,axes = np.linalg.svd(centres-centres.mean(0),full_matrices=False)
    direction = axes[0]
    if direction @ ((1,0),(0,-1),(-1,0),(0,1))[seat] < 0:
        direction = -direction
    order = np.argsort(centres @ direction)
    pitch = np.ptp(centres @ direction)/(n-1)
    if pitch<5 or np.ptp(centres @ axes[1]) > .4*pitch:
        return
    ordered = []
    for t in q[order]:
        edges = np.roll(t,-1,axis=0)-t
        i = np.argmax(edges @ direction / np.maximum(np.linalg.norm(edges,axis=1),1))
        ordered.append(np.roll(t,-i,axis=0))
    a,b = ordered[0],ordered[-1]
    outer = np.float32([a[0],b[1],b[2],a[3]])
    if not cv2.isContourConvex(outer) or cv2.contourArea(outer)<60*n:
        return
    h = cv2.getPerspectiveTransform(outer,np.float32([[0,0],[n,0],[n,1],[0,1]]))
    xy = table.project(h,centres[order])
    if np.max(abs(xy-np.column_stack([np.arange(n)+.5,np.full(n,.5)]))) <= .32:
        return outer,order


def strip_tensor(image, outer, n, past):
    w = n*36
    def warp(im,q):
        h = cv2.getPerspectiveTransform(np.float32(q),np.float32([[0,0],[w-1,0],[w-1,47],[0,47]]))
        return cv2.warpPerspective(im,h,(w,48),borderMode=cv2.BORDER_REPLICATE)
    current = warp(image,outer)
    samples = [current]
    for previous,reg in past:
        if not reg.registration_valid:
            continue
        q = table.project(np.linalg.inv(reg.H),outer)
        if ((q<0).any() or (q>=previous.shape[1::-1]).any() or
            not reg.local(q.mean(0),np.sqrt(cv2.contourArea(outer)/n))):
            continue
        patch = warp(previous,q)
        response = cv2.matchTemplate(patch,current[2:-2,2:-2],cv2.TM_CCOEFF_NORMED)
        _,score,_,(x,y) = cv2.minMaxLoc(response)
        if score<.64:
            continue
        patch = cv2.warpAffine(patch,np.float32([[1,0,2-x],[0,1,2-y]]),
                               (w,48),borderMode=cv2.BORDER_REPLICATE)
        if all(part.mean()<24 for part in np.split(cv2.absdiff(patch,current),n,1)):
            samples.append(patch)
    fused = current
    if len(samples)>1:
        sharp = max(samples,key=lambda p:cv2.Laplacian(p,cv2.CV_32F).var())
        fused = cv2.addWeighted(np.median(samples,0).astype(np.uint8),.65,sharp,.35,0)
    x = np.full((6,48,144),112,np.uint8)
    x[:,:,:w] = np.concatenate([current,fused],2).transpose(2,0,1)
    return x,len(samples)


def proposals(tiles,image,finder):
    zones = defaultdict(list)
    for t in tiles:
        if (public_face(t) and t["seat"] in (1,2,3) and t["zone_score"]>=.68
            and t["seat_score"]>=.8 and t["state"]!="moving" and t["score"]>=.38
            and t.get("status") not in ("predicted","lost","deleted","missing")):
            zones[t["seat"]].append(t)
    for seat, ts in zones.items():
        q = np.float32([t["quad"] for t in ts])
        geometry = upright(q,seat,image.shape)
        ids = [t["id"] for t in ts]
        if not geometry and 1<=len(ts)<=3 and max(map(cv2.contourArea,q))<420:
            # Re-detect a merged small row. No interpolation, no face reader.
            centre = np.median(q.mean(1),axis=0).round().astype(int)
            x,y = np.maximum(0,centre-58)
            crop = image[y:y+116,x:x+116]
            if min(crop.shape[:2])<64:
                continue
            peaks = [box+np.float32([x,y]) for box,s,b,c in finder._detect(crop,160)
                     if s>=.42 and b<.16 and c>=.66 and 80<cv2.contourArea(box)<450
                     and np.linalg.norm(box.mean(0)+[x,y]-centre)<=42]
            geometry = upright(peaks,seat,image.shape)
            if geometry and all(min(np.linalg.norm(z.mean(0)-a) for z in peaks)<8 for a in q.mean(1)):
                q = np.float32(peaks)
                ids = [f"peak-{seat}-{j}" for j in range(len(q))]
            else:
                continue
        if geometry and len(set(ids))==len(ids):
            outer,order = geometry
            yield seat,outer,[ids[i] for i in order],q[order]


class Perception:
    def __init__(self, enabled=(STRIP,ACTION), folder=WEIGHTS):
        self.nets = {n:Network(n,folder) for n in enabled}
        self.finder = Reader() if STRIP in enabled else None
        self.history, self.past = deque(maxlen=9),deque(maxlen=2)
        self.previous = None
        self.strips, self.actions = {},{}

    def feed(self,pairs):
        for row,image in pairs:
            self.step(row,image)
            yield row,image

    def step(self,row,image):
        f = row["frame"]
        if row["reset"] or self.previous!=(row["segment"],f-1):
            self.history.clear()
            self.past.clear()
        self.previous = row["segment"],f
        points = anchors(row)
        if ACTION in self.nets:
            self.history.append((masks(image,row["tiles"]),points))
            if len(self.history)==9:
                event = self.nets[ACTION].action(action_tensor(self.history,image.shape[1::-1]),f)
                if event:
                    self.actions[f] = event
        if STRIP in self.nets:
            registered = None
            for seat,outer,ids,q in proposals(row["tiles"],image,self.finder):
                if registered is None:
                    registered = [(im,register(old,points)) for im,old in self.past]
                x,n = strip_tensor(image,outer,len(ids),registered)
                read = self.nets[STRIP].strip(x,len(ids))
                read.update(frame=f, seat=seat, ids=ids, aligned=n, centres=q.mean(1).tolist())
                self.strips.setdefault(f,[]).append(read)
            self.past.append((image,points))


def origin(history, state, prior, seat, codes, end, used):
    """The sole eligible play is the last one before reception, by ID.
    A later same-face observation cannot prove vacancy of this footprint."""
    code,tid = prior["codes"][0],prior["id"]
    if prior.get("taken") or prior.get("pending") or not 0<end-prior["frame"]<=40:
        return
    river = {x["key"]:(x["seat"],x["codes"][0]) for x in state["actions"]
             if x["type"]=="play" and not x.get("taken") and x["frame"]<=prior["frame"]}
    allowed = [rule for rule in rules.RULES if rules.claim(
        rule,river,prior["key"],seat,codes,taken=True,active=state["active"],
        consumed=used).status=="pass"]
    if not allowed:
        return
    holes = [(t["frame"],start) for t in history for i,c,start in t["empty"]
             if i==tid and c==code and prior["frame"]-1<=start<t["frame"]<=end
             and 0<t["frame"]-prior["frame"]<=15]
    if not holes or any(tid in t["reads"] or (tid,code) in t["occupied"]
                        for t in history if t["frame"]>=holes[0][0]):
        return
    source = dict(key=prior["key"],seat=prior["seat"],frame=prior["frame"],
                  id=tid,code=code,short=False)
    return source,allowed,holes[0]


def supplement(history,state,group,used,action=None):
    t = history[-1]
    seat,codes = group["seat"],group["codes"]
    actions = state["actions"]
    if (t["conflicts"] or not actions or seat not in (1,2,3) or
        any(e["seat"]==seat and e["type"] in ("set","change") for e in actions)
        or any(p["seat"]==seat for p in t["packs"])
        or not group["accepted"] or group["aligned"]<2
        or group["layout"]!={3:"triple_3",4:"quad_4"}.get(len(codes))
        or group["slot_min"]<SLOT_MIN or group["layout_p"]<LAYOUT_MIN
        or len(group["ids"])!=len(codes) or len(set(group["ids"]))!=len(codes)):
        return
    if action:
        # A single registered observation may bypass the second read only
        # with independently localised pickup and an existing source.
        prior = actions[-1]
        deps = []
    else:
        if len(actions)<2:
            return
        prior,follow = actions[-2:]
        if (follow["type"]!="play" or follow["seat"]!=seat or follow["frame"]!=t["frame"]
            or not prior["frame"]<group["first_frame"]<group["frame"]<follow["frame"]):
            return
        deps = [follow["key"]]
    if prior["type"]!="play" or group["frame"]>=t["frame"]:
        return
    proof = origin(history,state,prior,seat,codes,group["frame"],used)
    if not proof:
        return
    source,allowed,hole = proof
    if action and (not aligned_pickup(action,seat,hole,prior) or group["frame"]<=action["contact"]):
        return
    pack = "strip-"+source["key"]
    return d.revision("claim_origin_resolved",dict(key=pack,frame=group["frame"]),t,
        dict(source=source,seat=seat,codes=codes,action=hole[0],rules=allowed,
             supplement=group["ids"],pack=pack),[source["key"],*deps],
        dict(model=STRIP,empty=hole,receiver=[group["first_frame"],group["frame"]],
             layout=group["layout"],layout_p=group["layout_p"],slot_min=group["slot_min"],
             aligned=group["aligned"],motion=action))


def aligned_pickup(a,seat,hole,prior):
    return (a["kind"]=="claim_river_to_meld" and a["seat"]==seat
            and a["source"]=="river" and a["target"]=="meld"
            and prior["frame"]-1<=a["contact"] and abs(a["contact"]-hole[0])<=3)


def confirm_native(history,state,e,used,motion):
    """Only attach an origin to an unlinked native set, never create faces."""
    t = history[-1]
    actions = state["actions"]
    j = actions.index(e)
    if (not j or actions[j-1]["type"]!="play" or not e.get("pending") or e.get("from")
        or t["conflicts"] or t["frame"]-e["frame"]>5 or len(set(e["ids"]))!=len(e["codes"])):
        return
    prior = actions[j-1]
    proof = origin(history,state,prior,e["seat"],e["codes"],e["frame"],used)
    if not proof:
        return
    s,allowed,hole = proof
    hit = next((a for a in motion if aligned_pickup(a,e["seat"],hole,prior)),None)
    if not hit or not all((z:=t["public"].get(i)) and z["zone"]=="meld" and z["seat"]==e["seat"]
        and z["code"]==c and z["state"]=="clear" and not z.get("inferred_link")
        for i,c in zip(e["ids"],e["codes"])):
        return
    return d.revision("claim_origin_resolved",e,t,
        dict(source=s,seat=e["seat"],pack=e["pack"],codes=e["codes"],action=hole[0],rules=allowed),
        [s["key"]],dict(model=ACTION,empty=hole,motion=hit,receiver=[t["frame"]]))


def revisions(model, facts, states, core, enabled):
    """Build an independent causal projection for each switch combination."""
    states = dict(states)
    out = {}
    history = deque(maxlen=60)
    for t in facts:
        f = t["frame"]
        if not history or t["reset"] or history[-1]["segment"]!=t["segment"]:
            history.clear()
            used,known,seats = set(),set(),set()
            last,confirmed,waiting,guarded = {},{},{},{}
            motion = deque(maxlen=40)
        history.append(t)
        if f in states:
            state = states[f]
        native_sources = set()
        for r in core.get(f,{}).get("revisions",[]):
            if r["kind"]=="claim_origin_resolved":
                known.add(r["target_key"])
                used.add(r["payload"]["source"]["key"])
                native_sources.add(r["payload"]["source"]["key"])
        if ACTION in enabled and f in model.actions:
            motion.append(model.actions[f])
        # If a second copy of our own discard was still in hand, the
        # provisional debit is valid only while that copy is directly seen.
        # Revoke on loss of custody, before a fresh river key can arrive.
        for key,(r,held) in list(guarded.items()):
            p = r["payload"]
            # Retire the entire provisional binding, including its source.
            # Merely hiding its row leaves the source occupied at native bind.
            native = (p["source"]["key"] in native_sources or
                      ("supplement" in p and
                       (any(e["seat"]==p["seat"] and e["type"]=="set" for e in state["actions"])
                        or any(x["seat"]==p["seat"] for x in t["packs"]))))
            if native or (held and held not in t["clear_ids"]):
                revoke = d.revision("revoke",dict(key=key,frame=r["occurred_frame"]),t,
                    dict(revision_id=r["revision_id"]),[],
                    dict(reason="native_priority" if native else "custody_lost"))
                out.setdefault(f,dict(revisions=[]))["revisions"].append(revoke)
                del guarded[key]
        proposals = []
        for key,(r,expires) in list(waiting.items()):
            p = r["payload"]
            s = p["source"]
            if (f>expires or key in used or t["conflicts"] or s["id"] in t["reads"]
                or (s["id"],s["code"]) in t["occupied"] or not state["actions"]
                or state["actions"][-1]["key"]!=r["invalidated_by"][-1]
                or any(e.get("taken") for e in state["actions"] if e["key"]==key)
                or any(x["seat"]==p["seat"] for x in t["packs"])
                or any(x["seat"]==p["seat"] and x["type"]=="set" for x in state["actions"])):
                del waiting[key]
                continue
            held = [(i,c) for i,c in t["clear_ids"] if c==s["code"] and i!=s["id"]]
            if len(held)==1:
                basis = dict(r["basis"],custody=held[0])
                basis.pop("verified")
                proposals.append(d.revision(r["kind"],dict(key=r["target_key"],frame=r["occurred_frame"]),
                    t,p,r["invalidated_by"],basis))
                del waiting[key]
        if ACTION in enabled:
            for e in state["actions"]:
                if e["type"]=="set" and e["key"] not in known:
                    r = confirm_native(history,state,e,used,motion)
                    if r:
                        proposals.append(r)
        if STRIP in enabled:
            for seat,g in list(last.items()):
                if seat in seats or f-g["frame"]>1:
                    continue
                if ACTION in enabled:
                    for a in reversed(motion):
                        if a["kind"]=="claim_river_to_meld" and a["seat"]==seat:
                            r = supplement(history,state,g,used,a)
                            if r:
                                proposals.append(r)
                            break
            for seat,g in confirmed.items():
                if seat not in seats and f-g["frame"]<=25:
                    r = supplement(history,state,g,used)
                    if r:
                        proposals.append(r)
            for read in model.strips.get(f,()):
                s = read["seat"]
                if not read["accepted"] or read["aligned"]<2:
                    continue
                prev = last.get(s)
                last[s] = dict(read,first_frame=f)
                if prev and f-prev["frame"]<=5 and prev["codes"]==read["codes"]:
                    confirmed[s] = dict(read,first_frame=prev["frame"])
        if len(proposals)==1:
            r = proposals[0]
            s = r["payload"]["source"]
            if ("custody" not in r["basis"] and "supplement" in r["payload"] and s["seat"]==0
                  and any(z["zone"]=="hand" and z["code"]==s["code"] and z["id"]!=s["id"]
                          for z in t["items"])):
                waiting[s["key"]] = r,f+5
                continue
            guarded[r["target_key"]] = r,r["basis"].get("custody")
            out.setdefault(f,dict(revisions=[]))["revisions"].append(r)
            used.add(r["payload"]["source"]["key"])
            known.add(r["target_key"])
            if "supplement" in r["payload"]:
                seats.add(r["payload"]["seat"])
    return out

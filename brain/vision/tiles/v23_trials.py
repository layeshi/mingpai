"""V23.4 paired development trials. No sample selection, training or rendering."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HOME = Path(__file__).resolve().parent
sys.path.insert(0,str(HOME))
import v23_decode as core
import v23_perception as vision
from v23_perception import STRIP, ACTION
from public_audit import event_windows

d, audit, trials, require = core.d,core.audit,core.trials,core.require
ROOT = core.ROOT
OLD = ROOT/"brain/evidence/vision-event-recovery"
CORE = "v23_core"
S, A, BOTH = CORE+"+"+STRIP, CORE+"+"+ACTION, CORE+"+"+STRIP+"+"+ACTION
ARMS = {"v21":(), "v22":(), CORE:(), S:(STRIP,), A:(ACTION,), BOTH:(STRIP,ACTION)}
UNSEEN = ("A","B","C_heldout_24")
UNLOCATED = {(3591121,655),(3670159,726),(3030432,330),(3060131,178)}


def validate(reference, games, *, training=(), heldout=(), excluded=()):
    trials.validate(reference,games,excluded=excluded)
    for g in games:
        if g["cohort"] in ("A","B","C_heldout_24") or g["wall"] in heldout:
            require({g["wall"],g.get("parent_wall")}.isdisjoint(training),
                    "training/calibration wall in independent evaluation")


def partitions(ref):
    prior = audit.read(OLD/"excluded-walls.json")
    require(prior==trials.exclusion(ref) and prior["count"]==326,"prior exclusion drift")
    split = audit.read(trials.BUILD/"07-perception/trained_walls.json")
    v07 = [x["wall"] for x in audit.read(ROOT/"build/v07/main/manifest.json")["walls"]
           if x["split"]=="train"]
    require(len(set(v07))==len(v07)==20,"v07 training manifest")
    a,b,c = ({g["wall"] for g in ref if g["cohort"]==k} for k in "ABC")
    require((len(a),len(b),len(c),len(a|b|c),len(ref))==(20,20,130,170,170),"wall count")
    models = {}
    for name in (STRIP,ACTION):
        m = vision.metadata(name)
        parts = []
        for k,field,n in (("train_walls","train_walls",92),("calibration_walls","calibration",14),
                          ("validation_walls","validation",24)):
            part = set(m[k])
            require(len(part)==len(m[k])==n and part==set(split[field]),"model partition "+k)
            parts.append(part)
        train,cal,valid = parts
        extra = set(m["v07_train"])
        require(extra==(set(v07) if name==STRIP else set()) and len(extra)==len(m["v07_train"])
                and set(m["group_a"])==a and set(m["group_b"])==b and train|cal|valid==c,
                "model cohort mismatch")
        seen = train|cal|extra
        overlap = {k:len(ws&seen) for k,ws in zip(UNSEEN,(a,b,valid))}
        require(not any(overlap.values()) and not extra&c,"training/calibration contamination")
        models[name] = dict(export=m["export"],calibration=m["calibration"],validation=m["validation"],
            train=len(train),calibration_count=len(cal),v07=len(extra),independent_intersection=overlap,
            counterfactuals={k:v for k,v in m.get("counterfactuals",{}).items() if k!="details"})
    walls = sorted(set(prior["walls"])|set(v07))
    require(all(trials.DIGEST.fullmatch(x) for x in walls),"wall hash")
    excluded = dict(hash=prior["hash"],prior=prior["count"],v07_train=sorted(v07),
        overlap=len(set(prior["walls"])&set(v07)),count=len(walls),walls=walls,
        sha256_lf=d.sha(("\n".join(walls)+"\n").encode()))
    return dict(models=models,C_train_cal=sorted(train|cal),C_heldout_24=sorted(valid)),excluded


def predict(pairs,names=tuple(ARMS),capture=None):
    """No clip, wall, viewer label, deadline or answer path crosses this API."""
    enabled = [k for k in (STRIP,ACTION) if any(k in ARMS[n] for n in names)]
    model = vision.Perception(enabled)
    def projections(lines,facts,states,base):
        if capture is not None:
            capture.update(model=model,lines=lines)
        result = {}
        for n in names:
            if n in ("v21","v22"):
                continue
            if not ARMS[n]:
                result[n] = base
                continue
            patch = vision.revisions(model,facts,states,base,ARMS[n])
            # Release any temporary source before binding native evidence
            # received on the same frame. Never reorder native revisions.
            result[n] = d.combine(patch,{"native":base},("native",))
        return result
    out = core.predict(model.feed(pairs),names,projections=projections)
    if capture is not None:
        capture.update(books=out[0])
    return out


def truth_tiles(job, wanted):
    path = job/"frames.jsonl"
    with (path.open("rb") if path.exists() else gzip.open(str(path)+".gz")) as h:
        return {i:json.loads(line)["tiles"] for i,line in enumerate(h) if i in wanted}


def audit_groups(job,result):
    """A correct source alone does not prove the other slots of a chow."""
    rows = [(n,r) for n,g in result["games"].items() for r in g["corrections"]
            if r["basis"].get("model") in (STRIP,ACTION)]
    if not rows:
        return
    viewer = result["games"]["v21"]["viewer"]
    events = audit.read(job/"events.json")["events"]
    calls = [(a,b,math.ceil(b["end"]*5)) for a,b in zip(events,events[1:])
             if a["action"]=="PLAY" and b["action"] in ("CHI","PENG","GANG","BU","OPEN")]
    labels = truth_tiles(job,{f for a,b,f in calls})
    for n,r in rows:
        p = r["payload"]
        s = p["source"]
        matches = [f for a,b,f in calls if f in labels and a["tiles"][0] in b["tiles"]
                   and (a["seat"]-viewer)%4==s["seat"] and (b["seat"]-viewer)%4==p["seat"]
                   and a["code"]==s["code"] and abs(5*a["end"]-s["frame"])<=7
                   and b["time"]*5-7<=p["action"]<=f+7
                   and Counter(labels[f][i]["code"] for i in b["tiles"])==Counter(p["codes"])]
        r["group_matches"] = matches
        if len(matches)!=1:
            r["correct"] = False
            result["errors"].append([n,"group mismatch",r["target_key"]])


def diagnostic(job,g,books,aliases,lines,model):
    """Scoring only. Fixed event windows, native packs, model and projected
    groups are distinct measurements. A contact never counts as a play."""
    events = audit.read(job/"events.json")["events"]
    viewer,rule = g["viewer"],g["rule"].removesuffix("-v1")
    windows = event_windows(events,viewer,[t["frame"] for t in g["turns"]])
    for i,e in enumerate(events):
        if e["action"]=="GANG" and e["seat"]!=viewer and i and events[i-1]["action"]=="PLAY":
            start = math.ceil(e["end"]*5)
            windows.append(dict(index=i,start=start,stop=next((t["frame"] for t in g["turns"]
                if t["frame"]>=start),len(lines)-1),seat=(e["seat"]-viewer)%4))
    wanted = {x["start"] for x in windows}
    if g["seed"]==2962025:
        wanted.update(model.strips)
    labels = truth_tiles(job,wanted)
    _,states,emitted,packs,conflicts = trials.observations(b"\n".join(lines),())
    counts = {}
    if g["group"]=="regular":
        for n,book in books.items():
            rec = [{"frame":r["frame"],n:r[rule]} for r in book["records"]]
            inputs = ({n:states},{n:conflicts},emitted,rec,book["plays"])
            counts[n] = trials.score_observed(job,"regular",False,inputs,(n,))["stats"][n]
    def first(w,match):
        return next((f for f in range(w["start"],w["stop"]+1) if match(f)),None)
    for w in windows:
        e = events[w["index"]]
        s = w["seat"]
        codes = sorted(labels[w["start"]][i]["code"] for i in e["tiles"])
        w.update(op=e["action"],codes=codes)
        w["native"] = first(w,lambda f:any(x["seat"]==s and Counter(x["codes"])>=Counter(codes)
                                            for x in packs[f]))
        w["registered"] = first(w,lambda f:any(x["seat"]==s and x["accepted"] and x["aligned"]>=2
            and sorted(x["codes"])==codes for x in model.strips.get(f,())))
        w["ledger"] = {n:first(w,lambda f:any(Counter(y)>=Counter(codes)
            for y in books[aliases[n]]["records"][f][rule]["melds"][s])) for n in (CORE,S,A,BOTH)}
    check = Counter()
    if g["seed"]==2962025:
        for f,reads in model.strips.items():
            for x in reads:
                if x["seat"]!=3:
                    continue
                faces = [np.float32(t["quad_px"]) for t in labels[f] if t["zone"]=="meld" and t["code"]=="T7"]
                for xy,code in zip(x["centres"],x["codes"],strict=True):
                    if not any(cv2.pointPolygonTest(q,tuple(xy),False)>=0 for q in faces):
                        continue
                    check["slots"]+=1
                    check["b7_raw"]+=int(code=="B7")
                    if x["accepted"]:
                        check["accepted"]+=1
                        check["b7_accepted"]+=int(code=="B7")
                    if f==243:
                        check["f243_t7"]+=int(code=="T7")
    def hits(kind,s,start,end):
        return [a for f,a in model.actions.items() if start<=f<=end and a["seat"]==s and a["kind"]==kind]
    moves,missed = [],[]
    for i,e in enumerate(events):
        s = (e["seat"]-viewer)%4
        start,end = math.ceil(e["time"]*5),math.ceil(e["end"]*5)
        if e["action"]=="PLAY" and s==0 and (g["seed"],start-1) in UNLOCATED:
            found = hits("discard",0,start,end+2)
            missed.append(dict(frame=start-1,previous=events[i-1]["action"],end=end,hits=found,
                located=any(abs(x["contact"]-start)<=2 for x in found),
                matched={n:start-1 in trials.match_plays(trials.decisions(events,viewer,5),
                    books[aliases[n]]["plays"]) for n in (CORE,S,A,BOTH)}))
        if e["action"] in ("HU","SELF"):
            kind = "hu"
        elif e["action"] in ("CHI","PENG","GANG","BU") and i and events[i-1]["action"]=="PLAY":
            kind = "claim_river_to_meld"
        else:
            continue
        found = hits(kind,s,start,end)
        native = books[aliases[CORE]]
        resolved = (any(s==x["seat"] and abs(start-x["start"])<=7 for x in native["turnovers"])
                    if kind=="hu" else any(s==x["seat"] and start-2<=x["actionFrame"]<=end+2
                                             for x in native["proofs"]))
        moves.append(dict(kind=kind,op=e["action"],seat=s,start=start,end=end,native_proof=resolved,
                          hit=bool(found),within_two=any(abs(x["contact"]-start)<=2 for x in found)))
    race = {}
    if g["seed"]==3680715:
        race = {n:[books[aliases[n]]["records"][f][rule]["rivers"][0].count("W9")
                   for f in (357,358)] for n in (CORE,S,A,BOTH)}
    return dict(counts=counts,calls=windows,t7=check,moves=moves,unlocated=missed,race=race)


def grade(job):
    source,g,*_ = job
    capture = {}
    result,cuts = core.grade(job,predictor=lambda pairs:predict(pairs,capture=capture))
    audit_groups(source[0].parent,result)
    model = capture["model"]
    result["latencies"] = {k:v.ms for k,v in model.nets.items()}
    result["checks"] = []
    result["diagnostic"] = diagnostic(source[0].parent,g,aliases=result["aliases"],**capture) if g["cohort"]!="C" else {}
    result["observed"] = dict(actions=len(model.actions),strips=sum(map(len,model.strips.values())),
        accepted=sum(x["accepted"] for reads in model.strips.values() for x in reads))
    return result,cuts


def prefix(job):
    source,donor,cut,original = job
    def run(pairs):
        _,seals,aliases,*_ = predict(pairs,tuple(original))
        return {n:seals[aliases[n]] for n in original}
    short,other = run(d.pictures(source,cut)),run(d.fork(source,donor,cut))
    return {n:dict(cut=cut,donor=donor[0].parent.name,suffix=len(other[n])-cut-1,
        digest=d.sha(d.wire(short[n])),passed=len(short[n])==cut+1 and len(other[n])==cut+9
        and audit.prefix_invariance_check(orig,short[n],other[n]) is True)
        for n,orig in original.items()}


def replay(ref,archive,workers):
    sources = d.sources(ref)
    fixed = archive["fixed_unstable"]
    require(len(set(fixed["frames"]))==len(fixed["frames"])==30 and
            sum(g["clip"]==fixed["clip"] for g in ref)==1,"fixed controls")
    old = audit.by_wall(archive["rounds"])
    cuts = {s[0].parent.name for _,s,cut,_ in core.cw.recordings() if cut}
    results,pending = [None]*len(ref),{}
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        zero = pool.submit(core.zero)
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
            print("replay",j,g["seed"],[sum(t["ok"] for t in r["games"][r["aliases"][n]]["turns"])
                  for n in ARMS],r["errors"],"cuts",len(pending),round(time.monotonic()-start,1),flush=True)
        for j,task in enumerate(as_completed(pending),1):
            checks = task.result()
            results[pending[task]]["checks"].append(checks)
            if j%5==0 or j==len(pending) or not all(x["passed"] for x in checks.values()):
                print("prefix",j,len(pending),all(x["passed"] for x in checks.values()),
                      round(time.monotonic()-start,1),flush=True)
        return results,zero.result()


def eligible(m):
    x = m["all"]
    failures = [k for k in ("wrong_or_late","unpaused_public_error","false_correction",
               "lost_v23_core_turns","replaced_v23_core_turns","changed_after_report",
               "unverified_transfers","lost_v22_turns","lost_v21_turns") if x[k]]
    failures += [k for k in ("wrong_removal_frames","stable_error","allowed_error","fixed_failed")
                 if x["frame_audit"][k]]
    if x["frame_audit"]["frames"]!=97692 or x["fixed_blocked"]!=30:
        failures.append("frame audit")
    if x["cuts"]!=2*len(x["added_turns"]) or x["prefix_invariance_check"] is not True:
        failures.append("prefix")
    if m["unseen"]["delta_vs_core"]<=0:
        failures.append("no_unseen_gain")
    return failures


def choose(matrix):
    for n in (CORE,S,A,BOTH):
        m = matrix[n]
        m["reject"] = sorted(set(eligible(m)+m["errors"]))
        if n==CORE:
            if "no_unseen_gain" in m["reject"]:
                m["reject"].remove("no_unseen_gain")
            require(not m["reject"],"unsafe core "+str(m["reject"]))
        if n==BOTH and any(matrix[x]["reject"] for x in (S,A)):
            m["reject"].append("single_switch_rejected")
    return max((n for n in (CORE,S,A,BOTH) if not matrix[n]["reject"]),
               key=lambda n:(matrix[n]["unseen"]["auto_ok"],-len(ARMS[n])))


def groups(ref,split):
    ids = defaultdict(list)
    for i,g in enumerate(ref):
        c,k = g["cohort"],g["group"]
        part = c if c!="C" else ("C_heldout_24" if g["wall"] in split["C_heldout_24"] else "C_train_cal")
        for key in {c,c+"_"+k,k,"all",part,part+"_"+k}:
            ids[key].append(i)
        if part in UNSEEN:
            ids["unseen"].append(i)
    return ids


def compare_core(m,games,base):
    lost = replaced = 0
    for old,new in zip(base,games,strict=True):
        for a,b in zip(old["turns"],new["turns"],strict=True):
            if a["ok"]:
                lost += not b["ok"]
                replaced += b["ok"] and any(a[k]!=b[k] for k in ("source","reported","view_sha256"))
    m.update(lost_v23_core_turns=lost,replaced_v23_core_turns=replaced,
             delta_vs_core=m["auto_ok"]-sum(t["ok"] for g in base for t in g["turns"]))


def diagnostics(ref,results,ids):
    out = {}
    for k in ("A_regular","B_regular","A","B"):
        ds = [results[i]["diagnostic"] for i in ids[k]]
        calls = [x for z in ds for x in z["calls"] if x["op"] in ("PENG","CHI")]
        seats = {}
        for s,label in ((3,"left"),(2,"opposite"),(1,"right")):
            here = [x for x in calls if x["seat"]==s]
            seats[label] = dict(total=len(here),native=sum(x["native"] is not None for x in here),
                with_registered=sum(x["registered"] is not None or x["native"] is not None for x in here),
                ledger={n:sum(x["ledger"][n] is not None for x in here) for n in (CORE,S,A,BOTH)})
        moves = {}
        for kind in ("claim_river_to_meld","hu"):
            here = [x for z in ds for x in z["moves"] if x["kind"]==kind]
            moves[kind] = dict(total=len(here),hit=sum(x["hit"] for x in here),
                               within_two=sum(x["within_two"] for x in here),
                               no_native_proof=sum(not x["native_proof"] for x in here),
                               hit_without_native=sum(not x["native_proof"] and x["hit"] for x in here))
        out[k] = dict(seats=seats,actions=moves)
    for key in ("unlocated","calls"):
        out[key] = [dict(seed=g["seed"],group=g["cohort"]+"_"+g["group"],**x)
                    for g,r in zip(ref,results) for x in r["diagnostic"].get(key,[])]
    require({(x["seed"],x["frame"]) for x in out["unlocated"]}==UNLOCATED,"missing targets")
    for key in ("t7","race"):
        out[key] = next(r["diagnostic"][key] for r in results if r["diagnostic"].get(key))
    for n in (STRIP,ACTION):
        values = [v for r in results for v in r["latencies"][n]]
        p50,p95 = np.percentile(values,[50,95])
        out[n] = dict(samples=len(values),p50_ms=float(p50),p95_ms=float(p95))
    return out


def summarize(ref,results,zero,split,archive):
    require(zero["streams"]==60 and zero["mismatches"]==0,"zero-revision regression")
    ids = groups(ref,split)
    training = set(split["C_train_cal"]) | set(vision.metadata(STRIP)["v07_train"])
    games,frames,errors = defaultdict(list),defaultdict(list),defaultdict(list)
    prefixes,rounds = [],[]
    for g,r in zip(ref,results,strict=True):
        for e in r["errors"]:
            require(e[0] in r["games"],"core control "+str(e))
            for n,k in r["aliases"].items():
                if k==e[0]:
                    errors[n].append(str(g["seed"])+" "+str(e))
        checks = sorted(r["checks"],key=lambda item:next(iter(item.values()))["cut"])
        for entry in checks:
            prefixes.append(dict(seed=g["seed"],clip=g["clip"],checks=entry))
        for n,k in r["aliases"].items():
            cuts = {z[n]["cut"]:z[n]["passed"] for z in checks if n in z}
            games[n].append(dict(r["games"][k],cuts=cuts,prefix_checks=list(cuts.values()),branch=n))
            frames[n].append(r["frames"][k])
        rounds.append(dict(seed=g["seed"],clip=g["clip"],wall=g["wall"],group=g["cohort"]+"_"+g["group"],
            **{k:r[k] for k in ("aliases","games","frames","observed","diagnostic","errors")}))
    matrix = {}
    for n in ARMS:
        validate(ref,games[n],training=training,heldout=split["C_heldout_24"])
        row = matrix[n] = dict(errors=errors[n],vision={})
        for key,indices in ids.items():
            sub = lambda seq:[seq[i] for i in indices]
            m = row[key] = core.metric(sub(ref),sub(games["v22"]),sub(games[n]),sub(frames[n]))
            compare_core(m,sub(games[n]),sub(games[CORE]))
            if key in trials.GROUPS:
                require((m["games"],m["turns"])==trials.GROUPS[key],"denominator "+key)
            if key in ("A_regular","B_regular"):
                row["vision"][key] = dict(core.sum_counters(
                    results[i]["diagnostic"]["counts"][results[i]["aliases"][n]] for i in indices))
        x = row["all"]
        x["fixed_blocked"] = 30-x["frame_audit"]["fixed_failed"] if n!="v21" else None
        x["model_revisions"] = dict(Counter(r["basis"]["model"] for g in games[n]
            for r in g["corrections"] if "model" in r["basis"]))
        require(x["frame_audit"]["frames"]==97692 and x["turns"]==796,"frame or turn drift")
    require([matrix[n]["all"]["auto_ok"] for n in ("v21","v22",CORE)]==[409,427,459]
            and not errors["v21"] and not errors["v22"],"frozen reference drift")
    require(matrix["v22"]["vision"]["A_regular"]==archive["v22_candidate"]["vision"] and
            matrix["v21"]["vision"]["A_regular"]==archive["v21"]["vision"],"vision drift")
    selected = choose(matrix)
    controls = d.faults()
    require(controls["total"]==18 and not controls["false_correction"],"fault regression")
    stats = [r["continuity"] for r in results]
    mid = [s["midgame"] for s in stats if s["midgame"] is not None]
    require(len(mid)==10 and not any(mid) and not any(s["released"] for s in stats),"continuity regression")
    matrix["v23_candidate"] = matrix[selected]
    report = dict(arms=ARMS,selected=selected,results=matrix,rounds=rounds,prefix_checks=prefixes,
                  zero_revisions=zero,partitions=split,fixed_unstable=archive["fixed_unstable"],
                  fault_controls=controls,midgame_rejected=len(mid))
    summary = dict(scope="development",selected=selected,switches=ARMS[selected],v23_candidate=matrix[selected],
        v21=matrix["v21"],v22=matrix["v22"],perception=diagnostics(ref,results,ids),
        prefixes=[dict(seed=p["seed"],**p["checks"][selected]) for p in prefixes if selected in p["checks"]],
        zero_revisions=zero,independent_test=None,device_test=None)
    return report,summary


def versions():
    files = [HOME/n for n in ("v23_decode.py","v23_perception.py","v23_trials.py","web/v23_book.js",
        "v23_stream.cjs","action_spotter.py","continuity_witness.py","public_rounds.py","stay_rounds.py",
        "turn_blind.py","web/public_actions.js","web/turn_order.js","predict.py","v19.py")]
    files.extend(vision.WEIGHTS/(n+ext) for n in (STRIP,ACTION) for ext in (".onnx",".meta.json"))
    files.extend([ROOT/"build/v07/main/manifest.json",OLD/"summary.json",OLD/"excluded-walls.json",
                  trials.BUILD/"07-perception/trained_walls.json"])
    return {**trials.versions(),**{str(p.relative_to(ROOT)):audit.digest(p) for p in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    start = time.monotonic()
    manifest = versions()
    ref = audit.load_baseline(verify_inputs=True)
    split,excluded = partitions(ref)
    archive = audit.read(OLD/"summary.json")
    require(all(g["observations"]["verified"] for g in ref),"input receipt")
    results,zero = replay(ref,archive,args.workers)
    require(manifest==versions(),"implementation changed during trial")
    report,summary = summarize(ref,results,zero,split,archive)
    report.update(implementation=manifest,workers=args.workers,elapsed_s=time.monotonic()-start)
    summary.update(implementation_sha256=d.sha(d.wire(sorted(manifest.items()))),
                   excluded_count=excluded["count"],excluded_sha256_lf=excluded["sha256_lf"])
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in (("excluded-walls",excluded),("ablation",report),("summary",summary)):
        (args.out/(name+".json")).write_bytes(d.wire(data)+b"\n")
    for n,m in report["results"].items():
        print(n,[m[k]["auto_ok"] for k in ("A_regular","B_regular","C_heldout_24","C_train_cal","all")],
              m.get("reject"))
    print("selected",summary["selected"],"seconds",round(report["elapsed_s"],2))


if __name__=="__main__":
    main()

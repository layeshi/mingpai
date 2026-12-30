"""V22.9 offline development replay. No rendering, training or default switch."""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
import event_decode as d
import public_rounds
from public_audit import observations, verify_transfers
from replay_score import decisions, match_plays, public, score_observed
from resume_score import score

audit = d.audit
ROOT = d.ROOT
BUILD = ROOT / "build/v22"
BASE = d.FULL
V21 = "v21"
ARMS = {BASE: ()}
for count in (1, 2, 3):
    for features in itertools.combinations(d.FEATURES, count):
        ARMS["+" + "".join("ABC"[d.FEATURES.index(k)] for k in features)] = features
NAMES = (V21, "+04", "+05+06", *ARMS)
GROUPS = dict(zip(("A_regular","A_stress","B_regular","B_stress","C_regular","C_stress"),
                  ((16,81),(4,20),(16,72),(4,21),(96,453),(34,149))))
DIGEST = re.compile("[a-f0-9]{64}")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate(reference, runs, *, excluded=()):
    """Admission for an immutable selection. Only *new* walls use the blacklist."""
    old, new = audit.by_wall(reference), audit.by_wall(runs)
    require(old.keys() == new.keys(), "wall substitution")
    seen = set()
    for wall, g in new.items():
        a = old[wall]
        parent = g.get("parent_wall", wall)
        require(parent not in seen and parent not in excluded and wall not in excluded
                and parent == a.get("parent_wall", wall), "derived or excluded wall")
        seen.add(parent)
        require(all(g.get(k) == a.get(k) for k in
                    ("cohort","group","clip","batch","rule","viewer","seed","input_sha256")),
                "changed selection or video")
        obs = g.get("observations") or {}
        require(obs == a["observations"] and obs.get("verified") is True
                and obs.get("input_sha256") == g["input_sha256"]
                and all(DIGEST.fullmatch(x or "") for x in (wall, g["input_sha256"],
                        obs.get("tracks_sha256"), g.get("receipt"))), "incomplete receipts")
        require(g.get("manual") is False and not g.get("edits"), "manual input")
        require([t["frame"] for t in a["turns"]] == [t["frame"] for t in g["turns"]],
                "changed opportunities")
        for r in g["evidence"]:
            require(r["frame"] >= r["last_frame"] and r["origin_segment"] == r["segment"],
                    "future or cross-segment evidence")
        needed = set()
        for t, u in zip(a["turns"], g["turns"], strict=True):
            require(not u.get("manual") and not u.get("assisted"), "manual correction")
            if not u["ok"]:
                continue
            require(not u.get("tier") and not u.get("decision_only") and
                    u["status"] == audit.MATCH and not u["blocked"] and not u["wrong"]
                    and not u["unsafe"] and 0 <= u["source"] <= u["frame"] < u["reported"],
                    "not a strict, causal comparison")
            if not t["ok"]:
                needed.update((u["source"], u["reported"]))
        require(all(x is True for x in g.get("prefix_checks", []))
                and all(g.get("cuts", {}).get(f) is True for f in needed),
                "missing or inconsistent prefix")


def predict(pairs, names):
    """No group, seed, rule selection, deadline, discard or ground truth."""
    start = time.monotonic()
    strip = any(d.FEATURES[0] in ARMS.get(n, ()) for n in names)
    lines, hashes, facts = (d.observe_trials if strip else d.observe)(pairs)
    if not strip:
        for t in facts:
            t["strips"] = []
    observed = time.monotonic()
    base = d.ledger(lines)
    states = base.pop("states")
    decoder = d.decode(facts, states)
    full = d.inputs(facts, decoder, True)
    extras = d.enhancements(facts, states, decoder)
    configs = {"+04": d.inputs(facts, None, True), "+05+06": d.inputs(facts, decoder)}
    configs.update({k:d.combine(full, extras, v) for k,v in ARMS.items()})
    by_message = {}
    books, seals, aliases = {}, {}, {}
    for name in names:
        if name == V21:
            import subprocess
            book = json.loads(subprocess.check_output(
                ["node", HOME / "public_stream.cjs"], input=b"\n".join(lines)))["source"]
            patch = {}
        else:
            patch = configs[name]
            key = d.wire(patch)
            if key in by_message:
                aliases[name] = by_message[key]
                continue
            by_message[key] = name
            book = d.ledger(lines, patch) if patch else base
        books[name] = book
        aliases[name] = name
        seals[name] = d.seal(hashes, patch, book)
    timing = dict(observe_s=observed-start, decode_s=time.monotonic()-observed)
    return books, seals, aliases, configs, base, lines, facts, extras, timing


def check_evidence(patches, facts):
    evidence = []
    for f, msg in patches.items():
        rows = list(msg.get("revisions", []))
        rows.extend(msg[k] for k in ("hand_candidate","visual_confirmation") if k in msg)
        for r in rows:
            start = r.get("occurred_frame", r.get("first_frame",r.get("standing_frame", f)))
            source = r.get("payload",{}).get("source",{})
            for i in (start, source.get("frame", start)):
                require(0 <= i <= f and facts[i]["segment"] == facts[f]["segment"] == r["segment"]
                        and not any(t["reset"] for t in facts[i+1:f+1]), "broken dependency")
            last = r.get("evidence_frame", r.get("frame"))
            require(last == f, "non-causal delivery")
            evidence.append(dict(frame=f, segment=r["segment"], origin_segment=facts[start]["segment"],
                                 last_frame=last))
    return evidence


def grade(args):
    reference, source, unstable = args
    job = source[0].parent
    books, seals, aliases, configs, base, lines, facts, extras, timing = predict(d.pictures(source), NAMES)
    receipts = {n:d.sha(d.wire([s, books[n]["plays"]])) for n,s in seals.items()}
    # Answer files are opened here, after every rule/lack branch is sealed.
    graded = score(job, books)
    graded.update(group=reference["group"], batch=reference["batch"])
    events = audit.read(job / "events.json")["events"]
    viewer, rule = graded["viewer"], graded["rule"]
    lack = next((e["code"] for e in events if e["action"]=="LACK" and e["seat"]==viewer), "")
    truth = list(d.frame_truth(job, viewer))
    metric = reference["cohort"] == "A" and reference["group"] == "regular"
    if metric:
        _, states, emitted, _, conflicts = observations(b"\n".join(lines), ())
    games, frames, counts, failures, prefixes = {}, {}, {}, {}, {}
    for n, book in books.items():
        require(not any(d.rules.validate(**c["view"]).status != "pass" for play in book["plays"]
                        for c in play["candidates"].values() if c.get("view")), "invalid comparison")
        b = graded[n]
        b["input_sha256"] = reference["observations"]["input_sha256"]
        b["unverified"] = verify_transfers(events,viewer,book)
        b["corrections"] = [dict(r,correct=d.grade_revision(r,events,viewer))
            for rec in book["records"] for r in rec.get("receipts", [])
            if r.get("applied_frame") == rec["frame"]]
        g = games[n] = audit.scored_game(graded, reference["cohort"], n)
        g.update(observations=reference["observations"], manual=False, receipt=receipts[n],
                 cuts={}, evidence=check_evidence(configs.get(n,{}), facts))
        frames[n] = d.compare_frames(book, truth, rule, lack, base)
        failures[n] = [f for f in unstable if n != V21 and
                       any(book["records"][f]["gates"][lack][k] for k in
                           ("comparison_allowed","current_action_stable"))]
        if metric:
            rec = [{"frame":r["frame"], n:r[rule]} for r in book["records"]]
            inputs = ({n:states},{n:conflicts},emitted,rec,book["plays"])
            counts[n] = score_observed(job,"regular",False,inputs,(n,))["stats"][n]
        matched = match_plays(decisions(events,viewer,5), book["plays"])
        for a,t in zip(reference["turns"],g["turns"],strict=True):
            f = t["frame"]
            if n == V21:
                require(all(a[k]==t[k] for k in ("frame","ok","status","unsafe","wrong","source")),
                        "V21 drift")
            if t["ok"]:
                play = book["plays"][matched[f]]
                t["view_sha256"] = d.sha(d.wire(play["candidates"][lack]["view"]))
                require(t["segment"] == facts[t["source"]]["segment"] == facts[t["reported"]]["segment"],
                        "segment mismatch")
                if not a["ok"]:
                    prefixes[n] = seals[n]
            elif metric and t["status"] == "局面不符":
                raw = book["plays"][matched[f]]["candidates"][lack]["raw"]
                actual = public(raw) + Counter(("hand",0,c) for c in raw["hand"])
                t["missing"] = list((truth[f]-actual).elements())
                t["surplus"] = list((actual-truth[f]).elements())
    # Preserve the exact interventions and the native inputs for failure attribution.
    detail = dict(
        strips=[(t["frame"],p["codes"]) for t in facts for p in t["strips"]],
        enabled={k:list(v) for k,v in extras.items()},
        proposals=[(t["frame"],len(t["direct"]),len([p for p in t["packs"] if p["seat"]==0]),
                    base["records"][t["frame"]][rule]["blocked"])
                   for t in facts if metric and any(0 <= turn["frame"] - t["frame"] < 4
                                                     for turn in reference["turns"])])
    return dict(games=games, aliases=aliases, frames=frames, counts=counts, counter=failures,
                timing=timing, detail=detail, prefixes=prefixes)


def cut_job(args):
    source, donor, cut, names, original = args
    def replay(pairs):
        _, seals, aliases, *_ = predict(pairs, names)
        return {k:seals[aliases[k]] for k in names}
    short = replay(d.pictures(source, cut))
    other = replay(d.fork(source, donor, cut))
    return {k:dict(cut=cut, donor=donor[0].parent.name, suffix=len(other[k])-cut-1,
                   digest=d.sha(d.wire(short[k])),
                   passed=len(short[k])==cut+1 and len(other[k])==cut+9
                   and audit.prefix_invariance_check(original[k],short[k],other[k]) is True)
            for k in names}


def play_all(ref, workers):
    src = d.sources(ref)
    fixed = audit.read(BUILD / "02-ledger/summary.json")["interface_test"]
    unstable = [r["frame"] for r in audit.read(
        ROOT / "outputs/识别瓶颈复核-20261230/prefix.json")["differences"]]
    require(len(set(unstable)) == len(unstable) == 30, "missing fixed frames")
    start = time.monotonic()
    results = [None]*len(ref)
    todo = {}
    with ProcessPoolExecutor(workers) as pool:
        tasks = {pool.submit(grade, (g,src[g["clip"]],unstable if g["clip"]==fixed["clip"] else [])):i
                 for i,g in enumerate(ref)}
        for j,task in enumerate(as_completed(tasks),1):
            i = tasks[task]
            r = results[i] = task.result()
            g = ref[i]
            prefixes = r.pop("prefixes")
            cuts = defaultdict(dict)
            r["prefix"] = []
            for name, orig in r["aliases"].items():
                if orig not in prefixes:
                    continue
                for a,t in zip(g["turns"],r["games"][orig]["turns"],strict=True):
                    if t["ok"] and not a["ok"]:
                        for cut in (t["source"],t["reported"]):
                            cuts[cut][name] = prefixes[orig]
            donor = next(s for k,s in src.items() if k!=g["clip"] and s[2]=="candidate")
            for f, streams in cuts.items():
                task = pool.submit(cut_job, (src[g["clip"]],donor,f,list(streams),streams))
                todo[task] = r
            if cuts or j%10==0 or any(r["detail"]["enabled"].values()):
                print("replay",j,g["seed"],"qualified",
                      {k:sum(t["ok"] for t in v["turns"]) for k,v in r["games"].items()},
                      "features", {k:len(v) for k,v in r["detail"]["enabled"].items()},
                      "cuts",len(todo),round(time.monotonic()-start,1),flush=True)
        for j,task in enumerate(as_completed(todo),1):
            r = todo[task]
            checks = task.result()
            r["prefix"].append(checks)
            print("prefix", j, len(todo), all(x["passed"] for x in checks.values()),
                  round(time.monotonic()-start,1),flush=True)
    return results, dict(clip=fixed["clip"],frames=unstable)


def exclusion(ref):
    prior = public_rounds.reserve()
    holdout = audit.checked_archive(audit.ARCHIVE / "holdout/selection.json")
    public_rounds.check_selection(holdout, prior)
    split = audit.read(BUILD/"07-perception/trained_walls.json")
    train, cal, valid, a = (set(split[k]) for k in
                            ("train_walls","calibration","validation","group_a_walls"))
    capture = set(audit.read(BUILD/"08-capture/capture_report.json")["walls"].values())
    require(a == {x["wall"] for x in holdout} and len(prior | a) == 326
            and (len(train),len(cal),len(valid)) == (92,14,24)
            and train | cal == set(split["training_and_calibration"])
            and len(train | cal | valid | a) == 150
            and train | cal | valid == {g["wall"] for g in ref if g["cohort"]=="C"},
            "contaminated training split")
    walls = prior | a | train | cal | valid | capture | {g["wall"] for g in ref}
    require(all(DIGEST.fullmatch(w) for w in walls), "invalid wall hash")
    return dict(hash=split["hash"], prior=len(prior), holdout=len(a), training=len(train),
                calibration=len(cal), validation=len(valid), capture=len(capture),
                additional_training_calibration=len((train|cal)-(prior|a)),
                count=len(walls),walls=sorted(walls))


def versions():
    files = [HOME / name for name in (
        "event_trials.py","event_audit.py","event_decode.py","web/event_book.js","event_stream.cjs",
        "public_rules.py","table_witness.py","soft_faces.py","draw_witness.py","strip_reader.py",
        "public_stream.cjs","public_audit.py","resume_score.py","replay_score.py",
        "weights/faces.onnx","weights/v19/faces.onnx","weights/finder.onnx","weights/v07/finder.onnx")]
    files.extend([ROOT/"build/v18/core/mingju_review", BUILD/"01-baseline/baseline.json",
                  BUILD/"01-baseline/fault-pairs.json", BUILD/"02-ledger/summary.json",
                  BUILD/"03-decision/sensitivity.json", BUILD/"04-hand/draw_audit.json",
                  BUILD/"05-table/table_audit.json", BUILD/"06-decode/ablation.json",
                  BUILD/"07-perception/perception_ablation.json",BUILD/"08-capture/capture_report.json"])
    freeze = audit.read(BUILD/"07-perception/freeze.json")
    for path, value in freeze["files"].items():
        if path != "brain/vision/tiles/event_decode.py":
            require(audit.digest(ROOT/path)==value, "V22.7 drift "+path)
            files.append(ROOT/path)
    return {str(p.relative_to(ROOT)):audit.digest(p) for p in files}


def branch(r, name):
    k = r["aliases"][name]
    cuts = {z[name]["cut"]:z[name]["passed"] for z in r["prefix"] if name in z}
    g = dict(r["games"][k], cuts=cuts, prefix_checks=list(cuts.values()), branch=name)
    return dict(games={name:g},frames={name:r["frames"][k]},counter={name:r["counter"][k]})


def metrics(ref, runs, name):
    result = d.summarize(ref,runs,name)
    result.pop("by_wall")
    result.pop("added_turns")
    result.pop("lost_v21_turns")
    result["zero"] = sum(not any(t["ok"] for t in r["games"][name]["turns"]) for r in runs)
    result["longest"] = max((sum(1 for _ in streak) for r in runs
        for good,streak in itertools.groupby(r["games"][name]["turns"],lambda t:t["ok"])
        if not good),default=0)
    return result


def summarize(ref, results, name):
    runs = [branch(r,name) for r in results]
    games = [r["games"][name] for r in runs]
    validate(ref,games)
    total = metrics(ref,runs,name)
    groups, ten = {}, Counter()
    for group, expected in GROUPS.items():
        ids = [i for i,g in enumerate(ref) if g["cohort"]+"_"+g["group"] == group]
        m = groups[group] = metrics([ref[i] for i in ids],[runs[i] for i in ids],name)
        require((m["games"],m["turns"])==expected, "denominator "+group)
        if group=="A_regular":
            for i in ids:
                ten.update(results[i]["counts"][results[i]["aliases"][name]])
    regular = [i for i,g in enumerate(ref) if g["group"]=="regular"]
    fixed = d.fixed_pairs([ref[i] for i in regular],[games[i] for i in regular])
    bad = [k for k in ("wrong_or_late","unpaused_public_error","false_correction",
           "changed_after_report","unverified_transfers","lost_count","fixed_counterexamples_failed")
           if total[k]]
    bad.extend(k for k in ("wrong_removal_frames","allowed_error","stable_error")
               if total["frame_audit"].get(k))
    for r,g in zip(results,games,strict=True):
        for compare in ((V21,BASE) if name in ARMS else (V21,)):
            old = r["games"][r["aliases"][compare]]
            if g["extras"] > old["extras"]:
                bad.append("extra")
            for a,b in zip(old["turns"],g["turns"],strict=True):
                if a["ok"] and (not b["ok"] or any(a[k]!=b[k] for k in
                                ("source","reported","view_sha256"))):
                    bad.append("replaced_"+compare)
        if g["seed"]==3551736 and any(x["target_key"]=="play-558" for x in g["corrections"]):
            bad.append("seat_churn")
    return dict(all=total,groups=groups,fixed_regular=fixed,vision=dict(ten),reject=sorted(set(bad)))


def breakdown(games):
    subsets = defaultdict(Counter)
    for g in games:
        for k in (g["rule"],"seat_"+str(g["viewer"]),g["batch"]):
            m = subsets[k]
            m["rounds"] += 1
            m["turns"] += len(g["turns"])
            m["qualified"] += sum(t["ok"] for t in g["turns"])
    return subsets


def archive(ref,results,unstable,manifest,workers,elapsed):
    matrix = {}
    for name in NAMES:
        try:
            matrix[name] = summarize(ref, results, name)
        except ValueError as error:
            if name not in ARMS or name == BASE:
                raise
            matrix[name] = dict(reject=[str(error)])
    accepted = audit.read(BUILD/"06-decode/ablation.json")
    prior = {r["games"][BASE]["wall"]:r["games"][BASE] for r in accepted["games"]}
    for r in results:
        g = r["games"][r["aliases"][BASE]]
        for a,b in zip(prior[g["wall"]]["turns"],g["turns"],strict=True):
            require(all(a[k]==b[k] for k in ("ok","frame","source","reported","status")),
                    "V22A drift "+str(g["seed"]))
    require(not matrix[BASE]["reject"],str(matrix[BASE]["reject"]))
    require(matrix[V21]["vision"] == audit.read(ROOT/"build/v21/new/scored-summary.json")
            ["regular"]["candidate"]["vision"], "V21 metrics")
    # A switch must pass on its own, retain all previously qualified views and
    # add strict comparisons. With equal outcomes retain fewer interventions.
    def good(n):
        return not matrix[n]["reject"] and matrix[n]["all"]["auto_ok"] > matrix[BASE]["all"]["auto_ok"]
    eligible = [n for n in ARMS if good(n) and all(good("+"+letter) for letter in n[1:])]
    selected = max([BASE,*eligible],key=lambda n: (matrix[n]["all"]["auto_ok"],-len(ARMS[n])))
    chosen = matrix[selected]
    matrix["v22_candidate"] = chosen
    games = [branch(r,selected)["games"][selected] for r in results]
    validate(ref,games)
    faults = d.faults()
    require(faults["total"] == 18 and not faults["false_correction"], "control regression")
    faults.pop("pairs")
    groups = chosen["groups"]
    a = groups["A_regular"]
    ready = (a["auto_ok"]>=32 and a["helped_games"]>=3 and a["drop_best_game_delta"]>=2
             and any(groups[c+"_regular"]["delta_vs_v21"]>0 for c in "BC")
             and chosen["fixed_regular"]["next_turn_recovered"]>0 and not chosen["reject"])
    cases = {(r["seed"],r["frame"]):r.get("case")
             for r in audit.read(BUILD/"04-hand/draw_audit.json")["turns"]}
    remaining, rounds, cuts = Counter(), [], []
    for a0,g,r in zip(ref,games,results,strict=True):
        turns = []
        for old,t in zip(a0["turns"],g["turns"],strict=True):
            item = {k:t[k] for k in ("frame","source","reported","ok","status","blocked","segment")}
            item["v21"] = old["ok"]
            if t["ok"]:
                item["input"] = t["view_sha256"]
            if g["cohort"]=="A" and g["group"]=="regular" and not t["ok"]:
                item["reason"] = d.explanation(t,cases.get((g["seed"],t["frame"])))
                remaining[item["reason"]] += 1
            turns.append(item)
        cuts.extend(dict(seed=g["seed"], **c[selected]) for c in r["prefix"] if selected in c)
        rounds.append(dict(seed=g["seed"], group=g["cohort"]+"_"+g["group"], rule=g["rule"],
                   batch=g["batch"], viewer=g["viewer"], wall=g["wall"],clip=g["clip"],
                   video=g["input_sha256"],tracks=g["observations"]["tracks_sha256"],
                   turns=turns, corrections=g["corrections"],receipts={n:v["receipt"] for n,v in r["games"].items()},
                   aliases=r["aliases"], timing=r["timing"], interventions=r["detail"]))
    perception = audit.read(BUILD/"07-perception/perception_ablation.json")
    capture = audit.read(BUILD/"08-capture/capture_report.json")
    light = capture["resources"]["arms"]["light_15"]
    side = dict(decision=audit.read(BUILD/"03-decision/sensitivity.json")["regime_a"]["summary"],
                formed={k:v["formed"] for k,v in perception["arms"].items()},
                action=perception["action_calls"],action_validation=perception["action"]["5000"]["validation"],
                outside={w["key"]:w["projection"]["30"]["nearest_edge_px"] for w in capture["windows"]
                         if w["class"]=="C-out-of-frame"},
                cache_MB=light["cache"]["MB"],conservative_MB=light["conservative"]["MB"])
    summary = dict(scope="development 5 fps", selected=selected, switches=ARMS[selected],
                   render_recommended=ready, independent_test=None, device_test=None,
                   v21=matrix[V21],v22_candidate=chosen, fixed_unstable=unstable, faults=faults,
                   prefixes=cuts,remaining=remaining,side=side,rounds=rounds,
                   A_regular=breakdown([g for g in games if g["cohort"]=="A" and g["group"]=="regular"]))
    report = dict(implementation=manifest, workers=workers,elapsed_s=elapsed,width=4, fps=5,
                  selected=selected,arms=ARMS,results=matrix,
                  prefix_checks=[dict(seed=g["seed"],checks=r["prefix"])
                       for g,r in zip(games,results) if r["prefix"]])
    return report,summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    start = time.monotonic()
    manifest = versions()
    ref = audit.load_baseline(verify_inputs=True)
    frozen = audit.read(BUILD/"01-baseline/baseline.json")["by_wall"]
    for g in ref:
        old = frozen[g["wall"]]
        require(old["observations"]==g["observations"] and
                old["deadlines"]==[t["frame"] for t in g["turns"]], "baseline mismatch")
    walls = exclusion(ref)
    results,fixed = play_all(ref,args.workers)
    require(versions()==manifest,"implementation changed during trial")
    matrix,summary = archive(ref,results,fixed,manifest,args.workers,time.monotonic()-start)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,obj in (("ablation",matrix),("summary",summary),("excluded-walls",walls)):
        (args.out/(name+".json")).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,
                                           separators=(",",":"))+"\n")
    print(summary["selected"],summary["v22_candidate"]["all"],"excluded",walls["count"])


if __name__=="__main__":
    main()

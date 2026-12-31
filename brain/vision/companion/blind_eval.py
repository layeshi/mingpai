"""C5. Freeze once, seal every pixel-derived response, then open the physical labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import cv2

from . import eval_runner as c4, manifest, metrics, vision_v24 as v
from .engine import CompanionEngine, smooth_offline

ROOT = manifest.ROOT
CACHE = c4.C4.parent / "c5-blind"
OUT = ROOT / "brain/evidence/vision-companion-v1"
DEV = c4.C4 / "summary.json"
OLD = OUT.parent / "vision-v23/holdout/scored-summary.json"
MODELS = c4.V24 | c4.V23
GROUPS = ("all", "regular", "stress", "rounds", "repeat")
LIMITS = dict(legal_playable_coverage=.85, illegal_play_rate=0, conditional_optimal_rate=.88,
              unconditional_optimal_rate=.78, conditional_zero_shanten_rate=.95,
              call_recall=.80, call_fp_rate=.03, peak_rss_mb=4096)
sha = c4._sha
require = manifest._require


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def receipts():
    files = [*Path(__file__).parent.glob("*.py"), v.regions.WEIGHTS, metrics.lesson.BINARY,
             *MODELS.values(), *(p.with_suffix(".meta.json") for p in MODELS.values())]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def freeze():
    files = receipts()
    m = manifest.load_manifest(include_blind_paths=True)
    games = m["BLIND_CS"]
    walls = {g["wall"] for g in games}
    require(len(walls) == len(games) == 10 and all(g["rule"] == "cs-v1" for g in games)
            and Counter(g["group"] for g in games) == dict(rounds=4, repeat=4, stress=2), "split")
    pools = {k: m[k] for k in ("pool_walls", "v07_train")}
    for name, path in MODELS.items():
        meta = json.loads(path.with_suffix(".meta.json").read_bytes())
        for key in ("train_walls", "calibration_walls"):
            pools[name + "." + key] = meta[key]
    proof = {k: dict(count=len(set(p)), overlap=sorted(walls.intersection(p)),
                     sha256=hashlib.sha256(canonical(sorted(p))).hexdigest()) for k, p in pools.items()}
    require(not any(p["overlap"] for p in proof.values()), "wall overlap")
    stamp = dict(sha256=files, BLIND_CS=games, disjoint=proof, dev_sha256=sha(DEV),
                 video_sha256={g["clip"]: sha(Path(g["video_path"])) for g in games})
    save(CACHE / "freeze.json", stamp)
    return stamp


def worker(video, stop):
    start = time.perf_counter()
    cv2.setNumThreads(2)
    with c4._network_audit(c4.FULL) as loads:
        engine = CompanionEngine(strip=True, action=True, soft=True)
        faces = v.FacesV24Net(MODELS["faces_v24"])
        finder = v.FinderV24Net(MODELS["finder_v24"], faces, fast_single_pass=True, hand_zoom=False)
        for f, image, row in v.raw_video_stream(video, finder, faces, engine=engine, stop=stop):
            require(engine.vision.reader is finder, "unexpected reader")
            engine.step(f, image, row)
        live = time.perf_counter() - start
        offline = smooth_offline(engine) if stop is None else []
    n = len(engine.trace)
    elapsed = time.perf_counter() - start
    runtime = dict(frames=n, pid=os.getpid(), elapsed_s=elapsed, live_s=live, offline_s=elapsed-live,
                   ms_per_frame=1000*elapsed/n, peak_rss_mb=c4._rss(), onnx_loads=[p.name for p in loads],
                   child_peak_rss_mb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss /
                   (2**20 if sys.platform == "darwin" else 1024))
    if stop is not None:
        return c4._bytes(engine, engine.last), runtime
    print(Path(video).parent.name, n, "frames", round(elapsed, 2), "s", flush=True)
    return dict(live_turns=[engine.trace[i]["live"] for i in range(n)], offline_turns=offline,
                live_calls=engine.live_calls, autonomous_turns=engine.autonomous_turns,
                heals=engine.hand.heals, runtime=runtime)


def unseal():
    data = (CACHE / "predictions.json.gz").read_bytes()
    digest = (CACHE / "predictions.sha256").read_text().strip()
    require(hashlib.sha256(data).hexdigest() == digest, "prediction digest mismatch")
    return json.loads(gzip.decompress(data)), digest


def predict(stamp, workers):
    games = sorted(stamp["BLIND_CS"], key=lambda g: -Path(g["video_path"]).stat().st_size)
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
        jobs = [pool.submit(worker, g["video_path"], None) for g in games]
        results = {g["clip"]: j.result() for g, j in zip(games, jobs)}
    path = CACHE / "predictions.json.gz"
    path.write_bytes(gzip.compress(canonical(results), mtime=0))
    (CACHE / "predictions.sha256").write_text(sha(path) + "\n")
    require(receipts() == stamp["sha256"], "frozen inputs changed")


def truth(game, pred):
    """C1 reconstruction with blind deadlines and one physical read, including trigger frames."""
    folder = Path(game["video_path"]).parent
    data = json.loads((folder / "events.json").read_bytes())
    cfg, video, events = data["config"], data["video"], data["events"]
    viewer, n = cfg["seat"], video["frames"]
    require(cfg["rule"] == "cs" and cfg.get("version", "cs-v1") == "cs-v1" and video["format"][2] == 5
            and n == len(pred["live_turns"]) == len(pred["offline_turns"]), "wrong rule/fps/length")
    deadlines = [t["frame"] for t in manifest.v23_trials.trials.decisions(events, viewer, 5)]
    landing = {i: math.ceil(e["end"]*5) for i, e in enumerate(events)
               if e["action"] == "PLAY" and e["seat"] != viewer}
    wanted = set(deadlines) | set(landing.values())
    actions = [events[i-1] for i, e in enumerate(events) if e["action"] == "PLAY" and e["seat"] == viewer]
    windows = [(math.ceil(a["time"]*5), math.ceil(a["end"]*5)) for a in actions]
    samples = wanted | {a["start_frame"] for a in pred["autonomous_turns"]}
    visibility = {}
    for (lo, _), f in zip(windows, deadlines, strict=True):
        samples.update(range(lo, f+1))

    def observe(line):
        frame = json.loads(line)
        visibility[frame["frame"]] = frame["tiles"]
        return frame

    # Observe the unchanged decoded rows before _labels discards visibility fields.
    with patch.object(metrics, "json", SimpleNamespace(loads=observe)):
        labels = metrics._labels(folder / "frames.jsonl", samples, n)
    turns, opps, played, packs = [], [], [], [[] for _ in range(4)]
    remaining, locked = 54, False
    for i, e in enumerate(events):
        s, op = e["seat"], e["action"]
        if op == "DRAW":
            remaining -= 1
        elif op in metrics.KONG or op in ("CHI", "PENG"):
            packs[s].append(list(e["tiles"]))
            locked |= op == "OPEN" and s == viewer
        elif op == "UPGRADE":
            later = next((f for f in sorted(wanted) if f >= math.ceil(e["end"]*5)), None)
            if later is not None:
                group, = (p for p in packs[s] if len(p) == 3 and all(labels[later][k][2] == e["code"] for k in p))
                group.extend(e["tiles"])
        if op != "PLAY":
            continue
        key, = e["tiles"]
        tile = e["code"]
        if s == viewer:
            j = len(turns)
            f, a = deadlines[j], actions[j]
            require(labels[f][key] == (viewer, "hand", tile), "missing physical discard")
            view = metrics._physical_view(labels[f], viewer, packs, played)
            skip = any(len(p) == 4 for p in view["melds"][0])
            targets = [t for k in range(windows[j][0], f+1) for t in visibility[k]
                       if (t["id"] in a["tiles"] if a["action"] == "DRAW" else
                           t["zone"] == "hand" and t["seat"] == viewer)]
            inside, visible = (max((t[field] for t in targets), default=0) for field in ("in_frame", "visible"))
            turns.append(dict(deadline_frame=f, gt_view=view, played_tile=tile, previous_action=a["action"],
                              previous_code=a.get("code"), b10_applicable=not skip,
                              gt_b10=None if skip else metrics.lesson.compare(view),
                              b10_skip_reason="self_kong_lock" if skip else None,
                              peak_in_frame=inside, peak_visible=visible,
                              visibility="out of FOV" if not inside else "occluded" if not visible else "visible",
                              hidden_at_deadline=[t["code"] for t in visibility[f] if t["seat"] == viewer
                                                  and t["zone"] == "hand" and not t["visible"]]))
        played.append(key)
        if s == viewer:
            continue
        f, seat = landing[i], (s-viewer) % 4
        require(labels[f][key] == (s, "river", tile), "missing physical landing")
        view = metrics._physical_view(labels[f], viewer, packs, played)
        hand, melds = view["hand"], view["melds"][0]
        calls = metrics.legal_calls(hand, melds, seat, tile, remaining, locked=locked)
        actual, end = metrics._response(events, i, viewer), math.ceil(events[i+1]["time"]*5)-1
        require(len(hand)+3*len(melds) == 13 and end >= f and (not actual or actual in calls), "call window")
        opps.append(dict(event_index=i, from_seat=seat, tile=tile, landing_frame=f, window_end_frame=end,
                         gt_viewer_hand=hand, gt_viewer_melds=melds, wall_remaining=remaining,
                         legal_calls=sorted(calls), actual_viewer_action=actual))
    gt = dict(clip=game["clip"], group="stress" if game["group"] == "stress" else "regular",
              cohort=game["group"], turns=turns, call_opportunities=opps)
    auto = c4._autonomous(SimpleNamespace(**pred), gt, windows)
    for a in auto:
        hand = sorted(c for s, z, c in labels[a["start_frame"]].values() if s == viewer and z == "hand")
        a.update(physical_hand=hand, in_hand_at_onset=a["discard"] in hand)
    return gt, auto


def score(game, pred):
    gt, auto = truth(game, pred)
    frames = [t["deadline_frame"] for t in gt["turns"]]
    sampled = {k: [pred[k][f] for f in frames] for k in ("live_turns", "offline_turns")}
    result = metrics.score_game(gt, dict(sampled, live_calls=pred["live_calls"]))
    base = dict(clip=game["clip"], group=gt["group"], batch=gt["cohort"])
    last = -1
    for i, (row, t) in enumerate(zip(result["turns"], gt["turns"])):
        f = frames[i]
        row.update(base, **{k: val for k, val in t.items() if k != "gt_b10"}, **sampled["live_turns"][i],
                   healed=any(last < h <= f for h in pred["heals"]),
                   offline=dict(result["offline"][i], **sampled["offline_turns"][i]))
        last = f
    for row, opp in zip(result["calls"], gt["call_opportunities"]):
        row.update(base, **opp)
    return dict(score=result, autonomous=auto)


def checks(games, turns, predictions, workers):
    chosen = []
    for key in ("CHI", "PENG", "healed", "DRAW", None, None):
        rest = [t for t in turns if t not in chosen]
        if not rest:
            break
        chosen.append(min(rest, key=lambda t: (not (t["healed"] if key == "healed" else
                          key is None or t["previous_action"] == key),
                          any(x["clip"] == t["clip"] for x in chosen), t["deadline_frame"])))
    paths = {g["clip"]: g["video_path"] for g in games}
    proofs = []
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
        jobs = [pool.submit(worker, paths[t["clip"]], t["deadline_frame"]) for t in chosen]
        for t, job in zip(chosen, jobs):
            f, p = t["deadline_frame"], predictions[t["clip"]]
            expected = canonical([p["live_turns"][:f+1], [a for a in p["live_calls"] if a["frame"] <= f]])
            actual, runtime = job.result()
            proofs.append(dict(clip=t["clip"], frame=f, action=t["previous_action"], healed=t["healed"],
                               identical=actual == expected, sha256=hashlib.sha256(actual).hexdigest(),
                               expected_sha256=hashlib.sha256(expected).hexdigest(), **runtime))
    return proofs


def gates(values):
    out = {}
    for key, limit in LIMITS.items():
        value = values[key]
        op = "==" if limit == 0 else "<=" if key in ("call_fp_rate", "peak_rss_mb") else ">="
        passed = value == limit if op == "==" else value <= limit if op == "<=" else value >= limit
        out[key] = dict(value=value, comparison=op, threshold=limit, passed=passed)
    return out


def table(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: canonical(x).decode() if isinstance(x, (dict, list)) else x for k, x in row.items()})


def report(s, dev, turns, calls):
    r, a, proofs = s["runtime"], s["autonomous_turns"], s["prefix_checks"]
    lines = ["# Companion v1 · 长沙 cs-v1 一次性盲测", "",
             f"**{'通过' if s['passed'] else '未通过'}** · 10 盘合成录像。全量实时成绩判定门槛，离线复盘单列。",
             "5 fps 原片，Finder/Faces V24、Strip/Action V23、Regions 与 B10。逐帧决策、提醒、自主触发和双向平滑结果全部封存并验签后才读真值。",
             "", "## 实时陪打与离线复盘", "",
             "|数据|组|盘|合法/手|非法/建议|条件最优|全量最优|不退向听|进张损失|鸣牌命中|误报|实时整局面|错误持续手数|离线手牌|离线整局面|离线最优|",
             "|---|---|" + "---:|"*14]
    for name, scores in (("DEV_CS", dev["arms"][c4.FULL]), ("BLIND_CS", s["BLIND_CS"])):
        for k in GROUPS[:3] if name == "DEV_CS" else GROUPS:
            m = scores[k]
            lines.append(f"|{name}|{k}|{m['games']}|{m['legal_plays']}/{m['total_turns']}|{m['illegal_plays']}/{m['playable_turns']}|"
                         f"{m['conditional_optimal_rate']:.2%}|{m['unconditional_optimal_rate']:.2%}|{m['conditional_zero_shanten_rate']:.2%}|"
                         f"{m['mean_ukeire_loss']:.2f}|{m['call_hits']}/{m['positive_opps']}|{m['call_fp_on_negative']}/{m['negative_opps']}|"
                         f"{m['board_exact_rate']:.2%}|{m['mean_persistence_turns']:.2f}|{m['offline_hand_exact_rate']:.2%}|"
                         f"{m['offline_board_exact_rate']:.2%}|{m['offline_b10_optimal_rate']:.2%}|")
    lines += ["", "条件分母为可比且已建议的手数，全量分母为 B10 可比手数。常规包含 rounds 与 repeat。", "",
              "## 全部盲测门槛", "", "|指标|实测|门槛|结论|", "|---|---:|---:|---|"]
    for k, g in s["gates"].items():
        fmt = ".2f" if k == "peak_rss_mb" else ".2%"
        lines.append(f"|{k}|{g['value']:{fmt}}|{g['comparison']} {g['threshold']:{fmt}}|{'PASS' if g['passed'] else 'FAIL'}|")
    lines += ["", "## 同片历史对照", "", "旧版为严格教学合格手，陪打为截止时合法建议和 B10 最优，判据不同。", "",
              "|长沙|V21|V22|V23|陪打合法|陪打最优|", "|---|---:|---:|---:|---:|---:|"]
    for k, refs in s["strict_history"].items():
        m = s["BLIND_CS"][k]
        lines.append(f"|{k}|" + "".join(f"{x['auto_ok']}/{x['turns']}|" for x in refs.values())
                     + f"{m['legal_plays']}/{m['total_turns']}|{m['optimal_matches']}/{m['b10_applicable_turns']}|")
    m = s["BLIND_CS"]["all"]
    lines += ["", "## 逐手偏差与实时提醒", "",
              "详见 [逐手表](turns.csv) 和 [对手弃牌表](calls.csv)。从动作开始至截止，摸牌按实体 ID 检查可见性，吃碰按手牌集合检查。可见不代表可辨认。",
              f"实时局面偏差 {m['board_errors']} 手，请求补看 {m['glimpse_requests']} 手。"]
    for t in turns:
        if not t["board_exact"] or t["causes"] or not t["offline"]["board_exact"]:
            lines.append(f"- {t['clip']} f{t['deadline_frame']} {t['previous_action']} · {t['discard']} / 最优 {t['best']}，"
                         f"{t['causes'] or '局面偏差'}，{t['reason']}，{t['visibility']}，截止不可见 {t['hidden_at_deadline']}。")
    lines += ["", f"提醒精确集合命中 {m['call_exact_hits']}/{m['positive_opps']}，窗外或未配对 {m['spurious_calls']} 次，"
              f"平均延迟 {m['mean_call_latency_frames']} 帧。误报率按无机会弃牌计算。"]
    for c in calls:
        if c["fp"] or (c["legal_calls"] and not c["exact"]):
            lines.append(f"- {c['clip']} f{c['landing_frame']} {c['tile']} 合法 {c['legal_calls']}，提醒 {c['alerts']}。")
    lines += ["", f"自主触发 {a['triggers']} 次，精确率 {a['precision']:.2%}，召回 {a['recall']:.2%}，平均提前 {a['mean_lead_frames']:.2f} 帧，"
              f"触发当帧不在手 {a['absent_at_onset']}/{a['checked_at_onset']}。", "", "## 因果与资源", "",
              f"原片从 0 至截止帧的全部实时决策和提醒逐字节相同 {sum(x['identical'] for x in proofs)}/6。双侧 SHA-256 见 summary.json。",
              f"六进程，每盘独立进程，OpenCV 双线程。{r['frames']} 帧，预测封存墙钟 {r['elapsed_s']:.2f} 秒，"
              f"进程累计实时 {r['live_ms_per_frame']:.2f} ms/帧，含离线 {r['ms_per_frame']:.2f} ms/帧。"
              f"峰值 RSS {r['peak_rss_mb']:.2f} MiB，子进程峰值 {r['child_peak_rss_mb']:.2f} MiB。未另跑单进程全片。",
              "", "## 冻结收据", "", "源码、模型与元数据、视频、Regions、B10 及各训练和校准墙零交集见 [清单](freeze.json)。",
              "开发集原件见 [C4](dev-summary.json)。命令 `.venv/bin/python -B -m brain.vision.companion.blind_eval --workers 6`，本批已执行一次。",
              "", *[f"- {k} `{h}`" for k, h in s["receipts"].items()]]
    return "\n".join(lines) + "\n"


def main(workers):
    require(not OUT.exists(), "archive exists")
    CACHE.mkdir()
    stamp = freeze()
    games = stamp["BLIND_CS"]
    print("Frozen. Predicting", len(games), "clips.", flush=True)
    start = time.perf_counter()
    predict(stamp, workers)
    elapsed = time.perf_counter()-start
    predictions, digest = unseal()
    print("Verified seal", digest, flush=True)
    results = [score(g, predictions[g["clip"]]) for g in games]
    rows = [x["score"] for x in results]
    turns, calls = ([t for row in rows for t in row[k]] for k in ("turns", "calls"))
    proofs = checks(games, turns, predictions, workers)
    runtime = {k: p["runtime"] for k, p in predictions.items()}
    frames = sum(x["frames"] for x in runtime.values())
    peaks = list(runtime.values()) + proofs
    resources = dict(workers=workers, frames=frames, elapsed_s=elapsed, by_clip=runtime,
                     live_ms_per_frame=1000*sum(x["live_s"] for x in runtime.values())/frames,
                     ms_per_frame=1000*sum(x["elapsed_s"] for x in runtime.values())/frames,
                     peak_rss_mb=max(x["peak_rss_mb"] for x in peaks),
                     child_peak_rss_mb=max(x["child_peak_rss_mb"] for x in peaks))
    old, dev = json.loads(OLD.read_bytes()), DEV.read_bytes()
    scores, history = {}, {}
    for k in GROUPS:
        subset = [x for x in rows if k in ("all", x["group"], x["cohort"])]
        scores[k] = metrics._summary(subset)
        history[k] = {arm: {field: sum(old["by_clip"][x["clip"]][arm][field] for x in subset)
                            for field in ("auto_ok", "turns")} for arm in ("v21", "v22", "v23")}
    verdict = gates(scores["all"] | resources)
    passed = all(g["passed"] for g in verdict.values()) and sum(p["identical"] for p in proofs) == 6
    require(receipts() == stamp["sha256"] and hashlib.sha256(dev).hexdigest() == stamp["dev_sha256"], "drift")
    OUT.mkdir()
    (OUT / "freeze.json").write_bytes((CACHE / "freeze.json").read_bytes())
    (OUT / "dev-summary.json").write_bytes(dev)
    table(OUT / "turns.csv", turns)
    table(OUT / "calls.csv", calls)
    hashes = {f.name: sha(f) for f in sorted(OUT.iterdir())}
    summary = dict(BLIND_CS=scores, gates=verdict, passed=passed, strict_history=history, runtime=resources,
                   config=json.loads(dev)["config"], opencv=cv2.__version__, prefix_checks=proofs,
                   autonomous_turns=c4.autonomous_turn_metrics(results),
                   triggers={x["score"]["clip"]: x["autonomous"] for x in results},
                   spurious={x["clip"]: x["spurious_alerts"] for x in rows},
                   receipts={**hashes, "predictions.json.gz": digest, "scored-summary.json": sha(OLD)})
    save(OUT / "summary.json", summary)
    (OUT / "README.md").write_text(report(summary, json.loads(dev), turns, calls))
    print(json.dumps(verdict), "PASS" if passed else "FAIL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    main(parser.parse_args().workers)

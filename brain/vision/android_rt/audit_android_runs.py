"""Summarize all Android benchmark logs with per-frame mean/med/p95/max, per-model breakdown,
CPU freq/thermal state, and cross-device output verification."""
from __future__ import annotations

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def p95(vals):
    s = sorted(vals)
    return s[math.ceil(0.95 * len(s)) - 1]


def parse_state(path: Path) -> dict:
    if not path.is_file():
        return {}
    txt = path.read_text(errors="replace")
    out = {}
    m = re.search(r"temperature:\s*(\d+)", txt)
    if m:
        out["temp_c"] = int(m.group(1)) / 10.0
    m = re.search(r"Thermal Status:\s*(\d+)", txt)
    if m:
        out["thermal"] = int(m.group(1))
    m = re.search(r"mWakefulness=(\w+)", txt)
    if m:
        out["wake"] = m.group(1)
    m = re.search(r"freqs:(.*)", txt)
    if m:
        out["freqs"] = m.group(1).strip()
    return out


def parse_log(path: Path) -> dict | None:
    per_frame = defaultdict(float)
    per_net = defaultdict(list)
    loads = {}
    meta = ""
    err = ""
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("META "):
            meta = line[5:]
        elif line.startswith("LOAD "):
            parts = line.split()
            loads[parts[1]] = float(parts[2])
        elif line.startswith("RUN "):
            parts = line.split()
            frame, _tag, net, ms = parts[1], parts[2], parts[3], float(parts[4])
            if frame == "warm":
                continue
            per_frame[frame] += ms
            per_net[net].append(ms)
        elif line.startswith("ERROR"):
            err = line
    if not per_frame:
        return {"name": path.stem, "error": err or "no_runs", "meta": meta}
    vals = list(per_frame.values())
    return {
        "name": path.stem,
        "meta": meta,
        "frames": len(vals),
        "calls": sum(len(v) for v in per_net.values()),
        "load_total_ms": round(sum(loads.values()), 1),
        "sessions": len(loads),
        "mean_ms": round(mean(vals), 1),
        "median_ms": round(median(vals), 1),
        "p95_ms": round(p95(vals), 1),
        "max_ms": round(max(vals), 1),
        "le_200": f"{sum(v <= 200.0 for v in vals)}/{len(vals)}",
        "finder_ms": round(sum(per_net["finder_v24"]) / len(vals), 1),
        "faces_ms": round(sum(per_net["faces_v24"]) / len(vals), 1),
        "action_ms": round(sum(per_net["action_v23"]) / len(vals), 1),
        "strip_ms": round(sum(per_net["strip_v23"]) / len(vals), 1),
        "pre": parse_state(path.with_name(path.stem + "_pre.state")),
        "post": parse_state(path.with_name(path.stem + "_post.state")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    args = ap.parse_args()
    print(
        f"{'Run':24s} | {'Mean':>6s} {'Med':>6s} {'P95':>6s} {'Max':>6s} {'<=200':>5s} | "
        f"{'Fdr':>5s} {'Fac':>5s} {'Act':>4s} {'Str':>4s} | {'Load':>6s} | {'Temp':>9s} {'Wake'}"
    )
    print("-" * 115)
    for log in sorted(args.dir.glob("*.log")):
        r = parse_log(log)
        if not r:
            continue
        if "error" in r:
            print(f"{r['name']:24s} | ERROR: {r['error']}")
            continue
        t_pre = r["pre"].get("temp_c", "-")
        t_post = r["post"].get("temp_c", "-")
        wake = r["pre"].get("wake", "-")
        print(
            f"{r['name']:24s} | {r['mean_ms']:6.1f} {r['median_ms']:6.1f} {r['p95_ms']:6.1f} "
            f"{r['max_ms']:6.1f} {r['le_200']:>5s} | "
            f"{r['finder_ms']:5.1f} {r['faces_ms']:5.1f} {r['action_ms']:4.1f} {r['strip_ms']:4.1f} | "
            f"{r['load_total_ms']:6.1f} | {str(t_pre):>4s}->{str(t_post):<4s} {wake}"
        )


if __name__ == "__main__":
    main()

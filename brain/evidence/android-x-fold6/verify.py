"""Recompute archived timing and deadline tables with the Python standard library."""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def decisions():
    rows = read("cs2.csv")
    keys = {(int(r["seed"]), int(r["step"])) for r in rows}
    check(len(keys) == len(rows) == 431, "CS2 request count")
    check({seed for seed, step in keys} == set(range(9300, 9332)), "CS2 seeds")
    for kind in ("apk", "test"):
        times = [int(r[f"{kind}{i}_ns"]) / 1e6 for i in range(1, 5) for r in rows]
        check(min(times) > 0 and max(times) < 500, "invalid time or deadline miss")
        print(f"{kind} n={len(times)} median={median(times):.2f} "
              f"p95={p95(times):.2f} max={max(times):.2f} ms")


def vision():
    rows = read("vision.csv")
    samples = {r["sample"]: (r["clip"], int(r["frame"])) for r in rows}
    check(len(samples) == len(rows) == 149, "vision calls")
    expected = {"d8910610ff0e409d": 228, "48a90a8627a544e7": 130}
    check(set(samples.values()) == {(c, i) for c, start in expected.items()
                                    for i in range(start, start + 20)}, "vision frames")
    check(Counter(r["net"] for r in rows) ==
          {"finder_v24": 43, "faces_v24": 49, "action_v23": 40, "strip_v23": 17},
          "model counts")
    for column in ("mac_ms", "ort2_ms", "xnn4_fixed_ms"):
        frames = defaultdict(float)
        models = defaultdict(float)
        for r in rows:
            ms = float(r[column])
            check(math.isfinite(ms) and ms > 0, "invalid timing")
            frames[samples[r["sample"]]] += ms
            models[r["net"]] += ms
        times = list(frames.values())
        print(f"{column} mean={mean(times):.1f} median={median(times):.1f} "
              f"p95={p95(times):.1f} max={max(times):.1f} <=200={sum(t<=200 for t in times)}/40")
        print(" ".join(f"{name}={ms/sum(times):.1%}" for name, ms in models.items()))
    short = read("threads.csv")
    check(len({r["sample"] for r in short}) == len(short) == 23, "short calls")
    check(len({samples[r["sample"]] for r in short}) == 6, "short frames")
    for i in (1, 2, 4):
        print(f"ORT {i} threads, 6 frames: {sum(float(r[f'ort{i}_ms']) for r in short)/6:.1f} ms")
    # The last pass above is the fixed-shape four-thread run.
    for clip, start in expected.items():
        ready = 0
        for i in range(start, start + 20):
            ready = max(ready, 200 * i) + frames[clip, i]
        print(f"{clip} final frame latency={(ready - 200 * (start + 19))/1000:.2f} s")
    return frames


def windows(frames):
    groups = defaultdict(list)
    overlaps = []
    rows = read("windows.csv")
    check(len({(r["clip"], r["event"]) for r in rows}) == len(rows) == 210, "window count")
    for r in rows:
        key = r["group"], r["kind"]
        if not r["frame"]:
            check(not r["available_ms"] and key == ("dev", "play"), "missing trigger")
            groups[key].append(None)
            continue
        frame = int(r["frame"])
        available = float(r["deadline_ms"]) - frame * 200
        check(abs(available - float(r["available_ms"])) < 0.001, "window alignment")
        groups[key].append(available)
        if (r["clip"], frame) in frames:
            ms = frames[r["clip"], frame]
            overlaps.append((r["clip"], frame))
            print(f'{r["clip"]} f{frame} remaining={available:.2f} ms '
                  f'models={ms:.2f} ms spare={available-ms:.2f} ms')
    check(len(overlaps) == 3, "trigger overlap")
    for group, n in (("dev", 36), ("regression", 10)):
        check(len({r["clip"] for r in rows if r["group"] == group}) == n, "clip count")
        for kind in ("play", "call"):
            times = groups[group, kind]
            observed = [t for t in times if t is not None]
            print(f"{group} {kind} {len(observed)}/{len(times)} median={median(observed):.1f} ms")
    for kind in ("play", "call"):
        times = groups["dev", kind] + groups["regression", kind]
        for delay in (200, 300, 400, 500, 600, 890):
            count = sum(t is not None and t > delay for t in times)
            print(f"{kind} >{delay} ms: {count}/{len(times)}")


if __name__ == "__main__":
    decisions()
    windows(vision())

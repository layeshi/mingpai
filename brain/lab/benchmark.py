"""Summarize the recorded process workload, without certifying hardware."""

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

folder = Path(sys.argv[1])
groups = defaultdict(list)
rss = []
end = 0
with (folder / "device.csv").open() as f:
    for row in csv.reader(f):
        if len(row) != 5 or not row[0].isdigit():
            raise ValueError(row)
        t, kind, us, status, kb = row
        groups[kind].append((int(t), int(us), status))
        rss.append(int(kb))
        end = max(end, int(t) + int(us) / 1000)


def stats(rows):
    times = sorted(us for _, us, status in rows if status == "ok")
    return {
        "requests": len(rows),
        "status": dict(Counter(row[2] for row in rows)),
        "p95_us": times[math.ceil(len(times) * 0.95) - 1] if times else None,
        "max_us": max((r[1] for r in rows), default=None),
    }


device = (folder / "device.txt").read_text()
levels = list(map(int, re.findall(r"level: (\d+)", device)))
report = {
    "scope": "JNI replay only",
    "duration_ms": end,
    "peak_sampled_rss_kib": max(rss),
    "battery_levels": levels,
    "count": len(rss),
    "groups": {},
}
for k, rows in groups.items():
    result = stats(rows)
    if end >= 1200000:
        cold = stats([r for r in rows if r[0] < 600000])
        hot = stats([r for r in rows if r[0] >= end - 600000])
        result.update(first10=cold, last10=hot)
        if hot["p95_us"] and cold["p95_us"]:
            result["growth"] = hot["p95_us"] / cold["p95_us"] - 1
    report["groups"][k] = result
(folder / "benchmark.json").write_text(json.dumps(report, indent=2))
print(report["count"], "JNI requests")

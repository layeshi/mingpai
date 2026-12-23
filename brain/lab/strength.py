"""Fixed, independent desktop replication for the three attack-v1 candidates."""
import gzip
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "arena"))
from stats import estimate

STARTS = {"mcr": 710000, "cs": 720000, "sc": 740000}
COUNT = 1024


def summarize(raw, first, count, mixed=False):
    rows = [list(map(int, line.split())) for line in raw.splitlines()]
    if any(len(r) != 9 for r in rows) or [r[:2] for r in rows] != [
        [seed, s] for seed in range(first, first + count) for s in range(4)
    ]:
        raise ValueError("missing or duplicate seat")
    deltas = []
    for i in range(0, len(rows), 4):
        group = rows[i:i + 4]
        if not mixed and sum(r[2] for r in group):
            raise ValueError("baseline scores")
        deltas.append(fmean(r[3] - r[2] for r in group))
    return dict(
        estimate(deltas),
        walls=len(deltas),
        up=sum(x > 0 for x in deltas),
        down=sum(x < 0 for x in deltas),
        net=[fmean(r[i] for r in rows) for i in (2, 3)],
        win=[fmean(r[i] for r in rows) for i in (4, 5)],
        deal_in=[fmean(r[i] for r in rows) for i in (6, 7)],
        max_us=max(r[8] for r in rows),
        games_over_limit=sum(r[8] >= 500000 for r in rows),
    )


def main(binary, out, model=None):
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    starts, count = ({"mcr": 760000}, 256) if model else (STARTS, COUNT)
    defense = str(model) == "--defense"
    if defense:
        starts, count = dict(mcr=810000, cs=820000, sc=830000), COUNT
    manifest = dict(starts=starts, count=count, workers=6, seconds_limit=600,
                    binary=sha256(binary.read_bytes()).hexdigest(),
                    source=sha256((ROOT / "src/attack.cpp").read_bytes()).hexdigest())
    if defense:
        manifest.update(candidate="B11", reference="B10")
    elif model:
        manifest["model"] = sha256(model.read_bytes()).hexdigest()
    (out / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n")
    results = {}
    with ThreadPoolExecutor(6) as pool:
        for rule, first in starts.items():
            size = 8 if model and not defense else 32

            def batch(seed):
                remaining = start + manifest["seconds_limit"] - time.monotonic()
                if remaining <= 0 or (out / "stop").exists():
                    raise RuntimeError("stopped")
                cmd = [binary, rule, str(seed), str(size)]
                if model:
                    cmd.append(model)
                return subprocess.check_output(cmd, timeout=remaining)

            raw = b"".join(pool.map(batch, range(first, first + count, size)))
            results[rule] = summarize(raw, first, count, mixed=bool(model))
            (out / (rule + ".tsv.gz")).write_bytes(gzip.compress(raw, mtime=0))
            print(rule, results[rule], flush=True)
    results["elapsed_s"] = round(time.monotonic() - start, 2)
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

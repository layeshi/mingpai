"""Freeze, score, or independently recheck the first cs-v2 benchmark."""

import argparse
import datetime
import gzip
import json
import subprocess
from pathlib import Path

import numpy as np
from develop import HERE, TRIALS, header
from evaluate import (
    BASELINES,
    COLUMNS,
    EVIDENCE,
    ROOT,
    digest,
    load,
    policy,
    save,
    score,
)

GROUPS = {
    "base": [211000000, 50000],
    "mixed": [211100000, 4096],
    "strong": [211200000, 4096],
}
NAMES = [*BASELINES, "CS2"]
METRICS = COLUMNS[2:7]
SEED = 17321
REPEATS = 2000


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dependencies(build):
    files = set(HERE.glob("*.py"))
    files.update(
        [
            ROOT / "CMakeLists.txt",
            ROOT / "lab/cs_v2/collect.cpp",
            ROOT / "lab/actor/critic.py",
            ROOT / "lab/actor/fit_actor.py",
            ROOT / "lab/tune_b15.py",
            ROOT / "lab/train_regional.py",
            ROOT / "lab/train_balance.py",
            ROOT / "lab/train_value.py",
        ]
    )
    for target in ("mingju_core", "mingju_b15", "mingju_cs_v2", "regional_score"):
        for dep in (build / "CMakeFiles" / f"{target}.dir").rglob("*.o.d"):
            for line in dep.read_text().splitlines():
                path = Path(line.strip().removesuffix("\\").strip())
                if path.is_relative_to(ROOT) and path.is_file():
                    files.add(path)
    require(
        {
            HERE / "csGold.inc",
            HERE / "selected.inc",
            ROOT / "src/changsha.cpp",
            ROOT / "lab/regional_score.cpp",
        }
        <= files,
        "incomplete compiler dependencies",
    )
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def selected():
    plan = read(EVIDENCE / "selection.json")
    trial = TRIALS[plan["trial"]]
    require(
        plan["policy"] == "CS2"
        and plan["rule"] == "cs-v2"
        and plan["weights"] == trial
        and trial[0] > 0
        and plan["plan"] == digest(EVIDENCE / "plan.md")
        and plan["model"] == digest(HERE / "csGold.inc")
        and plan["parameters"] == digest(HERE / "selected.inc")
        and (HERE / "selected.inc").read_text() == header(trial),
        "selection",
    )
    return " ".join(map(str, trial)).encode()


def freeze(build, folder):
    weights = selected()
    scorer = build / "regional_score"
    folder.mkdir(parents=True)
    lock = {
        "rule": "cs-v2",
        "policy": "CS2",
        "selection": digest(EVIDENCE / "selection.json"),
        "seed": SEED,
        "repeats": REPEATS,
        "groups": GROUPS,
        "versions": NAMES,
        "columns": COLUMNS,
        "binary": digest(scorer),
        "sources": dependencies(build),
        "numpy": np.__version__,
        "created": datetime.datetime.now().astimezone().isoformat(),
    }
    save(folder / "freeze.json", lock)
    # Rebuild and retest the named policy against its grouped development
    # record before the first independent game.
    comparison = read(EVIDENCE / "confirm/comparison.json")
    chosen = read(EVIDENCE / "selection.json")["index"]
    path = EVIDENCE / f"confirm/cs-candidate-{chosen}.tsv.gz"
    require(comparison["tables"][path.name] == digest(path), "development archive")
    start = comparison["first"]
    expected = load(gzip.decompress(path.read_bytes()), start, comparison["count"])
    for name, data in [("balance", weights), ("CS2", b"")]:
        raw = subprocess.check_output(
            [scorer, "cs-v2", str(start), "32", name, "base"], input=data
        )
        require(
            np.array_equal(load(raw, start, 32)[:, :-2], expected[:128, :-2]),
            "frozen policy drift",
        )
    for name, (first, count) in GROUPS.items():
        require(lock["binary"] == digest(scorer), "changed scorer")
        score(scorer, folder / name, first, count, name, NAMES)
    require(lock["sources"] == dependencies(build), "source drift")


def interval(a):
    return np.percentile(a, [2.5, 97.5], axis=0).T.tolist()


def summarize(folder, name, lock, replay):
    group = folder / name
    meta = read(group / "freeze.json")
    scores = read(group / "scores.json")["results"]
    first, count = GROUPS[name]
    require(
        meta["binary"] == lock["binary"]
        and meta["columns"] == COLUMNS
        and meta["rule"] == "cs-v2"
        and meta["seats"] == 4
        and meta["lineup"] == name
        and [meta["first"], meta["count"]] == [first, count]
        and meta["plan"] == digest(EVIDENCE / "plan.md")
        and list(meta["models"]) == NAMES
        and list(scores) == NAMES,
        name,
    )
    by_wall, details = [], {}
    for version in NAMES:
        mode, weights = policy(version)
        path = group / (version + ".tsv.gz")
        info = scores[version]
        require(
            digest(path) == info["sha256"]
            and meta["models"][version] == [mode, weights.decode().split()],
            str(path),
        )
        raw = gzip.decompress(path.read_bytes())
        a = load(raw, first, count)
        require(
            info["mean"] == dict(zip(COLUMNS[2:12], a[:, 2:12].mean(0).tolist()))
            and info["peak_us"] == a[:, -2:].max(0).tolist(),
            "invalid summary",
        )
        if replay:
            prefix = subprocess.check_output(
                [replay, "cs-v2", str(first), "8", mode, name],
                input=weights,
                timeout=90,
            )
            require(
                np.array_equal(load(prefix, first, 8)[:, :-2], a[:32, :-2]),
                "replay " + version,
            )
        x = a[:, 2:7].reshape(count, 4, -1)
        by_wall.append(x.mean(1))
        details[version] = {
            "games": len(a),
            "totals": x.sum((0, 1)).tolist(),
            "by_seat": x.mean(0).tolist(),
            "peak_us": info["peak_us"],
        }
    table = np.stack(by_wall, axis=1)
    avg = table.mean(axis=0)
    # Draw each wall with all seats and all models together.
    rng = np.random.default_rng(SEED)
    samples = np.empty((REPEATS, len(NAMES), len(METRICS)))
    for i in range(0, REPEATS, 20):
        idx = rng.integers(count, size=(20, count))
        counts = np.stack([np.bincount(row, minlength=count) for row in idx])
        samples[i : i + 20] = (counts @ table.reshape(count, -1)).reshape(
            20, len(NAMES), -1
        ) / count
    for i, v in enumerate(NAMES):
        details[v].update(mean=avg[i].tolist(), ci95=interval(samples[:, i]))
    comparisons = {}
    for i, v in enumerate(BASELINES):
        diff = samples[:, -1] - samples[:, i]
        comparisons[v] = {
            "delta": (avg[-1] - avg[i]).tolist(),
            "ci95": interval(diff),
            "net_delta_by_seat": (
                np.array(details["CS2"]["by_seat"])[:, 0]
                - np.array(details[v]["by_seat"])[:, 0]
            ).tolist(),
        }
        if samples[:, i, 0].min() > 0:
            comparisons[v].update(
                relative=float(avg[-1, 0] / avg[i, 0] - 1),
                relative_ci95=interval(samples[:, -1, 0] / samples[:, i, 0] - 1),
            )
    return {
        "walls": count,
        "metrics": METRICS,
        "policies": details,
        "cs2_minus": comparisons,
    }


def audit(folder, replay=None):
    lock = read(folder / "freeze.json")
    selected()
    require(
        lock["groups"] == GROUPS
        and lock["rule"] == "cs-v2"
        and lock["versions"] == NAMES
        and lock["columns"] == COLUMNS
        and lock["policy"] == "CS2"
        and lock["repeats"] == REPEATS
        and lock["seed"] == SEED
        and lock["selection"] == digest(EVIDENCE / "selection.json"),
        "invalid freeze",
    )
    for path, h in lock["sources"].items():
        require(digest(ROOT / path) == h, f"source changed: {path}")
    info = {"freeze": digest(folder / "freeze.json")}
    for name in GROUPS:
        info[name] = summarize(folder, name, lock, replay)
        print(
            name,
            "CS2",
            info[name]["policies"]["CS2"]["mean"],
            "minus B14",
            info[name]["cs2_minus"]["B14"]["delta"],
            flush=True,
        )
    path = folder / "summary.json"
    if path.exists():
        require(read(path) == info, "published summary differs")
    else:
        save(path, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--out", type=Path, default=EVIDENCE / "validation")
    args = parser.parse_args()
    if args.run:
        freeze(args.build, args.out)
    audit(args.out, args.build / "regional_score")

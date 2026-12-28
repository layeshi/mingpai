"""Read archived score tables and replay a fixed prefix without training or tuning."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from train_regional import COLUMNS, ROOT, digest, parse

EVIDENCE = ROOT / "evidence/b15"


def read(path):
    return json.loads(path.read_text())


def parameters(name, expected):
    path = EVIDENCE / "retained" / (name + ".txt")
    values = [int(v) for v in path.read_text().split()]
    if len(values) != 24 or values != expected:
        raise ValueError(f"configuration mismatch: {name}")
    return path.read_bytes()


def audit(path, record, first, count):
    if digest(path) != record["sha256"]:
        raise ValueError(f"archive digest: {path}")
    with gzip.open(path) as stream:
        arr = np.loadtxt(stream, dtype=np.int64)
    if arr.shape != (4 * count, len(COLUMNS)) or len(arr) != record["games"]:
        raise ValueError(f"row count: {path}")
    if not np.array_equal(arr[:, 0], np.repeat(np.arange(first, first + count), 4)):
        raise ValueError(f"wall order: {path}")
    if not np.array_equal(arr[:, 1], np.tile(np.arange(4), count)):
        raise ValueError(f"seat order: {path}")
    if arr[:, -2:].min() < 0 or arr[:, -2:].max() >= 500000:
        raise ValueError(f"timing: {path}")
    for key, total in record["totals"].items():
        if arr[:, COLUMNS.index(key)].sum() != total:
            raise ValueError(f"payment mismatch: {path} {key}")
    return arr[:64, :-2]


def replay(exe, rule, first, lineup, expected, weights=None):
    mode = "balance" if weights else "B15"
    raw = subprocess.check_output(
        [exe, "cs-v1" if rule == "cs" else rule, str(first), "16", mode, lineup], input=weights, timeout=60
    )
    if not np.array_equal(np.asarray(parse(raw, first, 16))[:, :-2], expected):
        raise ValueError(f"replay mismatch: {rule} {lineup} {mode}")


def verify(exe):
    sc = EVIDENCE / "sc-validation-03"
    frozen = read(sc / "freeze.json")
    summary = read(sc / "summary.json")
    if digest(sc / "freeze.json") != summary["freeze_sha256"] or not (
        len(summary["gates"]) == 6 and all(summary["gates"].values())
    ):
        raise ValueError("Sichuan acceptance")
    weights = parameters("sc-b15", frozen["weights"])
    for lineup, first, count in frozen["groups"]:
        for policy in ("B13", "B14", "balance"):
            expected = audit(
                sc / f"sc-{lineup}-{policy}.tsv.gz",
                summary[lineup][policy],
                first,
                count,
            )
            if policy == "balance":
                replay(exe, "sc", first, lineup, expected)
                replay(exe, "sc", first, lineup, expected, weights)
    cs = EVIDENCE / "stage-retry-test"
    lock_path = EVIDENCE / "stage-retry-lock.json"
    lock = read(lock_path)
    report = read(cs / "seat-audit.json")
    if digest(lock_path) != report["lock"] or not report["development_only"]:
        raise ValueError("Changsha development lock")
    for i, key in enumerate(("762", "794", "B13", "B14")):
        name = f"cs-candidate-{i}" if i < 2 else f"reference/cs-base-{key}"
        expected = audit(
            cs / (name + ".tsv.gz"),
            report["records"][key]["stats"],
            lock["first"],
            lock["count"],
        )
        if i < 2:
            weights = parameters(
                "cs-" + key, lock["target"] if i == 0 else lock["items"][i]
            )
            replay(exe, "cs", lock["first"], "base", expected, weights)
    print("Verified 13 archived tables and 8 fixed 64-game replays.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())

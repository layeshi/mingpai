"""Run a chain of local self-play rounds, keeping the network and sampler of each round frozen."""

import gzip
import json
import shutil
import sys
from pathlib import Path
from time import monotonic

from improve import improve
from rollout import check, collect, digest, read_rollout, save


def archive(folder, dest, name, paired=False):
    dest.mkdir(parents=True)
    for fname in ("plan.json", "rollout.json", "samples.json", "update.json"):
        shutil.copy(folder / fname, dest / fname)
        assert digest(folder / fname) == digest(dest / fname)
    raw = (folder / (name + ".json")).read_bytes()
    model = dest / (name + ".json.gz")
    model.write_bytes(gzip.compress(raw, mtime=0))
    if gzip.decompress(model.read_bytes()) != raw:
        raise ValueError("model archive")
    manifest = json.loads((dest / "samples.json").read_text())["hashes"]
    plan = json.loads((dest / "plan.json").read_text())
    groups = {}
    paths = []
    for i, (filename, h) in enumerate(sorted(manifest.items())):
        p = folder / filename
        seed = plan["first"] + 250 * i
        if p.is_symlink() or filename != f"{seed}.raw" or digest(p) != h:
            raise ValueError(filename)
        paths.append(p)
        if i < len(manifest) - 8:
            continue
        a, begin = read_rollout(p, seed, 250, paired)
        seen = set()
        for row in a[begin]:
            key = int(row[224])
            if key in seen:
                continue
            seen.add(key)
            group = int(row[226])
            stats = groups.setdefault(group, [0] * 6)
            for j, x in enumerate(
                (1, row[236], row[238], row[239], row[240], row[241])
            ):
                stats[j] += int(x)
    if len(paths) != plan["count"] // 250 or len(groups) != 3:
        raise ValueError("missing groups")
    save(
        dest / "audit.json",
        {
            "temporary_files_verified": len(paths),
            "model": digest(model),
            "held_games_with_decisions": groups,
            "columns": ["games", "net", "win", "high", "deal_in", "cost_before_birds"],
        },
    )
    # This round's training scratch is reproducible from the archived sampler plan and frozen weights.
    for p in paths:
        p.unlink()


def run(binary):
    root = Path("build/b15")
    start = monotonic()
    source = root / "actor-rl/csActorRL.json"
    for i in range(2, 9):
        check(root, start)
        folder = root / f"actor-rl{i}"
        name = f"csActorRL{i}"
        archive_dir = Path("brain/evidence/b15/actor-iterations") / str(i)
        if archive_dir.exists() or folder.exists():
            raise FileExistsError(folder)
        print("round", i, "parent", digest(source), flush=True)
        collect(binary, folder, source, 149000000 + 100000 * (i - 1), 32000)
        check(root, start)
        improve(folder, name, 10520 + i)
        archive(folder, archive_dir, name)
        source = folder / (name + ".json")
        print("completed", i, digest(source), monotonic() - start, flush=True)


def run_paired(binary):
    root = Path("build/b15")
    start = monotonic()
    source = root / "actor-pair1/csActorPair1.json"
    for i in range(2, 5):
        check(root, start)
        folder = root / f"actor-pair{i}"
        name = f"csActorPair{i}"
        directory = Path("brain/evidence/b15/actor-paired") / str(i)
        if directory.exists() or folder.exists():
            raise FileExistsError(folder)
        print("round", i, "parent", digest(source), flush=True)
        collect(
            binary, folder, source, 150000000 + 100000 * (i - 1), 24000, paired=True
        )
        check(root, start)
        improve(folder, name, 31500 + i)
        archive(folder, directory, name, paired=True)
        source = folder / (name + ".json")
        print("completed", i, digest(source), monotonic() - start, flush=True)


if __name__ == "__main__":
    (run_paired if "--paired" in sys.argv else run)(Path(sys.argv[1]))

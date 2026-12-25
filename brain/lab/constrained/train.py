"""Six complete self-play updates with bounded adaptive reward coefficients."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "actor"))
from improve import improve
from rollout import check, collect, digest, np, read_rollout, save

ROOT = Path("build/b15")
BIN = ROOT / "constrained-bin"
OUT = Path("brain/evidence/b15/constrained")
SOURCE = ROOT / "actor-rl8/csActorRL8.json"
TARGET = np.array([0.35, 0.10, 0.105])
INITIAL = np.array([1.5, 2.8, 4.2])


def feedback(metrics, price, previous):
    gap = (TARGET - metrics) * np.array([1, 1, -1])
    smooth = 0.5 * gap + 0.5 * previous
    next_price = np.clip(price + smooth * [80, 150, 100], [0.5, 1, 2], [9, 18, 14])
    return next_price, smooth


def compress(path, expected):
    # Only newly generated simulator shards are compacted. Check both the
    # original digest and the recovered bytes before releasing a scratch file.
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected
    tmp = path.with_suffix(".raw.gz")
    with tmp.open("xb") as f:
        f.write(gzip.compress(data, compresslevel=1, mtime=0))
    assert gzip.decompress(tmp.read_bytes()) == data and digest(path) == expected
    path.unlink()
    return digest(tmp)


def archive(folder, dest, name, first, started, paired=False):
    meta = json.loads((folder / "samples.json").read_text())
    files = sorted(meta["hashes"].items())
    assert len(files) == 64
    compressed = {}
    rows = []
    for i, (filename, h) in enumerate(files):
        check(folder, started)
        seed = first + 250 * i
        p = folder / filename
        assert p.name == f"{seed}.raw" and not p.is_symlink()
        a, _ = read_rollout(p, seed, 250, paired)
        if i < 56:
            games, ix = np.unique(a[:, 224], return_index=True)
            assert np.all(games.astype(int) + 149000000 < first + 14000)
            rows.append(a[ix][:, [226, 236, 237, 238, 239, 240, 241, 242, 243]])
        del a
        compressed[filename + ".gz"] = compress(p, h)
    train = np.concatenate(rows).astype("d")
    main = train[train[:, 0] == 0, 1:]
    assert len(main) > 4000
    dest.mkdir()
    for f in ["plan.json", "rollout.json", "samples.json", "update.json"]:
        shutil.copyfile(folder / f, dest / f)
        assert digest(folder / f) == digest(dest / f)
    model = folder / (name + ".json")
    raw = model.read_bytes()
    frozen = dest / (name + ".json.gz")
    frozen.write_bytes(gzip.compress(raw, mtime=0))
    assert gzip.decompress(frozen.read_bytes()) == raw
    return {
        "training_games_with_decisions": len(train),
        "main_games": len(main),
        "columns": [
            "net",
            "plain",
            "win",
            "high",
            "deal",
            "cost_plain",
            "self",
            "big_self",
        ],
        "main": main.mean(0).tolist(),
        "compressed": compressed,
        "model": digest(model),
        "frozen": digest(frozen),
        "held_walls": 2000,
    }


def run():
    start = monotonic()
    check(ROOT, start)
    assert digest(BIN / "a.raw") == digest(BIN / "b.raw")
    probe, groups = read_rollout(BIN / "a.raw", 156000000, 128)
    assert SOURCE.read_bytes() == gzip.decompress(
        Path("brain/evidence/b15/actor-iterations/8/csActorRL8.json.gz").read_bytes()
    )
    OUT.mkdir()
    source = SOURCE
    price = INITIAL.copy()
    previous = np.zeros(3)
    policy_hash = digest(source)
    save(
        OUT / "plan.json",
        {
            "source": policy_hash,
            "probe": digest(BIN / "a.raw"),
            "choices": len(probe),
            "positions": len(groups),
            "first": 156050000,
            "step": 100000,
            "count": 16000,
            "held": 2000,
            "rounds": 6,
            "budget": 3600,
            "binary": digest(BIN / "play"),
            "normalization": digest(ROOT / "actor-il/normalization.json"),
            "target": TARGET.tolist(),
            "initial": price.tolist(),
            "smoothing": 0.5,
        },
    )
    for j in range(1, 7):
        check(ROOT, start)
        assert digest(source) == policy_hash
        folder = ROOT / f"constrained-r{j}"
        assert not folder.exists()
        first = 156050000 + (j - 1) * 100000
        name = f"csAdaptive{j}"
        utility = [0.3, 1.05, price[0], price[1], -price[2], -0.45, 0.0, 1.0]
        print(
            "round",
            j,
            first,
            np.round(price, 4),
            "elapsed",
            round(monotonic() - start, 1),
            flush=True,
        )
        collect(BIN / "play", folder, source, first, 16000)
        check(folder, start)
        improve(folder, name, 121505 + j, utility=utility)
        check(folder, start)
        doc = archive(folder, OUT / str(j), name, first, start)
        metrics = np.asarray(doc["main"])[[2, 3, 4]]
        price, previous = feedback(metrics, price, previous)
        history = json.loads((folder / "update.json").read_text())["history"]
        doc.update(
            {
                "round": j,
                "source": policy_hash,
                "utility": utility,
                "next_price": price.tolist(),
                "smoothed_error": previous.tolist(),
                "elapsed": monotonic() - start,
            }
        )
        save(OUT / str(j) / "audit.json", doc)
        print(
            "verified",
            j,
            doc["main_games"],
            np.round(metrics, 5),
            "elapsed",
            round(monotonic() - start, 1),
            flush=True,
        )
        if any(not 0 <= max(v["held"]["divergence"], 0.0) <= 0.05 for v in history):
            raise RuntimeError("held policy drift")
        source = folder / (name + ".json")
        assert json.loads(source.read_text())["source"] == policy_hash
        policy_hash = doc["model"]
    check(ROOT, start)
    save(
        OUT / "complete.json",
        {"rounds": 6, "final": policy_hash, "seconds": monotonic() - start},
    )


if __name__ == "__main__":
    run()

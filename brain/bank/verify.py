"""Batch acceptance. Only aggregate counts leave the verifier for sealed exercises."""

from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from check_corpus import check

T = [s + str(n) for s in "wpb" for n in range(1, 10)] + list("ESWNRGH")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def request(item):
    d = item["input"]
    known = Counter(d["hand"] + d.get("visible", []))
    offer = d.get("offered")
    if offer:
        known[offer] += 1
    require(set(known) <= set(T) and max(known.values()) <= 4, "tile count")
    pool = Counter(d["unseen"]) if "unseen" in d else {t: 4 - known[t] for t in T}
    require(all(0 <= pool[t] <= 4 - known[t] for t in T), "pool")
    h = Counter(d["hand"])
    args = [
        item["category"],
        T.index(offer) if offer else -1,
        int(d.get("fromLeft", False)),
        "wpb".find(d.get("missing", "-")),
        *[h[t] for t in T],
        *[pool[t] for t in T],
    ]
    return " ".join(map(str, args)) + "\n"


def losses(answer, values, scale):
    require(answer["denominator"] == scale, "incorrect unit")
    top = max(values.values())
    require(sorted(answer["best"]) == sorted(t for t, x in values.items() if x == top), "best")
    require(answer["loss"] == {t: top - v for t, v in values.items()}, "regret")


def audit(item, values):
    cat, d, a = item["category"], item["input"], item["answer"]
    if cat == "rules":
        require(a == {"win": bool(values["win"])}, "win")
    elif cat == "efficiency":
        require(
            a["shanten"] == values.pop("shanten")
            and a["outs"] == values
            and a["total"] == sum(values.values()),
            "draws",
        )
    elif cat == "defense":
        v = dict.fromkeys(d["hand"], 0)
        weight = 0
        for tiles, (w, c) in d["ranges"].items():
            weight += w
            for t in tiles.split():
                v[t] -= w * c
        losses(a, v, weight)
    elif cat == "push_fold":
        losses(a["before"], {t: x * 6 for t, x in values.items()}, 122)
        for t in values:
            values[t] = values[t] * 30 - (122 * d["costFifths"] if t in d["threat"] else 0)
        losses(a["after"], values, 610)
    elif cat == "observation":
        ids = {}
        known = Counter(d["hand"])
        for i, s, t in d["events"]:
            if i in ids:
                if ids[i] != (s, t):
                    action = "conflict"
                    break
                continue
            if i != len(ids) + 1:
                action = "gap"
                break
            if t == "?":
                action = "unknown"
                break
            ids[i] = (s, t)
            known[t] += 1
            if known[t] > 4:
                action = "fifth"
                break
        else:
            action = "deduplicate" if len(ids) < len(d["events"]) else "accept"
        ok = action in ("deduplicate", "accept")
        require(
            a
            == dict(
                action=action,
                confirm=not ok,
                new=len(ids) if ok else None,
                unseen=4 - known[ids[1][1]] if ok else None,
            ),
            "event",
        )
    else:
        scale = {
            "high_value": 94,
            "claims": 122 - len(d.get("visible", [])),
            "endgame": 40,
            "discard": 122,
        }
        losses(a, values, scale[cat])


def verify(root, binary, vault=None):
    summary = json.loads((root / "summary.json").read_text())
    targets = json.loads((ROOT / "fixtures/corpus.json").read_text())
    metadata = []
    families = set()
    histogram = Counter()
    total = 0
    for cat, size in targets["categories"].items():
        for split, expected in (
            ("development", size * 6 // 10),
            ("validation", size // 5),
            ("sealed", size // 5),
        ):
            if split == "sealed" and vault is None:
                continue
            key = f"{split}/{cat}.jsonl.gz"
            raw = (
                (vault if split == "sealed" else root / split) / (cat + ".jsonl.gz")
            ).read_bytes()
            require(sha256(raw).hexdigest() == summary["files"][key], "hash")
            items = [json.loads(line) for line in gzip.decompress(raw).splitlines()]
            require(len(items) == expected == summary["counts"][cat][split], "batch count")
            for n, item in enumerate(items):
                require(
                    item["id"] == f"{cat}-{split}-{n:05}"
                    and item["split"] == split
                    and item["category"] == cat
                    and item["file"] == key
                    and item["error"] == 0,
                    "metadata",
                )
                hand = item["input"]["hand"]
                fam = sha256(json.dumps(hand, separators=(",", ":")).encode()).hexdigest()
                require(
                    hand == sorted(hand, key=T.index)
                    and fam == item["family"]
                    and fam not in families,
                    "duplicate",
                )
                families.add(fam)
                metadata.append({k: v for k, v in item.items() if k not in ("input", "answer")})
                if cat == "efficiency":
                    histogram[item["answer"]["shanten"]] += 1
            requests = [request(item) for item in items]
            lines = [""] * len(items)
            if cat not in ("observation", "defense"):
                lines = subprocess.run(
                    [binary],
                    input="".join(requests),
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=True,
                ).stdout.splitlines()
            require(len(lines) == len(items), "missing row")
            for n, (item, line) in enumerate(zip(items, lines)):
                values = {
                    k.replace("_", " "): int(v) for k, v in (x.split("=") for x in line.split())
                }
                try:
                    audit(item, values)
                except ValueError as e:
                    raise ValueError(f"{key} #{n}: {e}") from None
            total += len(items)
            print(key, len(items), flush=True)
    check(dict(targets, samples=targets["samples"] + metadata))
    require(total == (65000 if vault else 52000) and summary["total"] == 65000, "total")
    print(json.dumps(dict(verified=total, uniqueHands=len(families), shanten=histogram)))


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))

"""Compare two simple discard choices on every validation exercise, no sealed data."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import sys

from score import ROOT, score


def decide(hand):
    request = "basic-v1 1 1 1 0 discard -\nhand " + " ".join(hand) + "\n"
    output = subprocess.run(
        [binary], input=request, text=True, capture_output=True, timeout=3, check=True
    ).stdout.split()
    if output[0] != "best":
        raise ValueError("expected discard")
    return output[1]


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve()
    with gzip.open(ROOT / "validation/discard.jsonl.gz") as f:
        cases = [(r["id"], r["input"]["hand"]) for r in map(json.loads, f)]
    with ThreadPoolExecutor(4) as pool:
        predictions = list(pool.map(decide, [h for _, h in cases]))
    results = {}
    for name, moves in [("firstSorted", [h[0] for _, h in cases]), ("basic-v1", predictions)]:
        results[name] = score(
            "discard",
            [json.dumps(dict(id=k, choice=a)) for (k, _), a in zip(cases, moves, strict=True)],
        )
    print(json.dumps(results, indent=2))

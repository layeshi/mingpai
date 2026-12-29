"""Process a sealed stream; never expose offline estimates to the causal book."""

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from v20 import V20, smooth
from v20_fusion import GroupReview
from v20_metrics import audit


def signature(items):
    return Counter((t["zone"], t["seat"], t["code"]) for t in items)


def compact(s):
    return {
        "frame": s["frame"],
        "t_ms": s["t_ms"],
        "segment": s["segment"],
        "offline": s["offline"],
        "items": s["items"],
        "registered": s["plane"].get("status"),
        "ambiguous": len(s["ambiguous"]),
        "branches": len(s["hypotheses"]),
    }


def replay(rows):
    engine = V20(beam_width=4)
    frames = []
    review = GroupReview()
    fusion = []
    for row in rows:
        snap = engine.step(row)
        frames.append(snap)
        proposal = review.step(row, snap)
        fusion.append(dict(frame=row["frame"], offline=False, **proposal))
    causal = [compact(s) for s in frames]
    status = audit(frames)
    after = smooth(frames)
    if [compact(s) for s in frames] != causal:
        raise ValueError("回写了因果快照")
    retrospective = audit(after, True)
    if not status["ok"] or not retrospective["ok"]:
        raise ValueError((status, retrospective))
    return {
        "causal": causal,
        "fusion": fusion,
        "offline": [compact(s) for s in after],
        "audit": status,
        "after": retrospective,
        "planes": dict(Counter(s["plane"]["status"] for s in frames)),
        "changed": sum(
            signature(x["items"]) != signature(y["items"])
            for x, y in zip(frames, after, strict=True)
        ),
    }


if __name__ == "__main__":
    with gzip.open(Path(sys.argv[1])) as src:
        result = replay(json.loads(l) for l in src)
    Path(sys.argv[2]).write_bytes(
        gzip.compress(
            json.dumps(result, allow_nan=False, separators=(",", ":")).encode(),
            compresslevel=3,
            mtime=0,
        )
    )

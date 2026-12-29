"""Opt-in profiles. Keep probabilistic and retrospective states out of policy inputs."""

import json
import zlib
from collections import Counter, deque

from resume_hand import ResumeHand, local_read
from v20_fusion import GroupReview
from v182 import Observer


def counts(s):
    return Counter((i["seat"], i["zone"], i["code"]) for i in s["items"])


def differences(x, y):
    return [
        {"seat": s, "zone": z, "code": c, "add": add}
        for diff, add in ((x - y, False), (y - x, True))
        for s, z, c in diff.elements()
    ]


def evidence_brief(s):
    candidates = s["hypotheses"]
    first = counts(candidates[0]) if candidates else Counter()
    return {
        "choices": [
            {
                "weight": h["probability"],
                "changes": differences(first, counts(h)),
                "count": len(h["items"]),
            }
            for h in candidates
        ],
        "registered": s["plane"].get("valid", False)
        and s["plane"].get("inlier_count", 0) >= 3,
        "branches": len(s["hypotheses"]),
        "ambiguous": len(s["ambiguous"]),
    }


def changes(causal):
    """Produce a separate, display-only comparison. Never send these items to the ledger."""
    from v20 import smooth

    original = [json.loads(zlib.decompress(x)) for x in causal]
    after = smooth(original)
    changed = 0
    examples = []
    for a, b in zip(original, after, strict=True):
        if (
            not b.get("offline")
            or b["frame"] != a["frame"]
            or b["segment"] != a["segment"]
        ):
            raise ValueError("离线复核输出错位")
        x, y = counts(a), counts(b)
        if x != y:
            changed += 1
            if len(examples) < 12:
                edits = differences(x, y)
                examples.append({"frame": a["frame"], "changes": edits})
    return {
        "offline": True,
        "frames": len(after),
        "first": original[0]["frame"],
        "last": original[-1]["frame"],
        "changed": changed,
        "examples": examples,
    }


class ReviewObserver(Observer):
    probabilistic = False

    def reset(self):
        super().reset()
        self.edge = ResumeHand()
        self.group_review = GroupReview()
        if self.probabilistic:
            from v20 import V20

            self.scorer = V20(beam_width=4)
            self.snapshots = deque(maxlen=300)

    def step(self, raw, image=None, reader=None):
        row = super().step(raw, image, reader)
        if image is not None and reader is not None:
            row = self.edge.step(row, lambda t: local_read(image, reader, t))
        snap = None
        if self.probabilistic:
            snap = self.scorer.step(row)
            if snap.get("reset"):
                self.snapshots.clear()
            if not row.get("duplicate"):
                self.snapshots.append(
                    zlib.compress(
                        json.dumps(
                            snap, allow_nan=False, separators=(",", ":")
                        ).encode(),
                        1,
                    )
                )
            row = dict(row, estimate=evidence_brief(snap))
        group = self.group_review.step(row, snap)
        evidence = group["warnings"] + group["proposals"]
        if evidence:
            m = row["memory"]
            return dict(row, memory=dict(m, turn=dict(m["turn"], review=evidence)))
        return row


class JointObserver(ReviewObserver):
    probabilistic = True

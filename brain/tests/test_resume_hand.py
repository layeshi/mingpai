import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision/tiles"))
from resume_hand import ResumeHand


def row(n, code="W3"):
    tiles = [
        {
            "id": i,
            "seat": 0,
            "zone": "hand",
            "surface": "face",
            "state": "clear" if i < 4 else "occluded",
            "quad": [[i * 30 + x, y] for x, y in [(0, 0), (28, 0), (28, 32), (0, 32)]],
            "confidence": 0.99,
            "zone_score": 0.99,
            "seat_score": 0.99,
            "code": (code if i == 0 else "B" + str(i)) if i < 4 else None,
        }
        for i in range(5)
    ]
    own = [dict(t, ms=n * 200, frame=n) for t in tiles[:4]]
    return {
        "frame": n,
        "t_ms": n * 200,
        "segment": 1,
        "tiles": tiles,
        "changes": [],
        "memory": {
            "turn": {"state": "observing"},
            "items": own,
            "packs": [{"seat": 0}] * 3,
            "updates": [],
        },
    }


class ResumeHandTests(unittest.TestCase):
    def test_needs_two_independent_reads_and_identical_prior(self):
        h = ResumeHand()
        a = row(0)
        b = copy.deepcopy(a)
        self.assertIs(h.step(a, lambda _: ("T2", 0.99)), a)
        self.assertEqual(a, b)
        before = row(1)
        result = h.step(before, lambda _: ("T2", 0.99))
        self.assertEqual(result["memory"]["turn"]["edgeHint"]["proposed"], "T2")
        self.assertEqual(result["memory"]["turn"]["state"], "observing")
        self.assertEqual(result["memory"]["items"], before["memory"]["items"])
        self.assertIsNone(
            h.step(row(2, "W8"), lambda _: ("T2", 0.99))["tiles"][-1]["code"]
        )
        self.assertNotEqual(
            h.step(row(3), lambda _: ("W2", 0.99))["memory"]["turn"]["state"], "ready"
        )

    def test_no_unseen_faces_or_concealed_draws(self):
        for bad in (
            "reset",
            "duplicate",
            "border",
            "back",
            "absent",
            "conflict",
            "gap",
            "change",
            "public",
            "stale",
            "over",
        ):
            a, b = row(0), row(1)
            h = ResumeHand()
            h.step(a, lambda _: ("T2", 0.99))
            if bad in ("reset", "duplicate"):
                b[bad] = True
            if bad == "border":
                b["tiles"][-1]["border"] = True
            if bad == "absent":
                b["tiles"].pop()
            if bad == "back":
                b["tiles"][-1]["surface"] = "back"
            if bad == "conflict":
                b["memory"]["conflict"] = True
            if bad == "gap":
                b["t_ms"] = 1001
            if bad == "change":
                b["changes"] = [{"kind": "discard"}]
            if bad == "public":
                b["memory"]["items"].append({"zone": "river", "code": "W1", "id": 4})
            if bad == "stale":
                b["memory"]["items"][0]["ms"] = -2500
            if bad == "over":
                b["memory"]["items"] += [
                    {"zone": "river", "code": "T2", "id": x + 6} for x in range(4)
                ]
            self.assertIs(h.step(b, lambda _: ("T2", 0.99)), b, bad)

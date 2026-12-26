"""A second camera-trained reader for small exposed tiles, with temporal corroboration."""

from collections import Counter, deque

from features import CODES, rectify
from meld_focus import shape
from melds import public_face
from predict import WEIGHTS, Reader


class Distant:
    def __init__(self):
        self.net = None
        self.reads = {}

    def predict(self, image, quads):
        if not quads:
            return []
        if self.net is None:
            self.net = Reader(faces=WEIGHTS / "distant.onnx")
        crops = []
        for q in quads:
            mid = q.mean(0)
            crops.extend(rectify(image, mid + (q - mid) * s) for s in (1.0, 0.9, 1.1))
        return self.net.classify(crops).reshape(len(quads), 3, -1).mean(1)

    def step(self, row, image):
        now = row["t_ms"]
        self.reads = {i: q for i, q in self.reads.items() if now - q[-1][0] <= 700}
        opened = Counter(
            t["seat"]
            for t in row["tiles"]
            if t["zone"] == "hand" and t["surface"] == "face"
        )
        targets = []
        quads = []
        for t in row["tiles"]:
            i = t["id"]
            if t.get("old_id") is not None:
                self.reads.pop(i, None)
                self.reads.pop(t["old_id"], None)
            if (
                not public_face(t)
                or t["seat"] == 0
                or opened[t["seat"]] >= 3
                or t["zone_score"] < 0.8
                or t["seat_score"] < 0.85
                or t["state"] == "occluded"
                or t.get("probe_match")
                or t.get("inferred_link")
            ):
                self.reads.pop(i, None)
                continue
            q, _, area = shape(t)
            if area <= 425:
                targets.append(t)
                quads.append(q)
        for t, probs in zip(targets, self.predict(image, quads), strict=True):
            k = int(probs.argmax())
            if k >= len(CODES) or probs[k] < 0.62:
                continue
            code = CODES[k]
            seq = self.reads.setdefault(t["id"], deque(maxlen=6))
            while seq and (now - seq[0][0] > 1200 or seq[0][1] != t["seat"]):
                seq.popleft()
            seq.append((now, t["seat"], code, float(probs[k]), row["frame"]))
            support = [r for r in seq if r[2] == code and r[3] >= 0.74]
            repeated = (
                len(support) >= 2
                and now - support[0][0] >= 90
                and len(support) > len(seq) / 2
                and max(x[3] for x in support) >= 0.85
            )
            old = t["code"]
            if old == code:
                continue
            if (not repeated and probs[k] < 0.95) or probs[k] < 0.74:
                continue
            if old:
                if not repeated or probs[k] < 0.83:
                    continue
                t["previous_code"] = old
                t.pop("consistent_reads", None)
                t.pop("zoom_repeat", None)
                t.pop("zoom_read", None)
            t.update(
                code=code,
                confidence=round(float(probs[k]), 5),
                distant_read=True,
                read_frames=[x[4] for x in support],
            )
            if repeated:
                t.update(multi_frame=True, consistent_reads=len(support))

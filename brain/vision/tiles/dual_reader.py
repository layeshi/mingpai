"""V07. Use the corrected detector for backs and the established face locator for glyph crops."""

from concurrent.futures import ThreadPoolExecutor

from features import CODES, rectify
from predict import WEIGHTS, Reader, intersection
from regions import Regions

MODELS = WEIGHTS / "v07"


class DualReader(Reader):
    def __init__(self, back_finder=MODELS / "finder.onnx"):
        super().__init__()
        self.back = Reader(finder=back_finder)
        # The two DNNs operate on the same immutable pixels with independent OpenCV state.
        self.worker = ThreadPoolExecutor(max_workers=1)

    def _fused(self, im):
        future = self.worker.submit(self._backs, im)
        faces = [r for r in super()._fused(im) if r[3] < 0.5]
        retained = future.result()
        yield from retained
        for item in faces:
            q, area, *_ = item
            # A solid back vetoes a spurious face even if the older model
            # strongly prefers reporting a name at this location.
            if not any(
                intersection(q, r[0]) > 0.50 * min(area, r[1]) for r in retained
            ):
                retained.append(item)
                yield item

    def read(self, im):
        tiles = super().read(im)
        small = [
            t
            for t in tiles
            if t["state"] == "small" and t["surface"] == "face" and not t["border"]
        ]
        if small:
            predictions = self.classify([rectify(im, t["quad"]) for t in small])
            for t, probs in zip(small, predictions, strict=True):
                k = int(probs.argmax())
                if k < len(CODES):
                    t["hint"] = [CODES[k], round(float(probs[k]), 5)]
        return tiles

    def _backs(self, im):
        return [r for r in self.back._fused(im) if r[3] >= 0.5]


def layout():
    return Regions(MODELS / "regions.npz")

"""Image measurements for V04 and V05. No inputs other than decoded images and timestamps."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from moving import Moving
from predict import Reader, frames
from regions import Regions


def thumbnail(im):
    h, w = im.shape[:2]
    return cv2.resize(
        im, (640, max(1, round(640 * h / w))), interpolation=cv2.INTER_AREA
    )


def camera(prev, now):
    """Estimate image motion from static inliers. Return None on cuts or weak evidence."""
    if prev is None or prev.shape != now.shape:
        return None
    a = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(now, cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(a, 300, 0.01, 9, blockSize=5)
    if pts is None or len(pts) < 10:
        return None

    def solve(x, y):
        if len(x) < 10:
            return None
        H, ok = cv2.findHomography(x, y, cv2.RANSAC, 2.8, maxIters=700)
        if H is None or ok.sum() < max(9, len(x) * 0.38):
            return None
        x = x[ok.ravel() > 0].reshape(-1, 2)
        if min(np.ptp(x, axis=0)) < 55:
            return None
        ref = np.float32([[[170, 110], [470, 110], [470, 280], [170, 280]]])
        warped = cv2.perspectiveTransform(ref, H)[0]
        if (
            not cv2.isContourConvex(warped)
            or not 0.42 < cv2.contourArea(warped, oriented=True) / 51000 < 2.5
        ):
            return None
        return H / H[2, 2]

    y, good, err = cv2.calcOpticalFlowPyrLK(
        a, b, pts, None, winSize=(17, 17), maxLevel=3
    )
    back, chk, _ = cv2.calcOpticalFlowPyrLK(b, a, y, None, winSize=(17, 17), maxLevel=3)
    mask = (
        (good[:, 0] > 0)
        & (chk[:, 0] > 0)
        & (err[:, 0] < 35)
        & (np.linalg.norm(pts - back, axis=2)[:, 0] < 1.4)
    )
    H = solve(pts[mask], y[mask])
    if H is not None and mask.sum() >= len(pts) * 0.34:
        return H
    # Larger turns may exceed the range of optical flow.
    detector = cv2.SIFT_create(nfeatures=600, contrastThreshold=0.025)
    ka, da = detector.detectAndCompute(a, None)
    kb, db = detector.detectAndCompute(b, None)
    if da is None or db is None or len(db) < 2:
        return H
    matches = [
        m
        for m, n in cv2.BFMatcher().knnMatch(da, db, k=2)
        if m.distance < 0.74 * n.distance
    ]
    h = solve(
        np.float32([ka[m.queryIdx].pt for m in matches]),
        np.float32([kb[m.trainIdx].pt for m in matches]),
    )
    return H if h is None else h


def observe(reader, layout, prev, im, ms, frame, grip):
    thumb = thumbnail(im)
    H = camera(prev, thumb)
    tiles = reader.read(im)
    size = list(im.shape[:2][::-1])
    for t, (p, point) in zip(tiles, layout.describe(tiles, size)):
        t["prob"] = p.astype(float).round(6).tolist()
        t["xy"] = point.astype(float).round(3).tolist()
    if prev is not None and H is not None:
        tiles = grip.combine(tiles, grip.candidates(im), 0.38)
    return thumb, {
        "frame": frame,
        "t_ms": ms,
        "size": size,
        "motion": H.tolist() if H is not None else None,
        "tiles": tiles,
    }


def observations(path, interval, reader, layout):
    prev = None
    grip = Moving()
    for i, t, im in frames(path, interval, 0):
        prev, row = observe(reader, layout, prev, im, t, i, grip)
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(4)
    reader = Reader()
    layout = Regions()
    a.out.mkdir(parents=True, exist_ok=True)
    for video in a.input:
        with (a.out / (video.parent.name + ".jsonl")).open("x") as f:
            for row in observations(video, 1, reader, layout):
                print(json.dumps(row, separators=(",", ":")), file=f)
        print(video.parent.name, row["frame"] + 1, flush=True)

"""Strict cross-device output verifier for Android benchmark runs (FP32, FP16, INT8, ROI)."""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/Users/mac/images/projects/AI-glass")
sys.path.insert(0, str(ROOT))
from brain.vision.companion import vision_v24 as v


def verify(manifest_path: Path, ref_dir: Path, out_dir: Path, *, relaxed_corner_px: float = 0.1):
    m = json.loads(manifest_path.read_bytes())
    th = json.loads((ROOT / "build/companion/weights/finder_v24.meta.json").read_bytes())["threshold"]
    stats = collections.defaultdict(list)
    files = sorted(out_dir.glob("*.raw"))
    if not files:
        raise RuntimeError(f"no .raw files in {out_dir}")

    for f in files:
        z = m["samples"][f.stem]
        net = z["net"]
        r = np.fromfile(f, np.float32)
        expected = np.load(ref_dir / f"{f.stem}.npz")
        ex = [expected[k] for k in z["names"]]
        if sum(x.size for x in ex) != len(r) or not np.isfinite(r).all():
            raise ValueError(f"size/finite mismatch in {f.name}")
        got = [x.reshape(y.shape) for x, y in zip(np.split(r, np.cumsum([x.size for x in ex])[:-1]), ex)]
        diff = max(float(np.max(np.abs(x - y))) for x, y in zip(got, ex))

        if net == "finder_v24":
            a = v.decode_proposals(ex[0][0], th, z["shape"][-1:-3:-1])
            b = v.decode_proposals(got[0][0], th, z["shape"][-1:-3:-1])
            same_strict = len(a) == len(b) and all(
                np.max(np.abs(x[0] - y[0])) < relaxed_corner_px and (x[2] < 0.5) == (y[2] < 0.5)
                for x, y in zip(a, b)
            )
            # Also compute IoU-matched recall and corner error
            used = set()
            matched_iou, max_c = 0, 0.0
            for qa, _, ba, _ in a:
                aa = cv2.contourArea(qa)
                best_j, best_iou = None, 0.0
                for j, (qb, _, bb, _) in enumerate(b):
                    if j in used or (ba < 0.5) != (bb < 0.5):
                        continue
                    inter = cv2.intersectConvexConvex(qa, qb)[0]
                    iou = inter / max(1e-6, aa + cv2.contourArea(qb) - inter)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_j is not None and best_iou >= 0.5:
                    used.add(best_j)
                    matched_iou += 1
                    qb = b[best_j][0]
                    dists = np.linalg.norm(qa[:, None] - qb, axis=-1)
                    err = min(dists[np.arange(4), (np.arange(4) + k) % 4].mean() for k in range(4))
                    max_c = max(max_c, err)
            stats[net].append((diff, int(same_strict), 1, matched_iou, len(a), len(b), max_c))
        elif net == "faces_v24":
            # Support both 4-rot batches (multiples of 4 when flag 'rotations'==4 or legacy) and 1-rot
            rots = z.get("rotations", 4)
            if rots == 4:
                truth = v.average_logits(ex[0], ex[0].shape[0] // 4).argmax(1)
                dev = v.average_logits(got[0], got[0].shape[0] // 4).argmax(1)
            else:
                truth = ex[0].argmax(1)
                dev = got[0].argmax(1)
            stats[net].append((diff, int(np.sum(truth == dev)), len(truth)))
        elif net == "action_v23":
            truth = [x.argmax() for x in ex[:4]] + [int(np.clip(np.rint(ex[4].item() * 8), 0, 8))]
            dev = [x.argmax() for x in got[:4]] + [int(np.clip(np.rint(got[4].item() * 8), 0, 8))]
            stats[net].append((diff, int(np.sum(np.array(truth) == np.array(dev))), len(truth)))
        else:
            truth = [ex[0].argmax(), *ex[1].reshape(4, -1).argmax(1)]
            dev = [got[0].argmax(), *got[1].reshape(4, -1).argmax(1)]
            stats[net].append((diff, int(np.sum(np.array(truth) == np.array(dev))), len(truth)))

    for net, vals in stats.items():
        if net == "finder_v24":
            print(
                f"{net:12s}: calls={len(vals):3d} max_abs={max(x[0] for x in vals):.5f} "
                f"strict_match={sum(x[1] for x in vals)}/{len(vals)} "
                f"iou_match={sum(x[3] for x in vals)}/{sum(x[4] for x in vals)} "
                f"pred_tot={sum(x[5] for x in vals)} max_corner={max(x[6] for x in vals):.3f}px"
            )
        else:
            print(
                f"{net:12s}: calls={len(vals):3d} max_abs={max(x[0] for x in vals):.5f} "
                f"matched={sum(x[1] for x in vals)}/{sum(x[2] for x in vals)}"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "build/phone-cs2.a4lIzz/vision/manifest.json")
    ap.add_argument("--ref-dir", type=Path, default=ROOT / "build/phone-cs2.a4lIzz/vision")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--corner-tol", type=float, default=0.1)
    args = ap.parse_args()
    verify(args.manifest, args.ref_dir, args.out_dir, relaxed_corner_px=args.corner_tol)


if __name__ == "__main__":
    main()

"""Verify all saved Android backend outputs and print a unified latency + parity summary."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path("/Users/mac/images/projects/AI-glass")
sys.path.insert(0, str(ROOT / "build/antigravity-vision/repo"))
sys.path.insert(0, str(ROOT))

from brain.vision.android_rt.audit_android_runs import parse_log
from brain.vision.android_rt.verify_android_outputs import verify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--manifest", type=Path, default=ROOT / "build/phone-cs2.a4lIzz/vision/manifest.json")
    ap.add_argument("--ref-dir", type=Path, default=ROOT / "build/phone-cs2.a4lIzz/vision")
    args = ap.parse_args()

    print("=== LATENCY SUMMARY ===")
    for log in sorted(args.dir.glob("*.log")):
        r = parse_log(log)
        if not r:
            continue
        if "error" in r:
            print(f"{r['name']:24s} | ERROR: {r['error']}")
            continue
        print(
            f"{r['name']:24s} | mean={r['mean_ms']:6.1f} med={r['median_ms']:6.1f} "
            f"p95={r['p95_ms']:6.1f} max={r['max_ms']:6.1f} <=200={r['le_200']:>5s} | "
            f"fdr={r['finder_ms']:5.1f} fac={r['faces_ms']:5.1f} act={r['action_ms']:4.1f} str={r['strip_ms']:4.1f} | "
            f"load={r['load_total_ms']:6.1f}ms temp={r['pre'].get('temp_c')}->{r['post'].get('temp_c')} wake={r['pre'].get('wake')}"
        )

    print("\n=== CROSS-DEVICE OUTPUT PARITY VS MAC FP32 ===")
    for out_sub in sorted(args.dir.glob("out_*")):
        print(f"\n-- {out_sub.name} --")
        try:
            verify(args.manifest, args.ref_dir, out_sub, relaxed_corner_px=0.1)
        except Exception as exc:
            print(f"  VERIFY ERROR: {exc}")


if __name__ == "__main__":
    main()

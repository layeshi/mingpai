"""Paired single-frame recognition check on disjoint sets of camera walls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
from dual_reader import DualReader
from evaluate import score, stills
from v19 import VisionReader


def run(folder, group, out, ablate):
    cv2.setNumThreads(3)
    readers = {"v183": DualReader(), "v19": VisionReader(adapted=ablate)}
    if ablate:
        readers.update(glyphs=VisionReader(False), backs=VisionReader(True, False))
    walls = set()
    results = {}
    for condition in ("clean", "blur", "glare", "rotate"):
        metrics = {key: Counter() for key in readers}
        for wall, name, im, truth in stills(folder, group, condition):
            walls.add(wall)
            for key, reader in readers.items():
                metrics[key].update(score(truth, reader.read(im))[0])
        results[condition] = metrics
        print(
            condition,
            {
                key: [
                    v[k]
                    for k in (
                        "clear",
                        "right",
                        "wrong",
                        "unmatched_named",
                        "back_right",
                        "back_named",
                    )
                ]
                for key, v in metrics.items()
            },
            flush=True,
        )
    for r in readers.values():
        r.worker.shutdown()
    out.write_text(
        json.dumps(
            {"group": group, "walls": sorted(walls), "results": results}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("group", choices=["test", "validation"])
    cli.add_argument("out", type=Path)
    cli.add_argument("--ablate", action="store_true")
    run(**vars(cli.parse_args()))

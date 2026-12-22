"""Convert only the pinned research snapshots. Never package upstream files."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np

check = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / ".scratch/mahjong-brain/research/check_first_discard.py"
    )
)


def convert(path, dest, bits):
    if hashlib.sha256(path.read_bytes()).hexdigest() != check["HASHES"][path.name]:
        raise ValueError("unexpected research snapshot")
    z = np.load(path, allow_pickle=False)
    layers = (
        ["stem"]
        + [f"body.{i}.c{j}" for i in range(40) for j in (1, 2)]
        + ["foot.1", "foot.3"]
    )
    with dest.open("wb") as f:
        f.write(b"MCR235v1" + bytes([bits]))
        for layer in layers:
            w = z[layer + ".weight"].astype("<f4")
            z[layer + ".bias"].astype("<f4").tofile(f)
            if bits == 8:
                w = w.reshape(len(w), -1)
                scale = np.maximum(abs(w).max(axis=1), 1e-10) / 127
                scale.tofile(f)
                np.rint(w / scale[:, None]).astype("i1").tofile(f)
            else:
                w.astype("<f2").tofile(f)
    return {
        "source": path.name,
        "bytes": dest.stat().st_size,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for i, bits in [(0, 16), (1, 16), (2, 16), (2, 8)]:
        name = f"s{i}-{bits}.bin"
        manifest[name] = convert(src / f"kdens_s{i}_fp16.npz", out / name, bits)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

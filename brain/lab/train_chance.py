"""Learn from paired Sichuan outcomes with and without control of draw variation."""

import json
from pathlib import Path
import subprocess
import sys
import time
from fit_constraints import fit
from train_balance import digest, generate, np, save


def generate_pairs(root, binary):
    probe = []
    for name, width in [("refine", 528), ("chance", 552)]:
        path = root / (name + "-125-probe.raw")
        if path.exists():
            raise FileExistsError(path)
        subprocess.run([binary, name, "124900000", "64", path], check=True, timeout=120)
        probe.append(np.fromfile(path, "f").reshape(-1, width))
    if (
        not np.array_equal(probe[0], probe[1][:, :528])
        or not np.isfinite(probe[1]).all()
    ):
        raise ValueError("raw labels changed")
    print("identical", probe[0].shape, flush=True)
    generate(
        binary, ["chance"], 125000000, 192000, 2000, root / "chance", time.monotonic()
    )
    save(
        root / "chance/probe.json",
        dict(
            walls=64,
            first=124900000,
            identical=len(probe[0]),
            columns=528,
            binary=digest(binary),
        ),
    )


def fit_models(root):
    folder = root / "chance"
    files = json.loads((folder / "samples.json").read_text())["hashes"]
    batches = [[], []]
    for k, (name, h) in enumerate(sorted(files.items())):
        path = folder / name
        if digest(path) != h:
            raise ValueError(name)
        a = np.fromfile(path, "f").reshape(-1, 552)
        if not np.isfinite(a).all():
            raise ValueError(path)
        x = a[:, :256] - a[:, 256:512]
        if (x[:, 9] < -1.0e-6).any():
            raise ValueError("teacher score")
        y = a[:, 512:520] - a[:, 520:528]
        batches[int(k >= len(files) - 8)].append(np.column_stack((x, y, a[:, 528:])))
    train, held = [np.vstack(b) for b in batches]
    del batches
    beta = np.zeros((3, 8))
    for i in range(8):
        c = train[:, [264 + i, 272 + i, 280 + i]].astype("d")
        beta[:, i] = -np.linalg.solve(c.T @ c + np.eye(3), c.T @ train[:, 256 + i])
    if not np.isfinite(beta).all():
        raise ValueError("invalid controls")

    def corrected(d):
        raw = d[:, 256:264].copy()
        for j in range(3):
            raw += beta[j] * d[:, 264 + 8 * j : 272 + 8 * j]
        return np.column_stack([d[:, :256], raw])

    z = corrected(train)
    q = corrected(held)
    change = q[:, 256:] - held[:, 256:264]
    report = dict(
        train=len(train),
        hold=len(held),
        beta=beta.tolist(),
        variance=held[:, 256:264].var(0, dtype="d").tolist(),
        corrected_variance=q[:, 256:].var(0, dtype="d").tolist(),
        difference=change.mean(0, dtype="d").tolist(),
        se=(change.std(0, dtype="d") / np.sqrt(len(change))).tolist(),
    )
    print("variance", report, flush=True)
    save(folder / "correction.json", report)
    for data, name in [(train[:, :264], "scPlain"), (z, "scAdjusted")]:
        fit(folder, root / name, True, (data, held[:, :264]), name)


if __name__ == "__main__":
    root = Path("build/b15")
    if len(sys.argv) > 1:
        generate_pairs(root, Path(sys.argv[1]))
    fit_models(root)

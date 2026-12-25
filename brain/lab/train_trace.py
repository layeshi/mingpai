"""Direct versus conditional Changsha discard risk from recent turn history."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

from fit_threat import optimize
from train_balance import check, digest, generate, np, save


def read(path):
    a = np.fromfile(path, "f").reshape(-1, 264)
    y = a[:, 256:]
    if not np.isfinite(a).all() or not len(a) or not np.isin(y[:, :6], [0, 1]).all():
        raise ValueError(path)
    if (
        np.any(y[:, :2] > y[:, 2:4])
        or np.any(y[:, 1] > y[:, 0])
        or np.any(y[:, 3] > y[:, 2])
        or not np.array_equal(y[:, :2], y[:, 4:6])
        or np.any((y[:, 6:] < 0) | (y[:, 6:] > 1))
    ):
        raise ValueError("invalid conditional label")
    return a


def stats(a, model, residual=False):
    w, b, u, c, v, d = [np.asarray(t, "f") for t in model["weights"]]
    y = np.maximum(np.maximum(a[:, :256] @ w + b, 0) @ u + c, 0) @ v + d
    if residual:
        prior = a[:, :2].clip(1.0e-7, 1 - 1.0e-7)
        y[:, :2] += np.log(prior / (1 - prior))
    y = 1 / (1 + np.exp(-y[:, :6].clip(-30, 30)))
    target = a[:, 256:258].astype("d")
    result = {"rows": len(a), "actual": target.mean(0).tolist()}
    direct = y[:, :2]
    joint = y[:, 2:4] * y[:, 4:6]
    for key, p in [
        ("previous", a[:, :2]),
        ("direct", direct),
        ("conditional", joint),
        ("average", 0.5 * (direct + joint)),
    ]:
        p = p.astype("d").clip(1.0e-7, 1 - 1.0e-7)
        result[key] = {
            "mse": ((p - target) ** 2).mean(0).tolist(),
            "logloss": (-(target * np.log(p) + (1 - target) * np.log1p(-p)))
            .mean(0)
            .tolist(),
            "mean": p.mean(0).tolist(),
        }
    return result


def run(root, binary, residual=False):
    folder = root / ("trace-adjust" if residual else "trace")
    tag = "csTraceAdjust" if residual else "csTrace"
    first, n, held = (144000000, 640000, 20) if residual else (143000000, 160000, 4)
    start = monotonic()
    if binary:
        probe = root / (folder.name + "-recheck.raw")
        subprocess.run(
            [binary, str(first - 50000), "128", probe],
            check=True,
            timeout=check(root, start),
        )
        if not residual and digest(probe) != digest(root / "trace-probe.raw"):
            raise ValueError("inconsistent probe")
        count = len(read(probe))
        print("checked", count, flush=True)
        generate(binary, [], first, n, 2000, folder, start, workers=4)
        save(
            folder / "probe.json",
            {
                "first": first - 50000,
                "walls": 128,
                "rows": count,
                "digest": digest(probe),
            },
        )
    manifest = json.loads((folder / "samples.json").read_text())["hashes"]
    assert len(manifest) == n // 2000

    def load(names):
        size = sum((folder / name).stat().st_size for _, name in names) // (264 * 4)
        out = np.empty((size, 264), "f")
        pos = 0
        for i, name in names:
            check(root, start)
            p = folder / name
            if name != f"{first + i * 2000}.raw" or digest(p) != manifest[name]:
                raise ValueError(p)
            a = read(p)
            out[pos : pos + len(a)] = a
            pos += len(a)
        assert pos == size
        return out

    names = list(enumerate(sorted(manifest)))
    data = load(names[:-held])
    valid = load(names[-held:])
    optimize(data, valid, tag, folder, start)
    score = stats(valid, json.loads((folder / (tag + ".json")).read_text()), residual)
    print(score, flush=True)
    save(folder / "error.json", score)
    save(folder / "done.json", {"seconds": monotonic() - start})


if __name__ == "__main__":
    run(
        Path("build/b15"),
        Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "-" else None,
        "--adjust" in sys.argv,
    )

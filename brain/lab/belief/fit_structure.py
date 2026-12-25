"""Learn conditional hand-shape likelihoods from complete groups of one positive and 16 generated hands."""

import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, digest, save
from scipy.optimize import minimize


def collect(root, binary):
    start = monotonic()
    source = root / "belief"
    out = root / "structure"
    out.mkdir()
    files = json.loads((source / "samples.json").read_text())["hashes"]
    groups = json.loads((source / "groups.json").read_text())["groups"]
    plan = {
        "source": digest(source / "samples.json"),
        "generator": digest(binary),
        "workers": 8,
        "examples": 17,
    }
    save(out / "plan.json", plan)

    def job(i):
        first = 151000000 + 500 * i
        name = f"{first}.raw"
        if digest(source / name) != files[name]:
            raise ValueError(name)
        subprocess.run(
            [binary, str(first), source / name, out / name],
            check=True,
            timeout=check(root, start),
        )
        a = np.fromfile(out / name, "f").reshape(-1, 17, 96)
        assert len(a) == groups[i]["counts"][0] * 3 and np.isfinite(a).all()
        assert groups[i]["held"] == (i >= 120)
        return name, digest(out / name)

    with ThreadPoolExecutor(8) as pool:
        hashes = dict(pool.map(job, range(128)))
    assert hashes["151000000.raw"] == digest(root / "structure-probe.raw")
    save(out / "samples.json", {"hashes": hashes, "seconds": monotonic() - start})


def run(folder):
    start = monotonic()
    files = json.loads((folder / "samples.json").read_text())["hashes"]

    def rows(name):
        path = folder / name
        assert digest(path) == files[name]
        return np.fromfile(path, "f").reshape(-1, 17, 96)

    names = sorted(files)
    a = np.vstack([rows(n) for n in names[:120]])
    dev = np.vstack([rows(n) for n in names[120:]])
    size = len(a)
    a -= a.mean(axis=1, keepdims=True)
    scale = a.reshape(-1, 96).std(axis=0, dtype="d").clip(0.15, None)
    a /= scale
    flat = a.reshape(-1, 96)
    penalty = 0.001

    def objective(w):
        check(folder, start)
        val = (flat @ w.astype("f")).reshape(-1, 17).astype("d")
        val -= val.max(1, keepdims=True)
        p = np.exp(val)
        loss = np.log(p.sum(1)).mean() - val[:, 0].mean() + 0.5 * penalty * w @ w
        p /= p.sum(1, keepdims=True)
        p[:, 0] -= 1
        grad = flat.T @ p.ravel().astype("f") / size + penalty * w
        return loss, grad

    res = minimize(
        objective,
        np.zeros(96),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 360, "ftol": 1e-8, "gtol": 0.0001},
    )
    w = res.x / scale
    z = dev @ w
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    report = {
        "train": len(a),
        "held": len(dev),
        "penalty": penalty,
        "iterations": res.nit,
        "message": str(res.message),
        "gradient": float(np.max(abs(res.jac))),
        "nll": float(-np.log(p[:, 0]).mean()),
        "chance_nll": float(np.log(17)),
        "probability_true": float(p[:, 0].mean()),
        "first": float(((z[:, 0] == 0) / (z == 0).sum(1)).mean()),
        "coefficients": w.tolist(),
        "seconds": monotonic() - start,
    }
    print({k: v for k, v in report.items() if k != "coefficients"})
    if not np.isfinite(w).all() or report["nll"] >= report["chance_nll"]:
        raise ValueError("unusable model")
    save(folder / "csStructure.json", report)
    (folder / "csStructure.inc").write_text(
        "constexpr float csStructure[96] = {"
        + ",".join(f"{q:.8e}f" for q in w)
        + "};\n"
    )


if __name__ == "__main__":
    root = Path("build/b15")
    if len(sys.argv) > 1:
        collect(root, Path(sys.argv[1]))
    run(root / "structure")

"""Offline afterstate and immediate risk training for regional B13."""

import argparse
import itertools
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import numpy as np
from train_regional import ROOT, SECONDS, WORKERS, digest, save

SEEDS = {"cs": 71000000, "sc": 72000000}
DEALS = 160000
BATCH = 4000


def check(out, start):
    left = start + SECONDS - time.monotonic()
    if left <= 0 or any((d / "stop").exists() for d in (out, out.parent)):
        raise RuntimeError("stopped")
    return left


def generate(binary, out):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    plan = {
        "binary": digest(binary),
        "versions": {"cs": "cs-v2", "sc": "sc-v1"},
        "seeds": SEEDS,
        "deals": DEALS,
        "workers": WORKERS,
        "seconds": SECONDS,
        "sources": {
            p: digest(ROOT / p)
            for p in [
                "lab/value_samples.cpp",
                "include/value.hpp",
                "src/value.cpp",
                "src/suit_fit.hpp",
                "src/learnt.cpp",
                "src/regional.cpp",
                "src/changsha.cpp",
                "include/regional.hpp",
                "src/practice.cpp",
                "include/mcr.hpp",
            ]
        },
    }
    save(out / "plan.json", plan)

    def produce(job):
        rule, first = job
        paths = [out / f"{rule}-{name}-{first}" for name in ("hand", "risk")]
        subprocess.run(
            [binary, rule, str(first), str(BATCH), *paths],
            timeout=check(out, start),
            check=True,
        )
        return [digest(path) for path in paths]

    jobs = [
        (rule, first)
        for rule, seed in SEEDS.items()
        for first in range(seed, seed + DEALS, BATCH)
    ]
    with ThreadPoolExecutor(WORKERS) as pool:
        hashes = list(pool.map(produce, jobs))
    if digest(binary) != plan["binary"]:
        raise ValueError("binary changed")
    save(
        out / "samples.json", {"hashes": hashes, "elapsed_s": time.monotonic() - start}
    )


def fit(data, valid, width, outputs, seed, out, start, epochs):
    # Two dense hidden layers. Bernoulli cross-entropy for events, squared
    # error for the two continuous outputs (future kong and readiness payments).
    rng = np.random.default_rng(seed)
    dims = [width, 32, 16, outputs]
    params = []
    for a, b in itertools.pairwise(dims):
        params.extend(
            [(rng.normal(size=(a, b)) * (2 / a) ** 0.5).astype("f"), np.zeros(b, "f")]
        )
    w, b, u, c, v, d = params
    n = 6 if outputs == 8 else outputs
    means = data[:, width : width + n].mean(0).clip(0.001, 0.999)
    d[:n] = np.log(means / (1 - means))
    m = [np.zeros_like(p) for p in params]
    s = [np.zeros_like(p) for p in params]
    step = 0
    bs = 2048
    history = []

    def forward(x):
        h = x @ w + b
        np.maximum(h, 0, out=h)
        g = h @ u + c
        np.maximum(g, 0, out=g)
        pred = g @ v + d
        z = pred[:, :n]
        z[:] = 1 / (1 + np.exp(-z.clip(-35, 35)))
        return h, g, pred

    for epoch in range(epochs):
        check(out, start)
        order = rng.permutation(len(data))
        for i in range(0, len(order) - bs + 1, bs):
            batch = data[order[i : i + bs]]
            x = batch[:, :width]
            h, g, pred = forward(x)
            dz = (pred - batch[:, width:]) / bs
            dg = (dz @ v.T) * (g > 0)
            dh = (dg @ u.T) * (h > 0)
            grads = [x.T @ dh, dh.sum(0), h.T @ dg, dg.sum(0), g.T @ dz, dz.sum(0)]
            step += 1
            rate = (
                0.004
                * (1 - 0.9 * epoch / epochs)
                * (1 - 0.999**step) ** 0.5
                / (1 - 0.9**step)
            )
            for p, m1, m2, grad in zip(params, m, s, grads):
                m1 *= 0.9
                m1 += 0.1 * grad
                m2 *= 0.999
                m2 += 0.001 * grad**2
                p -= rate * m1 / (np.sqrt(m2) + 1e-8)
        pred = forward(valid[:, :width])[2]
        err = ((pred - valid[:, width:]) ** 2).mean(0, dtype="d")
        history.append(err.tolist())
        print(epoch, round(time.monotonic() - start, 2), err.round(5), flush=True)
    return {
        "layers": dims,
        "weights": [a.tolist() for a in params],
        "development_mse": history,
        "train_rows": len(data),
        "development_rows": len(valid),
    }


def train(data, out, epochs=9):
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    report = json.loads((data / "samples.json").read_text())
    save(
        out / "plan.json",
        {
            "generator": json.loads((data / "plan.json").read_text()),
            "samples": report,
            "trainer": digest(Path(__file__)),
            "numpy": np.__version__,
            "epochs": epochs,
            "holdout_per_rule": 2 * BATCH,
        },
    )
    for j, rule in enumerate(SEEDS):
        for k, (name, width, outputs) in enumerate([("hand", 48, 8), ("risk", 24, 4)]):
            files = sorted(data.glob(f"{rule}-{name}-*"))
            if len(files) != DEALS // BATCH:
                raise ValueError("incomplete training samples")
            for i, path in enumerate(files):
                if digest(path) != report["hashes"][j * len(files) + i][k]:
                    raise ValueError(path)

            def read(paths, size=width + outputs):
                return np.concatenate(
                    [np.fromfile(f, dtype="f") for f in paths]
                ).reshape(-1, size)

            print(rule, name, flush=True)
            model = fit(
                read(files[:-2]),
                read(files[-2:]),
                width,
                outputs,
                130 + j * 2 + k,
                out,
                start,
                epochs,
            )
            save(out / f"{rule}-{name}.json", model)
    save(out / "done.json", {"elapsed_s": time.monotonic() - start})


def arrays(folder, rule):
    for name in ("hand", "risk"):
        model = json.loads((folder / f"{rule}-{name}.json").read_text())
        yield np.concatenate(
            [np.asarray(p, dtype="f").ravel() for p in model["weights"]]
        )


def export(out, target):
    lines = [
        "// Generated by lab/train_value.py. Rows are input-major, followed by biases."
    ]
    for rule in SEEDS:
        lines.append(f"constexpr ValueModel {rule}Model = {{")
        for values in arrays(out, rule):
            lines.append("  {")
            for offset in range(0, len(values), 8):
                lines.append(
                    "    "
                    + ", ".join(f"{v:.8e}f" for v in values[offset : offset + 8])
                    + ","
                )
            lines.append("  },")
        lines.append("};")
    target.write_text("\n".join(lines) + "\n")


def rollouts(binary, first, rule, data):
    start = time.monotonic()
    data.mkdir(parents=True, exist_ok=False)
    parent = data / "parent.bin"
    np.concatenate(list(arrays(first, rule))).tofile(parent)
    seed = SEEDS[rule] + 200000
    plan = {
        "binary": digest(binary),
        "versions": {"cs": "cs-v2", "sc": "sc-v1"},
        "parent": digest(parent),
        "rule": rule,
        "first": seed,
        "deals": 400000,
        "workers": WORKERS,
        "seconds": SECONDS,
        "sources": {
            name: digest(ROOT / name)
            for name in [
                "lab/value_samples.cpp",
                "src/value.cpp",
                "include/value.hpp",
                "src/suit_fit.hpp",
                "src/regional.cpp",
                "src/changsha.cpp",
                "include/regional.hpp",
                "src/learnt.cpp",
            ]
        },
    }
    save(data / "plan.json", plan)

    def produce(i):
        files = [data / f"{rule}-{name}-{i}" for name in ("hand", "risk")]
        subprocess.run(
            [binary, rule, str(i), str(BATCH), *files, parent],
            timeout=check(data, start),
            check=True,
        )
        return [digest(p) for p in files]

    with ThreadPoolExecutor(WORKERS) as pool:
        hashes = list(pool.map(produce, range(seed, seed + 400000, BATCH)))
    if digest(binary) != plan["binary"] or digest(parent) != plan["parent"]:
        raise ValueError("rollout input changed")
    save(
        data / "samples.json", {"hashes": hashes, "elapsed_s": time.monotonic() - start}
    )


def refine(data, first, rule, out):
    """Refit only the return head on rollouts. Keep immediate risk fixed."""
    import shutil

    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((data / "samples.json").read_text())
    files = sorted(data.glob(f"{rule}-hand-*"))
    if len(files) != 100 or [digest(f) for f in files] != [
        h[0] for h in report["hashes"]
    ]:
        raise ValueError("rollout samples changed")
    shutil.copyfile(first / f"{rule}-risk.json", out / f"{rule}-risk.json")

    def read(paths):
        return np.concatenate([np.fromfile(f, dtype="f") for f in paths]).reshape(
            -1, 56
        )

    seed = 135 if rule == "cs" else 136
    model = fit(read(files[:-2]), read(files[-2:]), 48, 8, seed, out, start, 13)
    save(out / f"{rule}-hand.json", model)
    save(
        out / f"{rule}-plan.json",
        {
            "generator": json.loads((data / "plan.json").read_text()),
            "samples": report,
            "trainer": digest(Path(__file__)),
            "numpy": np.__version__,
            "epochs": 13,
            "seed": seed,
            "first": SEEDS[rule] + 200000,
            "deals": 400000,
            "holdout": 8000,
            "elapsed_s": time.monotonic() - start,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument(
        "--export", type=Path, help="only export a trained folder to a C++ include"
    )
    args = parser.parse_args()
    if args.export:
        export(args.out, args.export)
        return
    if not args.binary:
        parser.error("supply --binary or --export")
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    try:
        generate(args.binary, root / "data")
        train(root / "data", root / "initial")
        for rule in SEEDS:
            data = root / f"rollouts-{rule}"
            rollouts(args.binary, root / "initial", rule, data)
            refine(data, root / "initial", rule, root / "model")
        export(root / "model", root / "b13_weights.inc")
    except BaseException as exc:
        save(
            root / "failure.json",
            {"error": repr(exc), "elapsed_s": time.monotonic() - start},
        )
        raise
    save(
        root / "done.json",
        {
            "elapsed_s": time.monotonic() - start,
            "weights": digest(root / "b13_weights.inc"),
        },
    )


if __name__ == "__main__":
    main()

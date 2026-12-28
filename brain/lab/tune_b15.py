"""Search complete games with exact prefix sharing. For development walls only."""

import argparse
import gzip
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from screen_cs_trade import style
from screen_endgame import option
from train_regional import digest, parse, save

NAMES = ["net", "win", "deal_in", "cost", "high", "kong", "check"]
SC0 = option(11, 10, 30, 30, 50, 0, 25, 30, 5)
SC1 = option(15, 15, 45, 50, 60, 0, 30, 20, 5)
CS0 = style(2, 0, 0, 0, amount=100)


class Sweep:
    def __init__(self, binary, folder, workers=8):
        self.binary = binary
        self.folder = folder
        self.digest = digest(binary)
        self.workers = workers
        self.start = time.monotonic()
        folder.mkdir(parents=True, exist_ok=False)

    def call(self, rule, first, count, items, single=False):
        if (self.folder / "stop").exists() or (self.folder.parent / "stop").exists():
            raise RuntimeError("stopped")
        if not (180000000 <= first and first + count <= 200000000 and count > 0):
            raise ValueError("development only")
        if any(len(w) != 24 for w in items):
            raise ValueError("incomplete policy")
        profile = "cs-v2" if rule == "cs" else rule
        if single:
            cmd = [self.binary, profile, str(first), str(count), "balance", "base"]
            data = items[0]
        else:
            cmd = [self.binary, "sweep", profile, str(first), str(count)]
            data = [len(items), *(i for w in items for i in w)]
        raw = subprocess.check_output(
            cmd,
            input=" ".join(map(str, data)).encode(),
            timeout=self.start + 3600 - time.monotonic(),
        )
        if single:
            return np.array([parse(raw, first, count)])
        rows = [[] for _ in items]
        for line in raw.splitlines():
            label, row = line.split(b"\t", 1)
            j = int(label)
            if not 0 <= j < len(items):
                raise ValueError("candidate id")
            rows[j].append(row)
        return np.array([parse(b"\n".join(group), first, count) for group in rows])

    def run(self, rule, first, count, items, name, compare=False, identical=None):
        if digest(self.binary) != self.digest:
            raise ValueError("binary changed")
        started = time.monotonic()
        info = {
            "binary": self.digest,
            "rule": rule,
            "version": "cs-v2" if rule == "cs" else "sc-v1",
            "first": first,
            "count": count,
            "items": items,
            "columns": NAMES,
            "workers": self.workers,
            "mode": "development, grouped decisions",
        }
        target = self.folder / (name + ".json")
        if target.exists():
            raise ValueError("already run")
        save(target, info)

        def batch(i):
            return self.call(rule, i, min(48, first + count - i), items)

        with ThreadPoolExecutor(self.workers) as pool:
            result = np.concatenate(
                list(pool.map(batch, range(first, first + count, 48))), axis=1
            )
        info["elapsed"] = time.monotonic() - started
        if identical is not None:
            a, b = identical
            if not np.array_equal(result[a, :, :-2], result[b, :, :-2]):
                raise ValueError("expected identical per-hand results")
            info["identical_non_timing_columns"] = [a, b]
        if compare:
            then = time.monotonic()
            for i, weights in enumerate(items):
                control = self.call(rule, first, count, [weights], single=True)[
                    0, :, :-2
                ]
                if not np.array_equal(control, result[i, :, :-2]):
                    where = np.argwhere(control != result[i, :, :-2])[0].tolist()
                    raise ValueError((i, where))
            info["check_games"] = len(items) * count * 4
            info["standalone_seconds"] = time.monotonic() - then
        if self.digest != digest(self.binary):
            raise ValueError("binary changed")
        info["rows"] = result[:, :, 2:9].mean(axis=1).tolist()
        if rule == "cs":
            # Also archive an auxiliary training statistic. Never use this
            # in the independent evaluation or in the raw score columns.
            self.without_bonus = (
                result[:, :, 2] - result[:, :, 9] - result[:, :, 10]
            ).mean(axis=1)
            info["net_without_birds_show"] = self.without_bonus.tolist()
        if name == "comparison":
            archives = {}
            for i, table in enumerate(result):
                path = self.folder / f"{rule}-candidate-{i}.tsv.gz"
                raw = "".join("\t".join(map(str, row)) + "\n" for row in table).encode()
                path.write_bytes(gzip.compress(raw, mtime=0))
                archives[path.name] = digest(path)
            info["tables"] = archives
        info["peak_shared_us"] = int(result[:, :, -2:].max())
        save(target, info)
        return np.array(info["rows"])

    def test(self):
        for rule, first, items in [
            ("sc", 180220000, [SC0, SC1, option(3), option(5), option(9), SC0]),
            (
                "cs",
                181120000,
                [CS0, style(1, 0, 0, 0, amount=100), style(0, 20, 30, 140), CS0],
            ),
        ]:
            self.run(rule, first, 40, items, rule + "-parity", compare=True)
            print(rule, "verified", len(items) * 160, flush=True)


def train(sweep, rule, first, rounds, walls, seed):
    rng = np.random.default_rng(seed)
    sc = rule == "sc"
    base = np.array(SC0 if sc else CS0, dtype=float)
    sigma = np.zeros(24)
    if sc:
        sigma[8:22] = [20, 32, 48, 12, 5, 15, 25, 12, 40, 28, 26, 12, 16, 6]
        sigma[23] = 14
        base[9] = 41
        base[10] = 38
        base[23] = -12
    else:
        sigma[[1, 9, 10, 11, 12, 13, 14, 15, 16]] = [18, 20, 80, 60, 90, 55, 170, 6, 5]
        base[1] = 50
        base[9] = 5
        base[10] = 100
        base[11] = 75
        base[15] = 3
    center = base.copy()
    width = sigma.copy()
    scale = (
        np.array([1.0, 1.6, -5.5, -0.12, 2.5, 0.0, 0.0])
        if sc
        else np.array([1.0, 1.1, -3.0, -0.25, 3.0, 0.0, 0.0])
    )
    anchor = SC0 if sc else CS0
    for epoch in range(rounds):
        jitter = rng.standard_normal((7, len(base)))
        draws = center + np.vstack((jitter, -jitter)) * width
        if sc:
            draws[:, 23] = np.clip(draws[:, 23], -60, 20)
            draws[:, 7] = rng.choice([11, 15], size=len(draws))
        else:
            draws[:, 1] = np.clip(draws[:, 1], 0, 110)
            draws[:, 23] = rng.choice([201, 202, 203], size=len(draws))
        items = [
            anchor,
            center.round().astype(int).tolist(),
            *draws.round().astype(int).tolist(),
        ]
        rows = sweep.run(rule, first + epoch * walls, walls, items, f"{rule}-{epoch}")
        utility = rows @ scale
        best = np.argsort(utility[1:])[-4:] + 1
        elite = np.array(items, dtype=float)[best]
        center = 0.5 * center + 0.5 * elite.mean(axis=0)
        width = 0.55 * width + 0.45 * elite.std(axis=0)
        width = np.where(sigma > 0, np.maximum(width, sigma * 0.22), 0)
        if sc:
            center[7] = 15 if elite[:, 7].mean() >= 13 else 11
        else:
            center[23] = 201 if np.count_nonzero(elite[:, 23] == 201) >= 2 else 202
        info = {
            "seed": seed,
            "epoch": epoch,
            "elite": best.tolist(),
            "scale": scale.tolist(),
            "center": center.tolist(),
            "width": width.tolist(),
            "seconds": time.monotonic() - sweep.start,
        }
        save(sweep.folder / f"update-{epoch}.json", info)
        print(
            rule,
            epoch,
            rows[0, :5].round(4),
            rows[best[-1], :5].round(4),
            round(info["seconds"], 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("rule", choices=("cs", "sc", "test"))
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--walls", type=int, default=768)
    p.add_argument("--first", type=int)
    p.add_argument("--seed", type=int, default=169)
    args = p.parse_args()
    try:
        run = Sweep(args.binary, args.folder, 1 if args.rule == "test" else 8)
        run.test()
        if args.rule != "test":
            train(run, args.rule, args.first, args.rounds, args.walls, args.seed)
    except Exception as e:
        if "run" in globals():
            save(
                run.folder / "failure.json",
                {"error": repr(e), "elapsed": time.monotonic() - run.start},
            )
        raise

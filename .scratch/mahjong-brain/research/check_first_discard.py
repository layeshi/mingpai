"""Check the research CSV against archived public decisions. No game client or network."""
import csv
import hashlib
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HASHES = {
    "kdens_s0_fp16.npz": "b2d8bc289b0822e1d3e9d04eba3b6b3c435cd37a941875fc3af638cf84ef6e82",
    "kdens_s1_fp16.npz": "132e110197f31c05b9d5b39120aa3fe73ac491a55b480314d98abc9fa68319e9",
    "kdens_s2_fp16.npz": "73483924cedc86fe6bba2fe7d299127899299bddf429f4d0373364daf5565460",
    "numpy_resfused.py": "bf8f070b7a642b10a4208d412bbf3cf4f2ceb3c185f16c0df2237e0b46df7c04",
    "mcr_final2026_golden.jsonl": "3a79769daee7e9d2fe4ea5dda10d8816a9060148222a42d4c40ef7c463548862",
}
TILES = [s + str(n) for s, limit in zip("WTBFJ", (9, 9, 9, 4, 3)) for n in range(1, limit + 1)]


def first_draw(turns, seat):
    """Only read what this player saw up to the first draw. Exclude earlier calls."""
    x = np.zeros((38, 36), dtype=np.float32)
    for index, turn in enumerate(turns):
        t = turn["request"][seat].split()
        if t[0] == "0":
            x[0, 27 + int(seat)] = x[1, 27 + int(t[2])] = 1
        elif t[0] == "1":
            hand = t[5:]
        elif t[0] == "3" and t[2] == "PLAY":
            offset = 6 + 4 * ((int(t[1]) - int(seat)) % 4)
            col = TILES.index(t[3])
            x[offset + int(x[offset:offset+4, col].sum()), col] = 1
        elif t[0] == "3" and t[2] == "DRAW":
            continue
        elif t[0] == "3" and t[2] in ("CHI", "PENG"):
            return t[2], None
        elif t[0] == "2":
            counts = Counter(hand + [t[1]])
            if sum(counts.values()) != 14 or max(counts.values()) == 4:
                raise ValueError("Outside the discard-only sample")
            mask = np.zeros(235, dtype=np.float32)
            for tile, count in counts.items():
                col = TILES.index(tile)
                x[2:2+count, col] = 1
                mask[2 + col] = 1
            return "included", (index, x.reshape(38, 4, 9), mask)
        else:
            raise ValueError(t)
    raise ValueError("Missing draw")


def infer(nets, x, mask):
    probs = []
    for net in nets:
        scores = net.logits(x, mask)
        if not np.isfinite(scores).all() or np.any(scores[mask == 0] > -1e8):
            raise ValueError("Invalid output")
        values = np.exp(scores - scores.max())
        probs.append(values / values.sum())
    return [TILES[int(np.argmax(p)) - 2] for p in [*probs, np.mean(probs, axis=0)]]


def check(folder):
    for name, expected in HASHES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected version of {name}")
    model = runpy.run_path(str(folder / "numpy_resfused.py"))["NumpyResFused"]
    nets = [model(folder / f"kdens_s{i}_fp16.npz") for i in range(3)]
    with Path(__file__).with_name("kdens3-first-discard.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))[1:]
    lines = (folder / "mcr_final2026_golden.jsonl").read_text().splitlines()
    if len(lines) != len(rows) or len(rows) != 221:
        raise ValueError("Incomplete dataset or CSV")
    cache = {}
    matches = []
    unique = []
    for line, row in zip(lines, rows):
        game = json.loads(line)
        seat = str(game["players"].index("moyu/kdens3"))
        label, state = first_draw(game["turns"], seat)
        result = [game["game_id"], seat, label]
        if state is None:
            result.extend([""] * 6)
        else:
            index, x, mask = state
            key = (x.tobytes(), mask.tobytes())
            new = key not in cache
            if new:
                cache[key] = (str(len(cache) + 1), infer(nets, x, mask))
            number, predictions = cache[key]
            action, actual = game["turns"][index]["responses"][seat].split()
            if action != "PLAY":
                raise ValueError("Expected a discard")
            result.extend([number, actual, *predictions])
            matches.append([p == actual for p in predictions])
            if new:
                unique.append(matches[-1])
        if result != row:
            raise ValueError((result, row))
    for name, values in [("all", matches), ("distinct", unique)]:
        print(name, len(values), "s0/s1/s2/ensemble", np.sum(values, axis=0))


if __name__ == "__main__":
    check(Path(sys.argv[1]))

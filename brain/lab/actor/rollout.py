"""Record on-policy softmax probabilities and complete game returns, checking C++ parity."""

import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

import numpy as np
from collect import check, digest, generate, save
from fit_actor import forward, softmax


def weights(path):
    return [np.asarray(p, "f") for p in json.loads(path.read_text())["weights"]]


def read_rollout(p, first, count, paired=False):
    a = np.fromfile(p, "f").reshape(-1, 252 if paired else 244)
    game, seat, pool, n, index, kind, selected, left, prob, rival, fan, after = a[
        :, 224:236
    ].T
    game = game.astype(np.int64)
    begin = np.where(index == 0)[0]
    sizes = n[begin].astype(int)
    if not (
        len(begin) > 0
        and np.isfinite(a).all()
        and np.all(game % 4 == seat)
        and np.all((game + 149000000 >= first) & (game + 149000000 < first + count))
        and np.all(np.diff(game) >= 0)
        and np.isin(pool, [0, 1, 2]).all()
        and np.isin(rival, [0, 1, 2, 3, 4, 5]).all()
        and np.isin(selected, [0, 1]).all()
        and np.all((n >= 2) & (left >= 0) & (left <= 55))
        and np.all((kind >= 0) & (kind < 8))
        and np.array_equal(index, np.arange(len(a)) - np.repeat(begin, sizes))
        and np.all(np.add.reduceat(selected, begin) == 1)
        and np.all((prob >= 0) & (prob <= 1))
        and np.allclose(np.add.reduceat(prob, begin), 1, atol=1e-6)
        and np.all(prob[selected == 1] > 0)
        and np.all((fan <= 0) | (fan == 1) | ((fan > 0) & (fan % 6 == 0)))
        and np.isin(after, [0, 1]).all()
    ):
        raise ValueError(f"invalid action trace {p}")
    y = a[:, 236:244]
    if (
        np.any((game[1:] == game[:-1]) & np.any(y[1:] != y[:-1], axis=1))
        or np.any(y[:, 2] + y[:, 4] > 1)
        or np.any(y[:, 7] > y[:, 3])
        or np.any(y[:, 3] > y[:, 2])
        or not np.all((y[:, 5] > 0) == (y[:, 4] == 1))
    ):
        raise ValueError(f"invalid final payoff {p}")
    if paired:
        z = a[:, 244:]
        same = np.add.reduceat(selected * after, begin) == 1
        if (
            np.any(np.add.reduceat(after, begin) != 1)
            or np.any(prob[after == 1] <= 0)
            or np.any(z[:, 2] + z[:, 4] > 1)
            or np.any(z[:, 7] > z[:, 3])
            or np.any(z[:, 3] > z[:, 2])
            or np.any((z[:, 5] > 0) != (z[:, 4] == 1))
            or np.any(z[begin[same]] != y[begin[same]])
            or np.any((index[1:] > 0) & np.any(z[1:] != z[:-1], axis=1))
        ):
            raise ValueError(f"invalid paired payoff {p}")
    return a, begin


def collect(binary, folder, source, first, count, paired=False, *, distinct=False):
    start = monotonic()
    if distinct and not paired:
        raise ValueError("distinct proposals require a paired rollout")
    assert 149000000 <= first <= 159000000 and count % 250 == 0
    model = weights(source)
    frozen = folder.with_suffix(".weights")
    np.concatenate([q.ravel() for q in model]).astype("f").tofile(frozen)
    probe = folder.with_suffix(".probe")
    args = ["--distinct", str(frozen)] if distinct else [str(frozen)]
    subprocess.run(
        [binary, *args, str(first - 50000), "128", probe],
        timeout=check(folder.parent, start),
        check=True,
    )
    a, g = read_rollout(probe, first - 50000, 128, paired)
    scores = forward(a[:, :224], model)[-1][:, 0]
    actual = softmax(scores, g, a[g, 227].astype(int))
    error = float(np.max(abs(actual - a[:, 232])))
    if error > 1.0e-4:
        raise ValueError("rollout probability mismatch")
    print("verified", len(g), len(a), error, flush=True)
    frozen_hash = digest(frozen)
    files = generate(binary, args, first, count, 250, folder, start, workers=8)
    if digest(frozen) != frozen_hash:
        raise ValueError("policy changed")
    parts = []
    for i, path in enumerate(files):
        check(folder, start)
        a, g = read_rollout(path, first + 250 * i, 250, paired)
        _, games = np.unique(a[:, 224], return_index=True)
        parts.append(
            {
                "rows": len(a),
                "alternatives": int((a[:, 230] != a[:, 235]).sum() // 2)
                if paired
                else 0,
                "decisions": len(g),
                "no_choice": 250 - len(games),
                "held": i >= len(files) - 8,
                "groups": np.bincount(a[games, 226].astype(int), minlength=3).tolist(),
                "opponents": np.bincount(
                    a[games, 233].astype(int), minlength=6
                ).tolist(),
            }
        )
    save(
        folder / "rollout.json",
        {
            "source": str(source),
            "paired": paired,
            "distinct": distinct,
            "policy_hash": digest(source),
            "binary_weights": frozen_hash,
            "probe": digest(probe),
            "max_probability_error": error,
            "parts": parts,
        },
    )
    print("checked", sum(p["rows"] for p in parts), sum(p["decisions"] for p in parts))


if __name__ == "__main__":
    root = Path("build/b15")
    collect(
        Path(sys.argv[1]),
        root / sys.argv[2],
        Path(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
        "--paired" in sys.argv,
    )

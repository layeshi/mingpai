"""Sichuan close-action optimization. Use only the focus training distribution."""

import json
import sys

from train_balance import Path, check, digest, np, save, time


def encode(a, coef):
    q = a @ coef.T
    # Features must be reproduced by adapt::trade in the C++ evaluator.
    net, win, high, loss, cost, ready, kong, self = q.T
    late = 1 - a[:, 34]
    risk = a[:, 38]
    now = a[:, 16]
    rich = a[:, 62]  # x[97], hand value network probability of a large win
    return np.column_stack(
        [
            net,
            win,
            high,
            -loss,
            -cost,
            ready,
            kong,
            self,
            -risk,
            -now,
            a[:, 36],
            a[:, 37],
            -risk * late,
            -loss * late,
            win * late,
            high * late,
            rich * loss,
            rich * risk,
            risk * a[:, 40],
            loss * a[:, 40],
            risk * a[:, 52],
            a[:, 25] * win,
            a[:, 25] * high,
            a[:, 25] * loss,
            a[:, 20],
            a[:, 19],
            a[:, 33],
            a[:, 52],
            a[:, 57],
            a[:, 60],
            a[:, 64],
            a[:, 66],
        ]
    )


def collect(folder):
    coef = np.asarray(
        json.loads((folder / "corrections.json").read_text())["models"][0][
            "parameters"
        ],
        "f",
    )
    names = json.loads((folder / "samples.json").read_text())["hashes"]
    mat = []
    for name, h in sorted(names.items()):
        p = folder / name
        if digest(p) != h:
            raise ValueError(name)
        a = np.fromfile(p, "f").reshape(-1, 432)
        mat.append(
            np.column_stack(
                [
                    encode(a[:, 208:416], coef) - encode(a[:, :208], coef),
                    a[:, 424:] - a[:, 416:424],
                ]
            )
        )
    return np.vstack(mat[:-32]), np.vstack(mat[-32:-8]), np.vstack(mat[-8:])


def solve(folder, out):
    out.mkdir()
    start = time.monotonic()
    train, dev, hold = collect(folder)
    prior = np.zeros(32, "f")
    prior[:4] = [1, 0.6, 1, 3.3]
    scale = np.array(
        [
            0,
            0.4,
            0.6,
            1,
            0.3,
            0.25,
            0.2,
            0.3,
            0.6,
            0.4,
            0.25,
            0.07,
            0.8,
            1,
            0.4,
            0.65,
            1.3,
            1,
            1,
            1,
            0.45,
            0.7,
            0.8,
            0.9,
            0.13,
            0.4,
            0.1,
            0.12,
            0.12,
            0.1,
            0.25,
            0.1,
        ],
        "f",
    )

    def evaluate(data, p):
        x = data[:, :32]
        y = data[:, 32:]
        choose = (x @ p.T > 0).astype("f")
        return (choose.T @ y) / len(data)

    def score(g, p):
        n, w, b, l = g[:, :4].T
        cost = np.square((p[:, 1:] - prior[1:]) / scale[1:]).mean(1)
        return (
            n
            + 1.15 * w
            + 1.6 * b
            - 4.7 * l
            - 2.5 * np.maximum(0, l + 0.002)
            - 1.5 * np.maximum(0, -b)
            - 0.002 * cost
        )

    rng = np.random.default_rng(167)
    models = [prior]
    for k in range(3):
        center = prior.copy()
        center[3] = 4.7 + k * 0.65
        sd = scale.copy()
        for i in range(16):
            check(out, start)
            p = (center + sd * rng.standard_normal((80, 32))).astype("f")
            ids = rng.choice(len(train), size=250000, replace=False)
            val = score(evaluate(train[ids], p), p)
            elite = p[val.argsort()[-14:]]
            center = 0.35 * center + 0.65 * elite.mean(0)
            sd = 0.35 * sd + 0.65 * elite.std(0) + 0.025 * scale
            if i % 3 == 0:
                models.append(center.copy())
    p = np.array(models, "f")
    a = evaluate(train, p)
    z = evaluate(dev, p)
    h = evaluate(hold, p)
    order = score(a * 0.55 + z * 0.45, p).argsort()[::-1]
    keep = [int(order[0]), int(order[1]), int(order[2])]
    info = {
        "train": len(train),
        "dev": len(dev),
        "hold": len(hold),
        "styles": p.tolist(),
        "train_mean": a.tolist(),
        "dev_mean": z.tolist(),
        "hold_mean": h.tolist(),
        "selected": keep,
        "seconds": time.monotonic() - start,
    }
    save(out / "trade.json", info)
    with (out / "scTrade.inc").open("w") as f:
        print("constexpr float tradeWeights[3][32]={", file=f)
        for j in keep:
            print("{" + ",".join(f"{x:.8e}f" for x in p[j]) + "},", file=f)
            print(j, p[j, :4], a[j, :4], z[j, :4], h[j, :4])
        print("};", file=f)


if __name__ == "__main__":
    solve(Path(sys.argv[1]), Path(sys.argv[2]))

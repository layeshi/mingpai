"""Optimize the Changsha choice ranking on the original paired action records."""

import json
import sys

from train_balance import Path, check, digest, np, save, time


def features(x, coef):
    q = x @ coef.T
    win, high, loss, cost = q[:, 1:5].T
    prior = x[:, 203]
    chi = x[:, 189]
    pung = x[:, 190]
    danger = x[:, 180]
    top = x[:, 181]
    left = x[:, 0]
    wait = x[:, 37]
    big = x[:, 161]
    small = x[:, 160]
    return np.column_stack(
        [
            prior,
            q[:, 0] - prior,
            win,
            high,
            -loss,
            -cost,
            -danger,
            -top,
            chi,
            pung,
            small,
            big,
            x[:, 162],
            x[:, 163],
            x[:, 181] - x[:, 224],
            x[:, 180] - x[:, 223],
            left * big,
            left * small,
            left * danger,
            left * top,
            wait * danger,
            wait * top,
            big * danger,
            small * danger,
            pung * left,
            chi * left,
            chi * small,
            pung * small,
            pung * big,
            chi * big,
            x[:, 204] - prior,
            x[:, 67],
            x[:, 148],
            x[:, 149],
            x[:, 144],
            x[:, 145],
            x[:, 146],
            x[:, 147],
            x[:, 140],
            x[:, 141],
            x[:, 16],
            x[:, 21],
            x[:, 32],
            x[:, 27],
            x[:, 26],
            x[:, 138],
            x[:, 139],
            x[:, 38],
        ]
    )


def collect(folder):
    coef = np.asarray(
        json.loads((folder / "csLinear.json").read_text())["models"][0]["weights"], "f"
    )
    a = []
    for name, h in sorted(
        json.loads((folder / "samples.json").read_text())["hashes"].items()
    ):
        path = folder / name
        if digest(path) != h:
            raise ValueError(name)
        z = np.fromfile(path, "f").reshape(-1, 528)
        a.append(
            np.column_stack(
                (
                    features(z[:, 256:512], coef) - features(z[:, :256], coef),
                    z[:, 520:528] - z[:, 512:520],
                )
            )
        )
    return np.vstack(a[:-40]), np.vstack(a[-40:-8]), np.vstack(a[-8:])


def solve(folder, out):
    start = time.monotonic()
    out.mkdir()
    train, dev, hold = collect(folder)
    mu = np.zeros(48, "f")
    mu[0] = 1
    scale = np.array(
        [
            0,
            0.3,
            0.4,
            1,
            0.7,
            0.2,
            0.7,
            2,
            0.045,
            0.045,
            0.35,
            1,
            0.5,
            1.5,
            3,
            1,
            1,
            0.4,
            0.8,
            1.5,
            0.65,
            2,
            1.2,
            1,
            0.045,
            0.045,
            0.1,
            0.1,
            0.16,
            0.15,
            0.1,
            0.07,
            0.1,
            0.1,
            0.16,
            0.12,
            0.12,
            0.12,
            0.3,
            0.3,
            0.07,
            0.045,
            0.09,
            0.1,
            0.06,
            0.3,
            0.3,
            0.15,
        ],
        "f",
    )

    def evaluate(data, p):
        x, y = data[:, :48], data[:, 48:]
        choose = (x @ p.T > 0).astype("f") - (x[:, 0:1] > 0)
        return choose.T @ y / len(data)

    rng = np.random.default_rng(168)
    models = [mu]

    def value(p, a, loss):
        reg = np.square((p[:, 1:] - mu[1:]) / scale[1:]).mean(1)
        return (
            a[:, 0]
            + 0.7 * a[:, 1]
            + 1.5 * a[:, 2]
            - loss * a[:, 3]
            - 0.5 * a[:, 4]
            - 0.002 * reg
        )

    for loss in (1.8, 3.5, 5):
        center = mu.copy()
        center[4] = 0.4
        center[6] = 0.6
        center[11] = 0.5
        sd = scale.copy()
        for i in range(17):
            check(out, start)
            p = (center + sd * rng.standard_normal((72, 48))).astype("f")
            a = evaluate(train[rng.choice(len(train), size=220000, replace=False)], p)
            elite = p[value(p, a, loss).argsort()[-13:]]
            center = 0.35 * center + 0.65 * elite.mean(0)
            sd = 0.35 * sd + 0.65 * elite.std(0) + 0.025 * scale
            if i % 3 == 1:
                models.append(center)
    p = np.array(models)
    a, z, h = [evaluate(data, p) for data in (train, dev, hold)]
    keep = []
    for loss in (1.8, 3.5, 5):
        order = value(p, 0.6 * a + 0.4 * z, loss).argsort()[::-1]
        keep.append(next(int(i) for i in order if i and int(i) not in keep))
    save(
        out / "trade.json",
        {
            "train": len(train),
            "dev": len(dev),
            "hold": len(hold),
            "styles": p.tolist(),
            "train_gain": a.tolist(),
            "dev_gain": z.tolist(),
            "hold_gain": h.tolist(),
            "selected": keep,
            "seconds": time.monotonic() - start,
        },
    )
    with (out / "csTrade.inc").open("w") as f:
        print("constexpr float csTradeWeights[3][48]={", file=f)
        for j in keep:
            print("{" + ",".join(f"{x:.8e}f" for x in p[j]) + "},", file=f)
            print(j, p[j, :8], a[j, :4], z[j, :4], h[j, :4])
        print("};", file=f)


if __name__ == "__main__":
    solve(Path(sys.argv[1]), Path(sys.argv[2]))

"""Break down B14 and B15 differences by the initial hand in archived development games."""

import gzip
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from train_regional import ROOT, digest, parse, save


def read(p):
    return json.loads(p.read_text())


def collect(root, binary):
    three = read(root / "choice-three.json")
    groups = [(p["folder"], p["index"]) for p in three["parts"]]
    groups.extend(
        (name + "-test", 0)
        for name in ["horizon", "claim-value", "pace", "pace-fit", "duel"]
    )
    loaded = []
    report = []
    last = 0
    for name, i in groups:
        folder = root / name
        doc = read(folder / "comparison.json")
        w = doc["items"][i]
        assert (
            doc["rule"] == "cs"
            and doc["first"] > last
            and doc["first"] + doc["count"] <= 200000000
        )
        last = doc["first"] + doc["count"] - 1
        # Every additional control disables the experiment and delegates to 632.
        if w != three["weights"]:
            assert w[1] == 0 and w[23] in [641, 652, 661, 672]
            parity = (
                root
                / (name.removesuffix("-test").replace("pace-fit", "pace") + "-parity")
                / "same.json"
            )
            check = read(parity)
            assert check["items"] == [three["weights"], w] and check[
                "identical_non_timing_columns"
            ] == [0, 1]
        first, count = doc["first"], doc["count"]
        info = np.loadtxt(
            io.BytesIO(
                subprocess.check_output([binary, str(first), str(count)], timeout=120)
            ),
            dtype=int,
        )

        def rows(path, first=first, count=count, info=info):
            a = np.array(parse(gzip.decompress(path.read_bytes()), first, count))
            if not np.array_equal(info[:, :2], a[:, :2]):
                raise ValueError(path)
            net = a[:, 2] - a[:, 9] - a[:, 10]
            assert np.array_equal(net > 0, a[:, 3]) and np.array_equal(
                net >= 6, a[:, 6]
            )
            return np.column_stack(
                [a[:, 2:7], net, net == 6, net == 18, net == 3, net == -6]
            )

        c = folder / f"cs-candidate-{i}.tsv.gz"
        assert digest(c) == doc["tables"][c.name]
        base = rows(folder / "reference/cs-base-B14.tsv.gz")
        candidate = rows(c)
        assert np.array_equal(candidate[:, :5].mean(0), doc["rows"][i][:5])
        report.append(
            {
                "folder": name,
                "index": i,
                "first": first,
                "walls": count,
                "wrapper": w[23],
            }
        )
        loaded.append((info, base, candidate))
    info, b14, model = map(np.vstack, zip(*loaded, strict=True))
    out = {
        "development_only": True,
        "groups": report,
        "columns": [
            "net",
            "win",
            "deal_in",
            "cost",
            "high",
            "plain_net",
            "big_ron",
            "big_self",
            "small_self",
            "lost_six",
        ],
        "slices": {},
    }

    def summarize(label, mask):
        diff = model - b14
        wall = (mask[:, None] * diff).reshape(-1, 4, 10).sum(1)
        n = mask.sum()
        delta = wall.sum(0) / n
        residual = wall - mask.reshape(-1, 4).sum(1)[:, None] * delta
        se = residual.std(0, ddof=1) * np.sqrt(len(wall)) / n
        out["slices"][label] = {
            "games": int(n),
            "b14": b14[mask].mean(0).tolist(),
            "candidate": model[mask].mean(0).tolist(),
            "difference": delta.tolist(),
            "paired_se": se.tolist(),
        }
        print(
            label,
            n,
            np.round(model[mask, :5].mean(0), 4),
            np.round(delta[[0, 2, 4, 6, 7]], 4),
            np.round(se[[0, 4]], 4),
        )

    summarize("overall", info[:, 2] >= 0)
    for pairs in range(5):
        summarize("pairs" + str(pairs), np.minimum(info[:, 2], 4) == pairs)
    for s in range(5, 9):
        summarize("suit" + str(s), np.clip(info[:, 5], 5, 8) == s)
    for i in [0, 1]:
        for j in [0, 1]:
            summarize(
                f"many_pairs{i}_clean{j}",
                ((info[:, 2] >= 3) == i) & ((info[:, 5] >= 7) == j),
            )
    return out


if __name__ == "__main__":
    root = ROOT / "evidence/b15"
    save(root / "starting-shape.json", collect(root, Path(sys.argv[1])))

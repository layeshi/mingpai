"""Replay every high hand in the prespecified matched 794 versus B14 tables."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from payments import Path, digest, gzip, np, parse, read, save
from train_balance import check


def replay(binary, *, paired=False):
    root = Path("brain/evidence/b15")
    folder = Path("build/b15") / ("high-762" if paired else "high-794")
    start = monotonic()
    check(folder, start)
    folder.mkdir()
    source = root / ("parents-paired-19.json" if paired else "fixed-794-seven.json")
    doc = read(source)
    version = 762 if paired else 794
    reference = 3 if paired else 2
    games = doc["games_each" if paired else "games"]
    records = []
    for part in doc["parts"]:
        base = root / part["folder" if paired else "name"]
        index = part["indices"][0] if paired else part["index"]
        for j, k, p in [
            (0, version, base / f"cs-candidate-{index}.tsv.gz"),
            (reference, 14, base / "reference/cs-base-B14.tsv.gz"),
        ]:
            assert digest(p) == part["hashes" if paired else "digests"][j]
            a = np.asarray(
                parse(gzip.decompress(p.read_bytes()), part["first"], part["count"])
            )
            for q in a[a[:, 6] == 1]:
                raw = q[2] - q[9] - q[10]
                assert raw in (6, 18)
                records.append([q[0], q[1], k, q[2], int(raw == 18)])
    assert round(sum((doc["means"][0][4], doc["means"][reference][4])) * games) == len(
        records
    )

    def run(i):
        batch = records[i : i + 128]
        text = "".join(" ".join(map(str, r)) + "\n" for r in batch)
        result = subprocess.check_output(
            [binary], text=True, input=text, timeout=check(folder, start)
        )
        cols = np.loadtxt(result.splitlines(), dtype=int, ndmin=2)
        assert np.array_equal(cols[:, :4], np.asarray(batch)[:, [0, 1, 2, 4]])
        return cols

    with ThreadPoolExecutor(8 if paired else 2) as pool:
        raw = np.vstack(list(pool.map(run, range(0, len(records), 128))))
    out = folder / "replay.tsv.gz"
    out.write_bytes(
        gzip.compress(
            "".join("\t".join(map(str, r)) + "\n" for r in raw).encode(), mtime=0
        )
    )
    report = {
        "binary": digest(binary),
        "source": digest(source),
        "games_each": games,
        "replayed": len(raw),
        "table": digest(out),
        "order": ["all", "self", "ron"],
        "development_only": True,
    }
    for j in (version, 14):
        data = raw[raw[:, 2] == j]
        result = {}
        for name, bit in [
            ("all", 7),
            ("pung", 1),
            ("seven", 2),
            ("flush", 4),
            ("overlap", 0),
        ]:
            mask = (
                (data[:, 5] & bit) != 0 if bit else (data[:, 5] & (data[:, 5] - 1)) != 0
            )
            q = data[mask]
            result[name] = [len(q), int(q[:, 3].sum()), int((1 - q[:, 3]).sum())]
        result["pung_258"] = int(data[(data[:, 5] & 1) != 0, 10].sum())
        print(j, result, flush=True)
        report[str(j)] = result
    check(folder, start)
    report["seconds"] = monotonic() - start
    save(folder / "summary.json", report)


if __name__ == "__main__":
    assert sys.argv[2:] in ([], ["--paired-762"])
    replay(Path(sys.argv[1]), paired=len(sys.argv) > 2)

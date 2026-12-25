"""Verify training-only shards before accepting them, retaining any interrupted files."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from train_balance import check, digest, save


def collect(folder, binary, info, read):
    started = monotonic()
    first_seed, count = info["first"], info["count"]
    assert 101000000 <= first_seed < first_seed + count <= 180000000
    workers = info["workers"]
    assert isinstance(workers, int) and 1 <= workers <= 8
    assert count % 64 == 0 and (info["batch"], info["seconds"]) == (64, 3600)
    assert info["binary"] == digest(binary)
    check(folder, started)
    folder.mkdir(exist_ok=True)
    assert not (folder / "samples.json").exists()
    plan = folder / "plan.json"
    if plan.exists():
        assert json.loads(plan.read_text()) == info
    else:
        save(plan, info)
    attempts = folder / "attempts"
    attempts.mkdir(exist_ok=True)
    version = len(list(attempts.iterdir()))
    dest = attempts / str(version)
    dest.mkdir()
    used = sum(
        json.loads(p.read_text())["seconds"] for p in attempts.glob("*/elapsed.json")
    )
    start = started - used

    def job(first):
        check(folder, start)
        f = folder / f"{first}.raw"
        marker = folder / f"{first}.ok"
        if marker.exists():
            assert f.is_file() and digest(f) == marker.read_text()
            read(f, first, 64)
            return f.name, digest(f)
        if f.exists():
            f.rename(dest / (f.name + ".unconfirmed"))
        tmp = dest / f.name
        subprocess.run(
            [binary, str(first), "64", tmp], check=True, timeout=check(folder, start)
        )
        read(tmp, first, 64)
        checksum = digest(tmp)
        tmp.rename(f)
        stamp = dest / marker.name
        stamp.write_text(checksum)
        stamp.rename(marker)
        return f.name, checksum

    try:
        with ThreadPoolExecutor(workers) as pool:
            hashes = dict(pool.map(job, range(first_seed, first_seed + count, 64)))
        check(folder, start)
        assert len(hashes) == count // 64 and digest(binary) == info["binary"]
        save(
            folder / "samples.json", {"hashes": hashes, "seconds": monotonic() - start}
        )
    finally:
        save(dest / "elapsed.json", {"seconds": monotonic() - started})

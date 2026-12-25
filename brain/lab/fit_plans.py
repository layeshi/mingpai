"""Train a Changsha afterstate value with suit-specific opportunities."""

import sys

from train_balance import Path, export, generate, np, save, time
from train_value import fit


def run(folder, binary):
    start = time.monotonic()
    files = generate(binary, [], 112000000, 352000, 2000, folder, start)

    def read(files):
        data = np.empty((sum(p.stat().st_size for p in files) // 896, 224), dtype="f")
        i = 0
        for p in files:
            rows = np.fromfile(p, "f").reshape(-1, 224)
            data[i : i + len(rows)] = rows
            i += len(rows)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite")
        return data

    model = fit(read(files[:-4]), read(files[-4:]), 216, 8, 161, folder, start, 16)
    save(folder / "csPlans.json", model)
    export("csPlans", model, folder / "csPlans.inc")
    save(folder / "done.json", {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))

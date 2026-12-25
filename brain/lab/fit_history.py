"""Risk estimation with own exchange and ordered public discards."""

import sys

from train_balance import Path, export, generate, np, save, time
from train_value import fit


def train_history(rule, folder, binary):
    start = time.monotonic()
    files = generate(
        binary,
        ["history", rule],
        108000000 if rule == "sc" else 109000000,
        144000 if rule == "sc" else 112000,
        2000,
        folder,
        start,
    )

    def read(files):
        data = np.empty((sum(p.stat().st_size for p in files) // 800, 200), dtype="f")
        i = 0
        for p in files:
            a = np.fromfile(p, "f").reshape(-1, 200)
            data[i : i + len(a)] = a
            i += len(a)
        return data

    model = fit(
        read(files[:-2]),
        read(files[-2:]),
        192,
        8,
        157 + (rule == "sc"),
        folder,
        start,
        15,
    )
    name = rule + "History"
    save(folder / (name + ".json"), model)
    export(name, model, folder / (name + ".inc"))
    save(folder / "done.json", {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    train_history(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))

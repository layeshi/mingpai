from train_balance import Path, export, generate, np, save, time
from train_value import fit


def train_risk(rule, folder, binary):
    start = time.monotonic()
    files = generate(
        binary,
        [rule],
        103000000 if rule == "sc" else 104000000,
        128000,
        2000,
        folder,
        start,
    )

    def read(paths):
        return np.concatenate([np.fromfile(p, "f").reshape(-1, 120) for p in paths])

    name = rule + "Danger"
    model = fit(
        read(files[:-2]),
        read(files[-2:]),
        112,
        8,
        153 + (rule == "sc"),
        folder,
        start,
        13,
    )
    save(folder / (name + ".json"), model)
    export(name, model, folder / (name + ".inc"))
    save(folder / "done.json", {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    import sys

    train_risk(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))

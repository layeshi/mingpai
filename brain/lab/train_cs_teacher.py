"""Compare a B13 continuation model and a B14 continuation model on matched walls."""

import sys

from train_balance import Path, export, generate, np, save, time
from train_regional import digest
from train_value import fit


def run(folder, binary):
    for stage in ["b13", "b14"]:
        p = folder / stage
        start = time.monotonic()
        files = generate(binary, [stage], 114000000, 160000, 1000, p, start)

        def read(paths, stage=stage):
            blocks = []
            for path in paths:
                mat = np.fromfile(path, "f").reshape(-1, 272)
                if (
                    not np.isfinite(mat).all()
                    or not (mat[:, 270] == (stage == "b13")).all()
                ):
                    raise ValueError(path)
                mat = mat[mat[:, 266] == 0]
                blocks.append(
                    np.column_stack(
                        (mat[:, :216], mat[:, 256:262], mat[:, 262], mat[:, 265] / 6)
                    )
                )
            return np.concatenate(blocks)

        tr = read(files[:-8])
        dev = read(files[-8:])
        model = fit(tr, dev, 216, 8, 163, p, start, 16)
        name = "cs" + stage.upper() + "After"
        save(p / (name + ".json"), model)
        export(name, model, p / (name + ".inc"))
        save(
            p / "done.json",
            {
                "seconds": time.monotonic() - start,
                "hash": digest(p / (name + ".inc")),
                "dev_targets": dev[:, 216:].mean(0, dtype="d").tolist(),
            },
        )
        del tr, dev


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))

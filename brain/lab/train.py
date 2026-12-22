"""One bounded synthetic smoke test. No match data, external weights or promotion."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import cross_entropy, softmax

SCHEMA = ("mcr-v1", "counts34-v1", "discard34-v1")


def validate(schema):
    if tuple(schema) != SCHEMA:
        raise ValueError("rule / encoding mismatch")


def train(path, schema=SCHEMA, reward=None):
    validate(schema)
    torch.set_num_threads(1)
    torch.manual_seed(741)
    path.mkdir(exist_ok=True, parents=True)
    x = torch.stack(
        [torch.bincount(torch.randperm(136)[:14] // 4, minlength=34) for _ in range(48)]
    ).float()
    # Synthetic label uses only the current hand: discard a singleton first.
    y = x.masked_fill(x == 0, 99).argmin(1)
    manifest = {
        "schema": schema,
        "torch": torch.__version__,
        "seed": 741,
        "rows": len(x),
        "steps": 6,
        "split": "synthetic",
        "artifacts": {},
    }

    def fit(name, width, target):
        model = nn.Sequential(nn.Linear(34, width), nn.ReLU(), nn.Linear(width, 34))
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(6):
            logits = model(x).masked_fill(x == 0, -1e6)
            loss = cross_entropy(logits, target)
            if reward is not None:
                loss -= reward(x, logits).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        file = path / (name + ".pt2")
        torch.export.save(torch.export.export(model, (x,)), file)
        loaded = torch.export.load(file).module()
        with torch.no_grad():
            assert torch.allclose(loaded(x), model(x))
            out = loaded(x).masked_fill(x == 0, -1e6)
            assert (x.gather(1, out.argmax(1, keepdim=True)) > 0).all()
        manifest["artifacts"][name] = {
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "loss": loss.item(),
            "width": width,
        }
        return out

    teacher = fit("teacher", 64, y)
    fit("student", 12, softmax(teacher / 2, dim=1))
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    for bad in [("sc-v1", *SCHEMA[1:]), (*SCHEMA[:2], "235")]:
        try:
            validate(bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid schema")
    train(Path(sys.argv[1]))

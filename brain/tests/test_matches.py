"""Rebuild eight developer examples both from the script and from isolated policies."""

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arena"))
from engine import ROOT, play

binary = Path(sys.argv[1]).resolve()
samples = json.loads((ROOT / "evidence/matches.json").read_text())
cfg = json.loads((ROOT / "evidence/arena.json").read_text())["config"]
assert set(samples) == {"ron", "self", "draw", "eight", "kong", "add", "robbed", "concealed"}
for name, sample in samples.items():
    job = sample["job"]
    expected = sample["expected"]
    tokens = ["replay", str(job["wind"]), *sample["wall"], *sample["actions"]]
    result = subprocess.run(
        [binary], input=" ".join(tokens) + "\n", text=True, capture_output=True, check=True
    )
    rows = result.stdout.strip().splitlines()
    assert len(rows) == len(sample["actions"]) // 4 + 1, (name, rows[-1])
    terminal = rows[-1].split("\t")
    assert terminal[0] == ("HUANG" if name == "draw" else "HU")
    assert list(map(int, terminal[5:9])) == expected["scores"]
    game = play(binary, cfg, job)
    assert game["wall"] == sample["wall"]
    for k, value in expected.items():
        assert game[k] == value, (name, k, game[k], value)
    accounts = [0] * 4
    for payment in game["payments"]:
        accounts[payment["payer"]] -= payment["amount"]
        accounts[payment["recipient"]] += payment["amount"]
    assert accounts == game["scores"]
    actions = [v["action"].replace(" ", "_") for f in game["frames"] for v in f["players"]]
    assert actions == sample["actions"], name
print("8 deterministic wall/action replays, policy reruns and payment ledgers passed")

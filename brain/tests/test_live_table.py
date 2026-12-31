"""Test local games against fixed, independent score and action checkpoints."""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "arena"), str(ROOT / "lab")]
from live_table import Tables, judge, present, validate

binary = Path(sys.argv[1]).resolve()


def cs2_parity():
    from external.exam import play, wall

    tiles = wall(20)
    game = play(binary, "cs-v2", tiles, "CS2", 0)
    policies = ["@CS2", "@base", "@base", "@base"]
    moves = []
    for expected in game["moves"]:
        frame = judge(binary, "cs-v2", tiles, moves, policies)
        actions = [decision[0] for decision in frame["decisions"]]
        assert actions == expected
        moves.append(actions)
    assert frame["phase"] == "END"
    assert [player["score"] for player in frame["players"]] == game["scores"]
    assert frame["ledger"] == game["ledger"]
    for rule in ("cs", "sc"):
        try:
            judge(binary, rule, tiles, [], policies)
        except ValueError:
            continue
        raise AssertionError("CS2 allowed on a different rule")


cs2_parity()
for rule in ["cs", "sc"]:
    fixture = json.loads((ROOT / "fixtures/regional" / (rule + ".json")).read_text())
    prev = judge(binary, rule, fixture["wall"], [])
    board = present(None, prev)
    for i, move in enumerate(fixture["moves"]):
        frame = judge(binary, rule, fixture["wall"], fixture["moves"][:i], move)
        board = present(board, frame)
        if rule == "cs" and i == 8:
            assert 8 not in board["rivers"][3] and board["packs"][0] == [[2, 8]]
            assert board["left"] == 50
        if rule == "sc" and i == 66:
            assert board["out"][2] and not board["done"]
    assert board["done"] and board["scores"] == fixture["scores"]
    assert frame["ledger"] == fixture["ledger"]


def exercise(folder, rule, human, rotate=True, model=False):
    svc = Tables(folder, binary)
    assert {"B12", "B13", "B14", "B15", "CS2"}.issubset(svc.request({"op": "list"})["policies"])
    config = {
        "rule": rule,
        "players": ["B14", "B13", "base", "ONNX" if model else "B12"],
        "rotate": rotate,
        "count": 2,
        "seed": 42,
    }
    if rule == "sc":
        config["players"][2] = "B15"
    else:
        invalid = {**config, "players": ["B15", "B13", "B14", "base"]}
        try:
            svc.request({"op": "new", "config": invalid})
        except ValueError as exc:
            assert "B15" in str(exc)
        else:
            raise AssertionError("B15 accepted for Changsha")
    if rule == "cs-v2":
        del config["players"]
        assert validate(config)["players"] == ["CS2", "B10", "base", "B11"]
        if human >= 0:
            config["players"] = validate(config)["players"]
    if human >= 0:
        config["players"][human] = "human"
        config["seed"] = None
    r = svc.request({"op": "new", "config": config})
    assert r["config"]["version"] == ("cs-v2" if rule == "cs-v2" else rule + "-v1")
    if rule == "cs-v2":
        assert list(map(len, r["frames"][0]["hands"])) == [14, 13, 13, 13]
        assert r["frames"][0]["left"] == 55 and r["frames"][0]["reserve"] == 0
    key = r["id"]

    def call(op, **rest):
        return svc.request(dict(op=op, id=key, num=r["num"], at=r["at"], **rest))

    def refused(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("accepted an invalid request")

    old = {"op": "step", "id": key, "num": 0, "at": 0}
    for num in range(2):
        if num:
            r = call("next")
        me = r["me"]
        assert me == (-1 if human < 0 else (human + num) % 4)
        assert r["at"] == 0
        assisted = False
        while not r["frames"][-1]["done"]:
            assert r["at"] < 350
            if r["at"] == 4:
                svc = Tables(folder, binary)
                before = r["frames"][-1]
                r = call("load")
                assert r["frames"][-1] == before
                refused(lambda service=svc: service.request(old))
            if me >= 0:
                assert "seed" not in r["config"]
                for f in r["frames"]:
                    for s, h in enumerate(f["hands"]):
                        if s != me:
                            assert [x for x in h if x != -1] == f["shown"][s]
                            assert all(
                                not ev[2] and not ev[3]
                                for ev in f["events"]
                                if ev[0] == s
                            )
                            if f["phase"] == "DRAW" and f["actor"] == s:
                                assert f["tile"] == -1
            action = None
            if r["legal"]:
                refused(lambda: call("step"))
                refused(lambda: call("step", action="@B11"))
                r = call("hint")
                assert r["hintPolicy"] == ("CS2" if rule == "cs-v2" else "B11")
                assisted = True
                action = r["hint"][0]
                assert action in r["legal"]
            pos = r["at"]
            r = call("step", action=action)
            assert r["at"] == pos + 1
        assert r["assisted"] == assisted
        assert len(r["results"]) == num + 1 and sum(r["results"][num]["scores"]) == 0
        assert all(-1 not in h for h in r["frames"][0]["hands"])
        assert call("load")["frames"] == r["frames"]
        for prior, board in zip(r["frames"], r["frames"][1:]):
            assert sum(board["scores"]) == 0
            if rule == "cs-v2":
                assert board["left"] == len(set(board["slots"]))
                if prior["phase"] == "START":
                    assert board["left"] == 55 and board["events"][-1][1] == "FIRST"
                    continue
            if board["phase"] == "DRAW":
                assert board["left"] == prior["left"] - 1 and len(board["events"]) == 1
            if board["claimed"] >= 0:
                assert prior["phase"] in ("PLAY", "ROB") and prior["tile"] == board["claimed"]
    assert "seed" in r["config"]
    refused(lambda: call("next"))
    call("delete")
    refused(lambda: call("load"))
    print(rule, human, model, "completed")


with tempfile.TemporaryDirectory() as folder:
    cfg = {"rotate": False, "count": 1, "seed": 42}
    assert validate(cfg)["rule"] == "cs-v2"
    assert validate(dict(cfg, rule="cs"))["version"] == "cs-v1"
    for rule in ("cs", "sc", "cs-v2"):
        exercise(folder, rule, -1)
        exercise(folder, rule, 2)
    if "--model" in sys.argv:
        exercise(folder, "sc", 0, model=True)

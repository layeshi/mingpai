"""Recover a Mjlab deal without disclosing its debug state to a policy."""

import sys

from .exam import CODES, judge, require
from .sichuan import pin

REV = "e33e43dd8a2825fe13fd3a4c5311e238b23e925d"


def native(root, seed, binary):
    sys.path.insert(0, str(pin(root, REV) / "src"))
    from mjlab.game import RoundEngine

    engine = RoundEngine(seed, dealer=0)
    engine.deal()
    state = engine.state
    # Physical IDs 0..107, interleaved deal plus a fourteenth dealer tile.
    tiles = (
        [t // 4 for h in state.hands for t in h[:13]]
        + [state.hands[0][13] // 4]
        + [t // 4 for t in state.wall]
    )
    engine.play()
    other = RoundEngine(seed, dealer=0)
    other.play()
    require(other.events == engine.events, "长沙源引擎未复现")
    events = [e.as_dict() for e in engine.events]
    result = {
        "revision": REV,
        "steps": len(events),
        "scores": state.scores,
        "first": "起手检查时庄家已有14张，明局为13张。仅核查可对齐的弃牌。",
    }
    result.update(compare_prefix(binary, tiles, events))
    return tiles, events, result


def compare_prefix(binary, tiles, events):
    """Only compare explicit actions. Stop before an ambiguous or omitted response."""
    require(events and events[0]["kind"] == "deal", "缺少发牌")
    require(len(tiles) == 108, "缺少余墙")
    hands = events[0]["payload"]["debug_state"].get("hands")
    require(hands and list(map(len, hands)) == [14, 13, 13, 13], "缺少手牌")
    require(
        [sorted(x // 4 for x in h) for h in hands]
        == [
            sorted(tiles[13 * i : 13 * i + 13] + ([] if i else [tiles[52]]))
            for i in range(4)
        ],
        "发牌不一致",
    )
    decisions = []
    stop = "记录结束"
    cursor = 1
    with judge(binary, "cs", tiles, "B11", -1) as advance:
        frame = advance()
        while "scores" not in frame:
            if cursor >= len(events):
                break
            e = events[cursor]
            players = frame["players"]
            actor = frame["actor"]
            p = players[actor]
            replies = ["PASS"] * 4
            if frame["phase"] == "DRAW":
                if frame["step"] > 1:
                    if (
                        e["kind"] != "draw"
                        or e["actor"] != actor
                        or e["payload"]["tile"] != p["tile"]
                    ):
                        stop = "摸牌或流程不一致"
                        break
                    cursor += 1
                    if cursor >= len(events):
                        break
                    e = events[cursor]
                if e["kind"] != "discard" or actor != e["actor"]:
                    stop = "特殊事件 " + e["kind"]
                    break
                actual = "PLAY " + CODES[e["payload"]["tile"]]
                if actual not in p["legal"]:
                    stop = "弃牌不合法"
                    break
                if len(p["legal"]) > 1:
                    decisions.append(
                        {
                            "step": frame["step"],
                            "seat": actor,
                            "actual": actual,
                            "brain": p["brain"],
                        }
                    )
                replies[actor] = actual
                cursor += 1
            elif any(v["legal"] != ["PASS"] for v in players):
                stop = "缺少明确的逐席响应"
                break
            frame = advance(replies)
    return {"prefix": decisions, "stop": stop}

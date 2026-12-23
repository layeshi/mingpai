"""Optional, pinned Sichuan model. Upstream files are never bundled."""

import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .exam import CODES, require

REV = "25c9d5a06ffaba87436e082acc274ab26257ce15"
MODEL = "399a4539dae4737332d3c30dfb486628f2189789db6cede8c69d5af2b2074cee"
PHASES = {
    "SWAP": "EXCHANGE",
    "LACK": "CHOOSE_VOID",
    "DRAW": "TURN",
    "DISCARD": "TURN",
    "PLAY": "RESPONSE",
    "ROB": "ROB_KONG",
}


def pin(root, rev):
    root = Path(root).resolve()
    require(
        subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip()
        == rev,
        "外部项目版本不匹配",
    )
    require(
        not subprocess.check_output(["git", "-C", root, "status", "--porcelain"]),
        "外部项目有未固定的改动",
    )
    return root


def action_id(action, view):
    op, *args = action.split()
    if op == "PLAY":
        return CODES.index(args[0])
    if op == "LACK":
        return 85 + "WBT".index(args[0])
    if op == "GANG":
        t = CODES.index(args[0])
        if view["phase"] == "PLAY":
            return 82
        return (27 if view["hand"][t] == "4" else 54) + t
    return {"PENG": 81, "HU": 83, "PASS": 84}[op]


class Sichuan:
    def __init__(self, root):
        root = pin(root, REV)
        model = root / "models/chuanma.onnx"
        require(sha256(model.read_bytes()).hexdigest() == MODEL, "模型校验失败")
        sys.path.insert(0, str(root))
        from ai.onnx_agent import OnnxAgent
        from chuanma.actions import Action

        self.agent = OnnxAgent(model)
        self.decode = Action.from_id
        self.reset()

    def reset(self):
        self.rivers = [[] for _ in range(4)]
        self.given = []
        self.received = []
        self.remaining = []
        self.previous = None
        self.after = False

    def native(self, seed):
        from chuanma import Game, GameRecord, RuleConfig, replay

        cfg = RuleConfig(
            max_fan=3,
            zimo_mode="none",
            men_qing_zhong_zhang=False,
            tian_di_hu=False,
            haidi=False,
            cha_hua_zhu=False,
            tui_shui=False,
        )
        game = Game(cfg, seed=seed, exchange_direction=1)
        hand_sizes = list(map(sum, game.hands))
        while not game.is_over:
            game.step(
                self.agent.act(game.observation(game.current), game.legal_actions())
            )
        record = GameRecord.from_game(game)
        check = replay(record)
        require(
            check.is_over and check.transfers == game.transfers, "原版四川回放账本不符"
        )
        return (
            game.wall,
            record.to_dict(),
            {
                "revision": REV,
                "model": MODEL,
                "steps": len(game.history),
                "scores": game.scores,
                "transfers": len(game.transfers),
                "sizes": hand_sizes,
                "first": "换三张前庄家已有14张，明局为13张。只能按 sc-v1 重新发牌重打。",
            },
        )

    def choose(self, v):
        # Reconstruct public discards and the player's own exchange from successive observations.
        s = v["seat"]
        hand = [t for t, n in enumerate(v["hand"]) for _ in range(int(n))]
        phase = v["phase"]
        old = self.previous
        gang = sum(k == 3 for row in v["packs"] for k, _ in row)
        if old:
            if old["phase"] == "PLAY" and sum(map(len, v["packs"])) > sum(
                map(len, old["packs"])
            ):
                self.rivers[old["actor"]].pop()
            if phase != "PLAY":
                self.after = gang > sum(k == 3 for row in old["packs"] for k, _ in row)
        self.previous = v
        if phase == "PLAY":
            self.rivers[v["actor"]].append(v["tile"])
        if phase == "LACK":
            self.received = list((Counter(hand) - Counter(self.remaining)).elements())
        if len(v["legal"]) == 1 and phase != "SWAP":
            return v["legal"][0]
        pending = None
        if phase in ("PLAY", "ROB"):
            pending = {
                "tile": v["tile"],
                "seat": v["actor"],
                "rob_kong": phase == "ROB",
            }
        obs = {
            "seat": s,
            "phase": PHASES[phase],
            "hand": hand,
            "drawn": v["tile"] if phase == "DRAW" else None,
            "melds": [
                [{"type": "PONG" if k == 2 else "MING_GANG", "tile": t} for k, t in row]
                for row in v["packs"]
            ],
            "discards": self.rivers,
            "void": v["lack"],
            "won": v["out"],
            "wins": [],
            "dealer": 0,
            "wall_remaining": v["left"],
            "hand_sizes": v["sizes"].copy(),
            "pending_discard": pending,
            "exchange": {
                "given": self.given,
                "received": self.received,
                "direction": None if phase == "SWAP" else 1,
            },
            "after_gang": self.after,
        }
        if phase == "SWAP":
            for _ in range(3):
                options = [
                    t
                    for t in sorted(set(hand))
                    if (
                        t // 9 == self.given[0] // 9
                        if self.given
                        else sum(x // 9 == t // 9 for x in hand) >= 3
                    )
                ]
                pick = self.agent.act(obs, [self.decode(88 + t) for t in options]).tile
                self.given.append(pick)
                hand.remove(pick)
                obs["hand_sizes"][s] -= 1
            self.remaining = hand
            return "SWAP " + " ".join(CODES[t] for t in sorted(self.given))
        ids = {action_id(a, v): a for a in v["legal"]}
        require(len(ids) == len(v["legal"]), "模型动作映射冲突")
        return ids[self.agent.act(obs, [self.decode(i) for i in ids]).id]

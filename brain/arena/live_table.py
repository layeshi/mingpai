"""On-demand local games. Only a committed step may change the judge's position."""

import json
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
import zlib
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "lab"))
from external.exam import CODES, own_view, require, wall

POLICIES = ("base", "B10", "B11", "B12", "B13", "B14", "B15", "CS2", "ONNX", "human")
VERSIONS = {"cs": "cs-v1", "cs-v2": "cs-v2", "sc": "sc-v1"}
DEFAULTS = ["B11", "B10", "base", "B11"]
CS2_DEFAULTS = ["CS2", *DEFAULTS[1:]]


def judge(binary, rule, tiles, moves, choices=None, hint=False):
    mode = "hint" if hint else "step" if choices else "open"
    lines = [f"{rule} {mode} {len(moves)}", " ".join(map(str, reversed(tiles)))]
    lines.extend("\t".join(row) for row in moves)
    if choices:
        lines.append("\t".join(choices))
    proc = subprocess.run(
        [binary, "--table"],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        timeout=8,
        check=False,
    )
    require(proc.returncode == 0, "裁判未能执行本步，请检查操作或重新构建 region_exam")
    return json.loads(proc.stdout)


def tiles(counts):
    return [i for i, n in enumerate(counts) for _ in range(int(n))]


def present(prev, frame):
    """Map adjudicated events, not competing claims, to one physical table."""
    seats = frame["players"]
    phase, actor = frame["phase"], frame["actor"]
    gold = frame.get("version") == "cs-v2"
    rivers = [r.copy() for r in prev["rivers"]] if prev else [[], [], [], []]
    events = []
    claimed = offer_from = -1
    acts = frame["decisions"]
    first = gold and prev and prev["phase"] == "START"
    die = prev.get("die", 0) if prev and prev["phase"] == "ROB" else 0
    if not prev:
        events.append([-1, "DEAL", "", 0])
    elif prev["phase"] == "SWAP":
        events = [[s, *a] for s, a in enumerate(acts)]
    elif prev["phase"] == "SEA":
        who = prev["actor"]
        events.append([who, "TAKE" if acts[who][0] == "TAKE" else "DECLINE", *acts[who][1:]])
    elif prev["phase"] == "ROB" and not any(d[0] == "HU" for d in acts):
        who = prev["actor"]
        src = prev.get("offerFrom", -1)
        if src >= 0:
            claimed = rivers[src].pop()
            events.append([who, "OPEN " + CODES[claimed], "", 0])
        else:
            events.append([who, "UPGRADE " + CODES[prev["tile"]], "", 0])
    for e in frame["events"]:
        who, action = e.split(" ", 1)
        if who in ("BIRD", "DICE"):
            if who == "DICE":
                die = int(action)
            events.append([-1, e, "", 0])
            continue
        s = int(who)
        if action.startswith("PLAY "):
            rivers[s].append(CODES.index(action.split()[1]))
        elif action.startswith("SHOW"):
            action = "SHOW"
        elif phase == "ROB" and action.startswith(("GANG ", "BU ", "OPEN ")):
            # The offered tile stays in the river/hand until robbing is resolved.
            if prev["phase"] == "PLAY":
                offer_from = prev["actor"]
            action = "OFFER " + CODES[seats[actor]["tile"]]
        elif action.startswith(("PENG", "CHI ", "GANG ", "BU ", "OPEN ")) and prev["phase"] == "PLAY":
            claimed = rivers[prev["actor"]].pop()
            if action == "PENG":
                action += " " + CODES[claimed]
        if action.startswith("HU ") and prev["phase"] in ("DRAW", "BLOOM"):
            action = action.replace("HU ", "SELF ")
        events.append([s, action, *acts[s][1:]])
    if first:
        # The dealer's 14th tile is already in the initial hand.
        events.append([actor, "FIRST", "", 0])
    elif phase == "DRAW":
        events.append([actor, "DRAW " + CODES[seats[actor]["tile"]], "", 0])
    elif phase == "SEA":
        events.append([actor, "SEA", "", 0])
    elif phase == "CANNON":
        events.append([actor, "CANNON", "", 0])
    if not events:
        events.append([-1, "END", "", 0])

    front = prev["front"] if prev else int(gold)
    reserve = prev["reserve"] if prev else (0 if gold else 56 - frame["left"])
    if any(e[1].startswith("BIRD ") for e in events):
        reserve = 0
    tail = any(e[1].startswith(("BU ", "OPEN ", "GANG ", "UPGRADE ")) for e in events)
    left = frame["left"]
    extra = {}
    if gold:
        # Public positions only. A dice-selected pair can leave a gap in the wall.
        slots = prev["slots"].copy() if prev else list(range(1, 56))
        extra.update(slots=slots, die=die, offerFrom=offer_from)
        if phase == "BLOOM":
            if not 1 <= die <= len(slots) // 2:
                raise ValueError("开杠骰子与余牌不符")
            i = len(slots) - 2 * die
            extra["pairSlots"] = [slots[i+1], slots[i]]
            pair = next(e[1] for e in events if e[1].startswith("PAIR "))
            extra["pair"] = [CODES.index(t) for t in pair.split()[1:]]
            del slots[i:i+2]
        elif phase == "CANNON":
            extra["pair"] = prev["pair"]
        if phase == "DRAW" and not first:
            extra["drawSlot"] = slots.pop(-1 if tail else 0)
        if len(slots) != left:
            raise ValueError("裁判与牌墙余量不符")
        for _, action, *_ in events:
            if action.startswith("BIRD ") and slots:
                n = len(action.split()) - 1
                extra["birdSlots"] = slots[:n]
                del slots[:n]
                left -= n
        front = slots[0] if slots else 56
    elif phase == "DRAW" and not tail:
        front += 1
    return {
        **extra,
        "claimed": claimed,
        "front": front,
        "reserve": reserve,
        "phase": phase,
        "actor": actor,
        "tile": seats[actor]["tile"] if phase in ("DRAW", "PLAY", "ROB") else -1,
        "left": left,
        "events": events,
        "done": phase == "END",
        "hands": [tiles(p["hand"]) for p in seats],
        "shown": [tiles(p["shown"]) for p in seats],
        "packs": [p["packs"] for p in seats],
        "rivers": rivers,
        "out": [bool(p["out"]) for p in seats],
        "lack": [p["lack"] for p in seats],
        "scores": [p["score"] for p in seats],
        "ledger": frame["ledger"],
    }


def separate_draw(board):
    # LACK, a kong, or a blood-battle win may include the next draw in the
    # same C++ transition. Keep the draw private until the next viewer step.
    if (board["phase"] != "DRAW" or len(board["events"]) == 1
            or board["events"][-1][1] == "FIRST"):
        return None
    before = deepcopy(board)
    before["events"].pop()
    if "drawSlot" in before:
        before["slots"].append(before.pop("drawSlot"))
        before["slots"].sort()
        before["front"] = before["slots"][0]
    elif not any(
        e[1].startswith(("BU ", "OPEN ", "GANG ", "UPGRADE ")) for e in before["events"]
    ):
        before["front"] -= 1
    before["hands"][board["actor"]].remove(board["tile"])
    before.update(phase="BETWEEN", left=board["left"] + 1, tile=-1, actor=-1)
    board["events"] = board["events"][-1:]
    board["claimed"] = -1
    return before


def restrict(board, seat):
    if seat < 0:
        return board
    result = board.copy()
    result["hands"] = [
        hand
        if s == seat
        else board["shown"][s] + [-1] * (len(hand) - len(board["shown"][s]))
        for s, hand in enumerate(board["hands"])
    ]
    if board["phase"] == "DRAW" and board["actor"] != seat:
        result["tile"] = -1
    events = []
    for s, action, reason, us in board["events"]:
        if s != seat:
            if action.startswith(("DRAW ", "SWAP ", "SELF ")):
                action = action.split()[0]
            reason, us = "", 0
        events.append([s, action, reason, us])
    result["events"] = events
    return result


def validate(cfg):
    require(isinstance(cfg, dict), "请设置对战参数")
    rule = cfg.get("rule", "cs-v2")
    if rule == "cs" and cfg.get("version") == "cs-v2":
        rule = "cs-v2"
    require(isinstance(rule, str) and rule in VERSIONS, "请选择长沙或四川")
    require(cfg.get("version", VERSIONS[rule]) == VERSIONS[rule], "桌规版本不符")
    players = cfg.get("players", CS2_DEFAULTS if rule == "cs-v2" else DEFAULTS)
    require(
        isinstance(players, list)
        and len(players) == 4
        and players.count("human") <= 1
        and all(p in POLICIES for p in players),
        "需要四个座位，最多一人上桌",
    )
    require(rule == "cs-v2" or "CS2" not in players, "CS2 仅支持长沙 cs-v2")
    require(rule == "sc" or "B15" not in players, "B15 当前仅支持四川血战到底")
    require(rule == "sc" or "ONNX" not in players, "外部模型仅用于四川血战到底")
    count, seed = cfg.get("count"), cfg.get("seed")
    require(type(count) is int and 1 <= count <= 100, "请输入 1–100 盘")
    require(
        seed is None or type(seed) is int and 0 <= seed < 2**31, "种子范围 0–2147483647"
    )
    require(type(cfg.get("rotate")) is bool, "座次无效")
    return {
        "rule": rule,
        "version": VERSIONS[rule],
        "players": players.copy(),
        "count": count,
        "rotate": cfg["rotate"],
        "seed": secrets.randbits(31) if seed is None else seed,
        "custom": seed is not None,
    }


def summary(game):
    b = game["frames"][-1]
    wins = [0] * 4
    losses = [0] * 4
    # A self-draw may have three payers. One discard may pay multiple
    # winners, and a player can deal in several times in a blood battle.
    paid = 0
    for board in game["frames"]:
        payers = set()
        for src, dst, _, kind in board["ledger"][paid:]:
            if kind in ("HU", "ROB"):
                payers.add(src)
        paid = len(board["ledger"])
        for src in payers:
            losses[src] += 1
        for s, action, _, _ in board["events"]:
            if action.startswith(("HU ", "SELF ")):
                wins[s] += 1
    return {
        "order": game["order"],
        "scores": b["scores"],
        "wins": wins,
        "losses": losses,
        "assisted": game["assisted"],
    }


class Tables:
    def __init__(self, folder, binary, upstream=None):
        self.binary = Path(binary)
        self.local_policies = ["base", "B10", "B11"]
        if self.binary.is_file():
            # Existing build directories can contain an older judge.
            probe = subprocess.run(
                [self.binary, "--policies"], input="", text=True, capture_output=True, timeout=5, check=False
            )
            if probe.returncode == 0:
                supported = probe.stdout.split()
                self.local_policies.extend(p for p in ("B12", "B13", "B14", "B15", "CS2") if p in supported)
        self.path = Path(folder) / "tables.sqlite"
        self.lock = threading.Lock()
        self.agents = {}
        self.previews = {}
        self.upstream = (
            Path(upstream)
            if upstream
            else ROOT.parent / "build/external-src/mahjong_AI"
        )
        self.problem = "外部模型文件未安装"
        self.model = None
        if (self.upstream / "models/chuanma.onnx").is_file():
            try:
                from external.sichuan import Sichuan

                self.model = Sichuan(self.upstream)
                self.problem = ""
            except ImportError:
                self.problem = "需用已安装 ONNX Runtime 的 Python 启动服务"
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                self.problem = "四川模型核验未通过，请检查固定版本和权重"
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS matches(id TEXT PRIMARY KEY, stamp REAL, data TEXT);
                CREATE TABLE IF NOT EXISTS games(id TEXT, num INTEGER, data BLOB, PRIMARY KEY(id,num));
            """)

    def _external(self, key, game, seat):
        # The model is shared; each seat owns a separate exchange and river history.
        from copy import copy

        require(self.model is not None, self.problem)
        model, progress = self.agents.pop(key, (copy(self.model), -1))
        history = game["observations"][seat]
        if progress != len(history):
            model.reset()
            for view in history:
                model.choose(view)
        view = own_view(dict(game["raw"], step=len(game["moves"])), seat)
        start = time.perf_counter_ns()
        action = model.choose(view)
        us = (time.perf_counter_ns() - start) // 1000
        require(action in view["legal"], "模型给出非法动作，已暂停")
        history.append(view)
        if len(self.agents) >= 8:
            self.agents.pop(next(iter(self.agents)))
        self.agents[key] = (model, len(history))
        return action, us

    def preview(self, rule):
        require(rule in VERSIONS, "请选择玩法")
        if rule in self.previews:
            return self.previews[rule]
        if rule == "cs-v2":
            require("CS2" in self.local_policies, "请更新本机长沙裁判")
            cards, moves = wall(42), []
            board = present(None, judge(self.binary, rule, cards, moves))
            for _ in range(12):
                if board["done"]:
                    break
                step = judge(self.binary, rule, cards, moves, ["@" + p for p in CS2_DEFAULTS])
                moves.append([d[0] for d in step["decisions"]])
                board = present(board, step)
            self.previews[rule] = board
            return board
        record = json.loads((ROOT / "fixtures/regional" / (rule + ".json")).read_text())
        moves = record["moves"]
        board = present(None, judge(self.binary, rule, record["wall"], []))
        for i, move in enumerate(moves[: 32 if rule == "cs" else 31]):
            board = present(
                board, judge(self.binary, rule, record["wall"], moves[:i], move)
            )
        self.previews[rule] = board
        return board

    def request(self, body):
        require(isinstance(body, dict), "请求格式无效")
        if body.get("op") == "preview":
            return self.preview(body.get("rule"))
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return self._request(db, body)

    def _request(self, db, body):
        op = body.get("op")
        if op == "list":
            items = []
            for key, stamp, data in db.execute(
                "SELECT * FROM matches ORDER BY stamp DESC"
            ):
                m = json.loads(data)
                items.append(
                    {
                        "id": key,
                        "stamp": stamp,
                        "rule": m["cfg"]["rule"],
                        "count": m["cfg"]["count"],
                        "human": "human" in m["cfg"]["players"],
                        "num": m["num"],
                        "finished": len(m["results"]),
                    }
                )
            return {
                "items": items,
                "modelError": self.problem,
                "available": self.binary.is_file(),
                "policies": self.local_policies,
            }
        if op == "new":
            cfg = validate(body.get("config"))
            require(cfg["rule"] != "cs-v2" or "CS2" in self.local_policies, "请更新本机长沙裁判")
            for policy in ("B12", "B13", "B14", "B15", "CS2"):
                if policy in cfg["players"]:
                    require(
                        policy in self.local_policies,
                        f"请重新构建 region_exam 并重启竞技场以使用 {policy}",
                    )
            if "ONNX" in cfg["players"]:
                require(self.model is not None, self.problem)
            key = uuid4().hex
            m = {"cfg": cfg, "num": 0, "results": []}
        else:
            key = body.get("id")
            require(isinstance(key, str), "请选择一场对战")
            row = db.execute("SELECT data FROM matches WHERE id=?", (key,)).fetchone()
            require(row, "对战不存在或已删除")
            m = json.loads(row[0])
            cfg = m["cfg"]
            if op == "delete":
                for table in ("matches", "games"):
                    db.execute(f"DELETE FROM {table} WHERE id=?", (key,))
                self.agents = {k: v for k, v in self.agents.items() if k[0] != key}
                return {"deleted": True}
            require(op in ("load", "step", "hint", "next"), "未知牌桌操作")
        num = body.get("num", m["num"]) if op != "new" else 0
        require(type(num) is int and 0 <= num <= m["num"], "盘号无效")
        if op == "next":
            require(
                "num" in body
                and num == m["num"]
                and len(m["results"]) == num + 1 < cfg["count"],
                "请先完成当前盘或重新载入",
            )
            num += 1
            m["num"] = num
        cards = wall(cfg["seed"] + num)
        if op in ("new", "next"):
            order = [(s - num) % 4 if cfg["rotate"] else s for s in range(4)]
            raw = judge(self.binary, cfg["rule"], cards, [])
            g = {
                "raw": raw,
                "frames": [present(None, raw)],
                "order": order,
                "moves": [],
                "pending": None,
                "observations": [[] for _ in range(4)],
                "assisted": False,
                "hint": None,
            }
        else:
            row = db.execute(
                "SELECT data FROM games WHERE id=? AND num=?", (key, num)
            ).fetchone()
            require(row, "未找到本盘")
            g = json.loads(zlib.decompress(row[0]))
        players = [cfg["players"][p] for p in g["order"]]
        me = players.index("human") if "human" in players else -1
        frames = g["frames"]
        if op in ("step", "hint"):
            require(
                "num" in body
                and num == m["num"]
                and not frames[-1]["done"]
                and body.get("at") == len(frames) - 1,
                "进度已变化，请重新载入",
            )
            legal = self._legal(g, me)
            if op == "hint":
                require(legal, "还没有需要选择的动作")
                hint = "CS2" if cfg["rule"] == "cs-v2" else "B11"
                choices = ["@" + hint if s == me else "PASS" for s in range(4)]
                d = judge(self.binary, cfg["rule"], cards, g["moves"], choices, True)
                g["hint"] = d["decisions"][me][:2]
                g["assisted"] = True
            else:
                action = body.get("action")
                require(
                    action in legal if legal else action is None,
                    "请从当前合法动作中选择",
                )
                if g["pending"]:
                    frames.append(g["pending"])
                    g["pending"] = None
                else:
                    commands = []
                    times = {}
                    for s, p in enumerate(players):
                        if p == "ONNX":
                            a, times[s] = self._external((key, num, s), g, s)
                        elif p == "human":
                            a = action or "PASS"
                        else:
                            a = "@" + p
                        commands.append(a)
                    raw = judge(self.binary, cfg["rule"], cards, g["moves"], commands)
                    for s in range(4):
                        if players[s] in ("human", "ONNX"):
                            raw["decisions"][s][2] = times.get(s, 0)
                    g["moves"].append([d[0] for d in raw["decisions"]])
                    g["raw"] = raw
                    b = present(frames[-1], raw)
                    before = separate_draw(b)
                    if before:
                        g["pending"] = b
                    frames.append(before or b)
                g["hint"] = None
                if frames[-1]["done"]:
                    m["results"].append(summary(g))
                    # Finished hands replay from snapshots alone.
                    for field in ("raw", "observations", "moves"):
                        g.pop(field)
                    self.agents = {k: v for k, v in self.agents.items() if k[0] != key}
        if op != "load":
            db.execute(
                "INSERT OR REPLACE INTO games VALUES (?,?,?)",
                (
                    key,
                    num,
                    zlib.compress(json.dumps(g, ensure_ascii=False).encode(), 1),
                ),
            )
            db.execute(
                "INSERT OR REPLACE INTO matches VALUES (?,?,?)",
                (key, time.time(), json.dumps(m)),
            )
        done = frames[-1]["done"]
        mask = me if not done else -1
        safe = cfg.copy()
        safe.setdefault("version", VERSIONS[cfg["rule"]])
        if me >= 0 and not cfg["custom"] and len(m["results"]) < cfg["count"]:
            safe.pop("seed")
        full = op not in ("step", "hint") or done
        return {
            "id": key,
            "config": safe,
            "num": num,
            "current": m["num"],
            "order": g["order"],
            "me": me,
            "frames": [restrict(f, mask) for f in (frames if full else frames[-1:])],
            "full": full,
            "at": len(frames) - 1,
            "results": m["results"],
            "legal": self._legal(g, me),
            "assisted": g["assisted"],
            "hint": g["hint"],
            "hintPolicy": "CS2" if cfg["rule"] == "cs-v2" else "B11",
        }

    @staticmethod
    def _legal(g, me):
        if me < 0 or g["pending"] or g["frames"][-1]["done"]:
            return []
        legal = g["raw"]["players"][me]["legal"]
        return [] if legal == ["PASS"] else legal

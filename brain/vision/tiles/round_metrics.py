"""V06 post-hoc diagnostics. Track numbers are never equated to studio tile IDs."""

import math
from collections import Counter, defaultdict

import cv2
import numpy as np
from evaluate import match, ratio
from regions import SEATS
from tracking import HOLD

AREAS = {
    "hand": "手牌",
    "river": "牌河",
    "meld": "副露",
    "wall": "牌墙",
    "flight": "移动中",
    "moving": "移动中",
    "unknown": "区域未知",
    "bird": "鸟牌",
    "swap": "换牌",
    "rob": "抢杠",
}
MELDS = ("CHI", "PENG", "GANG", "BU", "OPEN", "UPGRADE")
LABELS = {
    "PLAY": "打牌",
    "DRAW": "摸牌",
    "SORT": "理牌",
    "END": "摊牌",
    "PENG": "碰",
    "CHI": "吃",
    "GANG": "杠",
    "BU": "补",
    "OPEN": "开杠",
    "UPGRADE": "补杠",
    "HU": "和牌",
    "SELF": "自摸",
    "SHOW": "亮牌",
    "LACK": "定缺",
    "SWAP": "换三张",
    "BIRD": "鸟牌",
    "ROB": "抢杠",
    "OFFER": "待补杠",
}


def side(seat, viewer):
    return (seat - viewer) % 4 if seat >= 0 else None


def name(code):
    return code[1] + {"W": "万", "B": "筒", "T": "条"}[code[0]] if code else "未知"


def place(seat, zone):
    return (SEATS[seat] if seat is not None else "") + AREAS.get(zone, zone)


def describe(t, hide=False):
    if t is None:
        return "无匹配框"
    face = "牌背" if t["surface"] == "back" else "未展示" if hide else name(t["code"])
    return place(t["seat"], t["zone"]) + " · " + face


def clear(t):
    return (
        t["in_frame"] == 80
        and t["visible"] >= 64
        and cv2.contourArea(np.float32(t["quad_px"])) >= 320
    )


class Cases:
    def __init__(self):
        self.rows = []

    def add(self, kind, frame, expected, observed, actual=None, pred=None, **data):
        item = dict(
            kind=kind, frame=frame, expected=expected, observed=observed, **data
        )
        if actual is not None and actual["visible"]:
            item["refBox"] = actual["quad_px"]
        if pred is not None:
            item.update(box=pred["quad"], track=pred["id"])
        self.rows.append(item)


class Vision:
    def __init__(self, cases):
        self.cases = cases
        self.counts = Counter(
            clear=0,
            right=0,
            wrong=0,
            miss=0,
            rejected=0,
            back_named=0,
            private_named=0,
            clear_hands=0,
            exact_hands=0,
            occluded_returns=0,
            occluded_resumed=0,
            offscreen_returns=0,
            offscreen_resumed=0,
        )
        self.by = defaultdict(Counter)
        self.last = {}
        self.standing = {}
        self.gap = {}
        self.known = {}
        self.transfers = []
        self.first_hand = None

    def identity(self, f, ms, seg, t, p, hidden):
        k = t["id"]
        c = self.counts
        if t["visible"] < 24 or t["surface"] == "edge":
            if k in self.last:
                # A full exit takes precedence over a partial occlusion at the edge.
                if not t["in_frame"]:
                    self.gap[k] = "offscreen"
                elif t["surface"] != "edge" and t["visible"] < t["in_frame"]:
                    self.gap.setdefault(k, "occluded")
            return
        c["observable"] += 1
        marker = (seg, p["id"]) if p else None
        cause = self.gap.pop(k, None)
        previous = self.last.get(k)
        if previous is not None:
            start, old, old_ms, zone = previous
            if cause and ms - old_ms <= HOLD:
                c[cause + "_returns"] += 1
                c[cause + "_resumed"] += int(marker == old)
                if marker != old:
                    self.cases.add(
                        "lost_" + cause,
                        f,
                        f"第 {start} 帧 · 编号 {old[1]}",
                        f"编号 {marker[1]}" if marker else "重现时漏检",
                        t,
                        p,
                        previous=start,
                    )
            if start + 1 == f and p:
                c["adjacent"] += 1
                c["kept"] += int(marker == old)
                if marker != old:
                    self.cases.add(
                        "id_switch",
                        f,
                        f"第 {start} 帧 · 编号 {old[1]}",
                        f"编号 {marker[1]}",
                        t,
                        p,
                        previous=start,
                    )
                if "flight" in (zone, t["zone"]):
                    c["moving_pairs"] += 1
                    c["moving_kept"] += int(marker == old)
        if not p:
            # A lost observation on return cannot seed another recovery trial.
            if cause:
                self.last.pop(k, None)
            return
        c["matched_observable"] += 1
        self.last[k] = (f, marker, ms, t["zone"])
        if t["zone"] in ("river", "meld", "hand", "wall") and t["visible"] >= 48:
            if k in self.standing:
                z, old, start = self.standing[k]
                if z != t["zone"]:
                    c["transfers"] += 1
                    c["transfer_kept"] += int(marker == old)
                    self.transfers.append(
                        {
                            "start": start,
                            "frame": f,
                            "before": z,
                            "after": t["zone"],
                            "kept": marker == old,
                        }
                    )
                    if marker != old:
                        self.cases.add(
                            "lost_transfer",
                            f,
                            f"{AREAS[z]} · 编号 {old[1]}",
                            f"{AREAS[t['zone']]} · 编号 {p['id']}",
                            t,
                            p,
                            previous=start,
                        )
            self.standing[k] = (t["zone"], marker, f)
        if (
            not hidden
            and t["zone"] in ("river", "meld")
            and t["zone"] == p["zone"]
            and t["seat"] == p["seat"]
            and t["code"] == p["code"]
        ):
            self.known[k, t["zone"]] = (marker, f)

    def step(self, truth, row):
        f = row["frame"]
        c = self.counts
        c.update(frames=1, outputs=len(row["tiles"]), resets=int(row["reset"]))
        refs = [
            dict(t, quad=t["quad_px"])
            for t in truth
            if t["visible"] and t["surface"] != "edge"
        ]
        pairs = match(refs, row["tiles"])
        links = {refs[i]["id"]: row["tiles"][j] for i, j in pairs.items()}
        used = set(pairs.values())
        c["matched"] += len(pairs)
        for j, p in enumerate(row["tiles"]):
            if j not in used:
                c["unmatched"] += 1
                c["unmatched_named"] += int(bool(p["code"]))
                self.cases.add("unmatched", f, "无匹配标注", describe(p), pred=p)
        for t in truth:
            p = links.get(t["id"])
            private = t["zone"] == "hand" and t["seat"] != 0
            hidden = private or t["surface"] != "face" or t["zone"] == "wall"
            self.identity(f, row["t_ms"], row["segment"], t, p, hidden)
            if not t["in_frame"]:
                c["offscreen"] += 1
                continue
            if not t["visible"]:
                c["covered"] += 1
                continue
            if hidden and p and p["code"]:
                error = "back_named" if t["surface"] == "back" else "private_named"
                c[error] += 1
                self.cases.add(
                    error,
                    f,
                    describe(t, True),
                    "报出牌种 · " + place(p["seat"], p["zone"]),
                    t,
                    p,
                )
            if t["in_frame"] != 80:
                c["cropped"] += 1
                c["cropped_named"] += int(bool(p and p["code"]))
            elif 24 <= t["visible"] < 64:
                c["occluded"] += 1
                c["occluded_named"] += int(bool(p and p["code"]))
                c["occluded_flagged"] += int(bool(p and p["state"] == "occluded"))
            if not clear(t) or t["surface"] == "edge":
                continue
            if t["zone"] in ("hand", "river", "meld", "wall"):
                zone = "other_hand" if private else t["zone"]
                valid = bool(p and (t["zone"], t["seat"]) == (p["zone"], p["seat"]))
                for group in (c, self.by["area_" + zone]):
                    group["zones"] += 1
                    group["located"] += int(valid)
                    group["found"] += int(bool(p))
                if p and not valid:
                    self.cases.add(
                        "wrong_region",
                        f,
                        place(t["seat"], t["zone"]),
                        place(p["seat"], p["zone"]),
                        t,
                        p,
                    )
            if t["surface"] == "back":
                c["backs"] += 1
                c["back_detected"] += int(bool(p and p["surface"] == "back"))
            if hidden:
                continue
            outcome = (
                "miss"
                if not p
                else "rejected"
                if not p["code"]
                else "right"
                if p["code"] == t["code"]
                else "wrong"
            )
            for part in (c, self.by[t["code"]], self.by["area_" + t["zone"]]):
                part["clear"] += 1
                part[outcome] += 1
            if outcome != "right":
                self.cases.add(outcome, f, describe(t), describe(p), t, p)
        own = [t for t in truth if t["zone"] == "hand" and t["seat"] == 0]
        if len(own) in (13, 14) and all(
            clear(t) and t["surface"] == "face" for t in own
        ):
            got = [p for p in row["tiles"] if p["zone"] == "hand" and p["seat"] == 0]
            c["clear_hands"] += 1
            exact = Counter(t["code"] for t in own) == Counter(p["code"] for p in got)
            c["exact_hands"] += int(exact)
            if exact and self.first_hand is None:
                self.first_hand = f
        return links

    def result(self):
        c = self.counts
        return {
            "counts": c,
            "by_group": self.by,
            "first_exact_clear_hand": self.first_hand,
            "recall": ratio(c["clear"] - c["miss"], c["clear"]),
            "named_accuracy": ratio(c["right"], c["right"] + c["wrong"]),
            "end_to_end": ratio(c["right"], c["clear"]),
            "located": ratio(c["located"], c["zones"]),
            "transfers": self.transfers,
        }


def checkpoints(actions, fps, n):
    """Allow 600 ms for settling, capped at the last frame before the next action."""
    result = {}
    for i, a in enumerate(actions):
        if a["action"] not in LABELS or a["end"] < 0:
            continue
        stop = actions[i + 1]["time"] if i + 1 < len(actions) else n / fps
        f = min(n - 1, math.floor((a["end"] + 0.6) * fps), math.ceil(stop * fps) - 1)
        if f / fps >= a["end"]:
            result[f] = a
    return result


def bag(tiles):
    return Counter(
        (t["zone"], t["seat"], t["code"])
        for t in tiles
        if t["zone"] in ("river", "meld") or (t["zone"] == "hand" and t["seat"] == 0)
    )


def show(b):
    return (
        "、".join(
            place(s, z) + name(k) + (f"×{n}" if n > 1 else "")
            for (z, s, k), n in sorted(b.items())
        )
        or "无"
    )


def score_state(expected, observed):
    counts = Counter(checkpoints=1, exact=int(expected == observed))
    for z in ("hand", "river", "meld", "public"):
        zones = ("river", "meld") if z == "public" else (z,)
        a = Counter({k: v for k, v in expected.items() if k[0] in zones})
        b = Counter({k: v for k, v in observed.items() if k[0] in zones})
        if a:
            counts[z + "_points"] += 1
            counts[z + "_exact"] += int(a == b)
        counts[z + "_truth"] += a.total()
        counts[z + "_correct"] += (a & b).total()
        counts[z + "_missing"] += (a - b).total()
        counts[z + "_excess"] += (b - a).total()
    return counts


def claim(a, viewer, truth, expected, observed, known):
    target = side(a["seat"], viewer)
    source = side(a["source"], viewer)
    k = a["tiles"][0]
    code = truth[k]["code"]
    pack = Counter(("meld", target, truth[j]["code"]) for j in a["tiles"])
    # Demand all accumulated copies to avoid matching an earlier identical meld.
    restored = all(observed[key] == expected[key] for key in pack)
    left = observed["river", source, code] - expected["river", source, code]
    river = known.get((k, "river"))
    meld = known.get((k, "meld"))
    connected = bool(river and meld and river[0] == meld[0] and river[1] < meld[1])
    return {
        "source": source,
        "seat": target,
        "code": code,
        "action": a["action"],
        "meld_complete": restored,
        "extra_in_river": max(0, left),
        "source_observed": bool(river),
        "identity_linked": connected,
    }

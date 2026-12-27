"""V17 evidence checks, run offline on sealed observations only."""

from action_memory import key, readable
from landings import centre
from packs import alignment
from reconcile_audit import require
from recovery_audit import sight
from recovery_hand import continuous
from river_map import project, view

FEATURES = ("transfer", "faces", "departure", "returns", "landing", "crossing")


def named(rows, ref):
    t = sight(rows, ref["frame"], ref["id"])
    require(
        readable(t) and key(t) == key(ref) and rows[ref["frame"]]["t_ms"] == ref["ms"],
        "引用的牌名、位置或时间与历史观测不符",
    )
    return t


def inspect(rows, source):
    row = rows[-1]
    f = row["frame"]
    notes = []
    for u in row["memory"]["updates"]:
        kind = u["kind"]
        if kind == "transfer_pending":
            first = sight(rows, u["first_frame"], u["id"])
            second = sight(rows, f, u["id"])
            require(
                first["code"] is None
                and second["code"] is None
                and first["seat"] == second["seat"] == u["seat"]
                and (
                    u["unknown"] >= 2
                    or u["approach"] != u["seat"]
                    or u["displacement"] > 1.5
                    and u["neighbors"]
                ),
                "待核对移牌缺少断续或邻牌证据",
            )
        elif kind == "called_set":
            refs = u["arrivals"]
            for v in refs:
                named(rows, v)
            ids = {v["id"] for v in refs}
            first = u["first_frame"]
            require(
                len(ids) == 3
                and u["origin"]["id"] in ids
                and all(
                    key(v) == ("meld", u["seat"], u["origin"]["code"]) for v in refs
                )
                and sum(v["frame"] == first for v in refs) >= 2
                and len(ids & set(u["repeated"])) >= 2
                and alignment([sight(rows, first, i) for i in sorted(ids)]) is not None
                and alignment([sight(rows, f, i) for i in u["repeated"]]) is not None,
                "小牌复核缺少三个独立读数或重复排列",
            )
        elif kind == "face_dispute":
            for v in u["prior"]:
                named(rows, v)
        elif kind == "hand_separated":
            h = u["hand"]
            remaining = [sight(rows, h["frame"], i) for i in h["ids"]]
            require(
                continuous(remaining)
                and all(t["zone"] == "hand" and readable(t) for t in remaining),
                "离手前的剩余手牌没有完整实读",
            )
            for v in u["removed"]:
                named(rows, v)
            require(len(u["positions"]) >= 2, "缺少重复观察")
            for part in u["positions"]:
                line = [sight(rows, part["frame"], i) for i in part["ids"]]
                require(
                    len({t["id"] for t in line}) == 4
                    and alignment(line) is not None
                    and all(
                        t["code"] == u["removed"][0]["code"]
                        and t["zone"] in ("meld", "unknown")
                        for t in line
                    ),
                    "离手位置与登记时的四张牌不符",
                )
        else:
            continue
        notes.append(u)
    for t in row["tiles"]:
        proof = t.get("renewed_river")
        if not proof or proof["matches"][-1]["frame"] != f:
            continue
        origin = proof["origin"]
        named(rows, origin)
        before = view(rows[origin["frame"]])
        for match in proof["matches"]:
            n = match["frame"]
            r = rows[n]
            obj = sight(rows, n, t["id"])
            here = view(r)
            here.cells[t["id"]] = (
                obj["code"],
                origin["seat"],
                *centre(obj, r["size"][0]),
            )
            projection = project(before, origin["id"], here, t["id"])
            require(
                obj["code"] == origin["code"]
                and projection
                and all(match[k] == v for k, v in projection.items()),
                "原位重现缺少独立邻牌",
            )
        notes.append({"kind": "renewed_river", "id": t["id"], "frame": f, **proof})
    for e in row["changes"]:
        if e["kind"] != "discard" or e.get("basis") not in (
            "crossing_landing",
            "visible_landing",
        ):
            continue
        require(e["reported_ms"] == row["t_ms"], "报出时间回填")
        if e["basis"] == "crossing_landing":
            named(rows, e["origin"])
            for p in e["projections"]:
                n = p["landing"]["frame"]
                i = e["id"] if n == f else p["landing"]["id"]
                t = sight(rows, n, i)
                other = sight(rows, n, e["origin"]["id"] if n == f else e["id"])
                require(
                    t["code"] == e["code"]
                    and t["seat"] == e["seat"]
                    and other["code"] is None
                    and len(p["markers"]) >= 6
                    and len(p["flight"]) >= 2,
                    "遮挡后未同时看到独立落点",
                )
        else:
            for n in e["vote_frames"]:
                t = sight(rows, n, e["id"])
                require(
                    t["code"] == e["code"] and t["river_scores"][e["seat"]] >= 0.95,
                    "缺少两次连续的清晰分座观测",
                )
        notes.append({**e, "frame": f, "kind": e["basis"]})
    return notes

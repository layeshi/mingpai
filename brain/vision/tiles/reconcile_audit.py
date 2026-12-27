"""Check V15 sources after prediction. These methods never run in the observer."""

import json
from collections import Counter
from pathlib import Path

from action_memory import key, readable
from blind import verify
from clear_spot import plane, vacant
from evaluate import match
from packs import alignment, pattern
from returning import distance
from river_map import project, view
from river_stay import strong
from round_metrics import bag, side


def require(ok, message):
    if not ok:
        raise ValueError(message)


def visible_entities(frame, row):
    refs = [
        dict(t, quad=t["quad_px"])
        for t in frame["tiles"]
        if t["visible"] and t["surface"] != "edge"
    ]
    return {
        row["tiles"][j]["id"]: refs[k] for k, j in match(refs, row["tiles"]).items()
    }


def verify_change(rows, note):
    """Reproject archived observation points. Never use renderer coordinates here."""
    row = rows[-1]
    require(
        (note["frame"], note["ms"]) == (row["frame"], row["t_ms"]), "局面变化时刻不符"
    )

    def tile(f, i):
        require(0 <= f < len(rows) and rows[f]["segment"] == row["segment"], "证据越段")
        t = next((x for x in rows[f]["tiles"] if x["id"] == i), None)
        require(t is not None, "缺少原始牌框")
        return t

    def source(v):
        t = tile(v["frame"], v["id"])
        require(
            key(v) == key(t) and v["ms"] == rows[v["frame"]]["t_ms"], "位置与原读数不符"
        )
        return t

    kind = note["kind"]
    if kind == "separate_row":
        peers = [source(v) for v in note["arrivals"]]
        require(
            note["first_frame"] < row["frame"]
            and len({t["id"] for t in peers}) == 3
            and all(
                t["zone"] == "meld" and t["seat"] == 0 and t["state"] == "clear"
                for t in peers
            )
            and pattern([t["code"] for t in peers])
            and alignment(peers) is not None
            and tile(row["frame"], note["hand"])["zone"] == "hand",
            "独立副露行的来源不符",
        )
        return
    if kind == "separate_groups":
        ids = set()
        for shape in ("chow", "pung"):
            group = [source(v) for v in note[shape]]
            require(
                all(t["seat"] == note["seat"] and t["zone"] == "meld" for t in group)
                and pattern([t["code"] for t in group]) == shape
                and alignment(group) is not None,
                "同名牌所属分组不符",
            )
            ids.update(t["id"] for t in group)
        require(len(ids) == 6, "两组复用了同一张观测")
        return
    if kind == "brief_arrival":
        origin = note["removed"]
        src = source(origin)
        old = [source(v) for v in note["prior"]]
        peers = [source(v) for v in note["arrivals"]]
        require(
            len(old) == 2
            and strong(old[0])
            and src["zone"] == "river"
            and all(key(t) == key(src) and t["id"] == src["id"] for t in old)
            and 90 <= note["prior"][1]["ms"] - note["prior"][0]["ms"] <= 450
            and len({t["id"] for t in peers}) >= 3
            and all(key(t) == ("meld", note["seat"], src["code"]) for t in peers)
            and all(v["frame"] > origin["frame"] for v in note["arrivals"])
            and note["seat"] != src["seat"]
            and all(
                t["id"] != src["id"] for t in row["tiles"] + row["memory"]["items"]
            ),
            "短时牌河或接收分组证据不符",
        )
        return
    if kind == "edge_read":
        v = source(note["observation"])
        require(
            v["state"] == "small"
            and len(note["support"]) == 3
            and all(source(t)["code"] != v["code"] for t in note["support"])
            and all(t["id"] != v["id"] for t in row["memory"]["items"]),
            "组外存疑牌被计入",
        )
        return
    if kind == "pending_hand_edge":
        v = source(note["observation"])
        require(
            v["zone"] == "hand"
            and v["seat"] == 0
            and note["observation"] in row["memory"]["items"],
            "缺少边缘手牌记录",
        )
        return
    if kind == "hand_arrival":
        f = note["transfer_frame"]
        old = note["removed"]
        new = note["arrivals"]
        held = [source(v) for v in old]
        arrived = [source(v) for v in new]
        names = {v["code"] for v in old + new}
        require(
            len(names) == 1
            and len(held) == 2
            and len(arrived) == 3
            and len({v["id"] for v in old + new}) == 5
            and all(
                t["zone"] == "hand" and t["seat"] == 0 and v["frame"] < f
                for t, v in zip(held, old, strict=True)
            )
            and all(
                t["zone"] == "meld" and t["seat"] == 0 and v["frame"] == row["frame"]
                for t, v in zip(arrived, new, strict=True)
            )
            and alignment(arrived) is not None,
            "手牌与副露整组证据不符",
        )
        require(
            any(
                u["kind"] == "river_to_meld"
                and u["seat"] == 0
                and u["id"] in {v["id"] for v in new}
                and u["code"] in names
                for u in rows[f]["memory"]["updates"]
            ),
            "缺少直接移牌",
        )
        require(
            not {v["id"] for v in old}
            & {v["id"] for v in row["tiles"] + row["memory"]["items"]},
            "已移走手牌仍存在",
        )
        return
    if kind in ("source_vacated", "group_arrival"):
        a = note["origin"]
        first = source(a)
        src = source(note["removed"])
        require(
            first["id"] == src["id"]
            and key(first) == key(src)
            and first["zone"] == "river",
            "原牌不存在",
        )
        require(
            any(
                e["kind"] == "discard" and e["id"] == a["id"]
                for e in rows[a["frame"]]["changes"]
            ),
            "没有见证弃牌",
        )
        require(
            not any(
                e["kind"] == "discard"
                for r in rows[a["frame"] + 1 :]
                for e in r["changes"]
            ),
            "期间又有出牌",
        )
        require(
            not any(
                v["id"] == a["id"] and key(v) == key(a) for v in row["memory"]["items"]
            ),
            "撤销后仍在原位",
        )
        times = set()
        for gap in note.get("vacancy", []):
            f = gap["frame"]
            require(a["frame"] < f <= row["frame"] and f not in times, "空位时序错误")
            times.add(f)
            actual = vacant(plane(rows[f]), plane(rows[a["frame"]]), a["id"])
            require(actual and dict(actual, ms=rows[f]["t_ms"]) == gap, "原位置未空出")
        seen = {}
        repeated = False
        for v in note["arrivals"]:
            t = source(v)
            require(
                v["frame"] > a["frame"]
                and key(t) == ("meld", note["seat"], src["code"])
                and t["seat"] != src["seat"]
                and t["seat"] != 0,
                "接收方来源错误",
            )
            seen.setdefault(v["frame"], set()).add(v["id"])
            repeated |= t.get("consistent_reads", 1) >= 2
        if kind == "group_arrival":
            ids = set(note["receiving"])
            require(
                len(ids) >= 2
                and ids <= seen.get(row["frame"], set())
                and len([f for f in seen if f > note["removed"]["frame"]]) >= 3
                and any(
                    0.65
                    <= distance(
                        tile(row["frame"], i), tile(row["frame"], j), row["size"][0]
                    )
                    <= 2.6
                    for i in ids
                    for j in ids
                    if i < j
                )
                and not any(
                    v["id"] == src["id"] and v["zone"] == "river" for v in row["tiles"]
                ),
                "接收方连续可见的同组牌不足",
            )
        elif note["basis"] == "empty_source":
            require(
                len(times) >= 2 and (len(seen) >= 2 or repeated), "空位和接收证据不足"
            )
        else:
            mask = tile(note["mask_frame"], src["id"])
            require(
                note["basis"] == "exposed_pair"
                and len(seen) >= 3
                and max(map(len, seen.values())) >= 2
                and mask["zone"] == "river"
                and mask["state"] in ("uncertain", "occluded")
                and not mask["code"],
                "遮挡或双牌证据缺失",
            )
        return
    t = source(note["observation"])
    if kind == "river_reaffirmed":
        a = source(note["origin"])
        frames = note["frames"]
        require(
            len(frames) >= 5
            and frames == sorted(set(frames))
            and frames[-1] == row["frame"]
            and a["id"] == t["id"]
            and key(a) == key(t)
            and all(
                strong(tile(f, t["id"])) and key(tile(f, t["id"])) == key(a)
                for f in frames
            )
            and any(
                e["kind"] == "discard" and e["id"] == t["id"]
                for e in rows[note["origin"]["frame"]]["changes"]
            ),
            "重现的牌河缺少原出牌或连续读数",
        )
    elif kind == "pack_overlap":
        original = tile(note["reference_frame"], note["reference_id"])
        require(
            key(original) == ("meld", 0, t["code"])
            and t["zone"] == "hand"
            and len(set(note["support"])) >= 3
            and note["anchor"] in note["support"]
            and tile(note["frame"], note["anchor"])["zone"] == "meld",
            "副露行证据不足",
        )
        require(
            not any(
                v["id"] == t["id"] and v["zone"] == "hand"
                for v in row["memory"]["items"]
            ),
            "重叠牌仍在手牌",
        )
    elif kind == "occupied_river":
        a = note["origin"]
        source(a)
        require(len({u["frame"] for u in note["references"]}) >= 2, "原落点证据不足")
        for ref in note["references"]:
            f = ref["frame"]
            check = project(view(rows[f]), a["id"], view(row), t["id"])
            require(
                check and dict(check, frame=f, ms=rows[f]["t_ms"]) == ref,
                "牌河投影不符",
            )
    elif kind == "isolated_meld":
        require(
            len(note["support"]) >= 3
            and all(
                tile(note["frame"], i)["seat"] == t["seat"] for i in note["support"]
            ),
            "同席参照不足",
        )
    elif kind == "source_restored":
        require(key(source(note["removed"])) == key(t), "恢复区域错误")


POSITION_FLAGS = (
    "called_face",
    "called_peers",
    "held_location",
    "prior_pack",
    "paired_position",
)
NEW_KINDS = {
    "edge_read",
    "brief_arrival",
    "pending_hand_edge",
    "separate_groups",
    "separate_row",
    "occupied_river",
    "isolated_meld",
    "pack_overlap",
    "source_vacated",
    "source_restored",
    "river_reaffirmed",
    "group_arrival",
    "hand_arrival",
}
RECHECK_PLAYS = {
    "moving_seat",
    "returning_neighbour",
    "pair_checked",
    "seat_after_turn",
    "count_increase",
    "released_copy",
    "changed_read",
    "hand_pan",
}
NEW_PLAYS = {"claim_seat", "carried_copy", "interrupted_read"} | RECHECK_PLAYS


def observed(history, f, i):
    require(
        0 <= f < len(history) and history[f]["segment"] == history[-1]["segment"],
        "证据帧越段",
    )
    t = next((t for t in history[f]["tiles"] if t["id"] == i), None)
    require(t is not None, "未找到引用的观测")
    return t


def verify_play(history, e):
    row = history[-1]
    f = row["frame"]
    i = e["id"]
    now = observed(history, f, i)
    expected = ("river", e["seat"], e["code"])
    require(
        key(now) == expected and e["t_ms"] == e["reported_ms"] == row["t_ms"],
        "落点或报告时刻不符",
    )
    if e["basis"] == "moving_seat":
        a, b = e["vote_frames"]
        require(
            a < b < f
            and observed(history, a, i)["river_scores"][e["seat"]] >= 0.95
            and observed(history, b, i)["river_scores"][e["seat"]] >= 0.6
            and all(observed(history, n, i)["code"] == e["code"] for n in (a, b)),
            "转头前票数不符",
        )
        return
    if e["basis"] == "returning_neighbour":
        old = e["origin"]
        n = e["support_frame"]
        first = observed(history, n, i)
        other = observed(history, n, e["sibling"])
        require(
            old["frame"] < n < f
            and key(observed(history, old["frame"], old["id"]))
            == key(old)
            == key(other)
            and first["seen"] == 1
            and key(first) == expected
            and strong(first)
            and strong(other)
            and first["id"] != other["id"],
            "重现牌与新弃牌未分开",
        )
        return
    if e["basis"] == "pair_checked":
        require(
            e["proposal_frame"] < f
            and observed(history, e["proposal_frame"], i).get("pending_landing"),
            "没有待复核的前帧",
        )
        return
    if e["basis"] == "seat_after_turn":
        votes = e["vote_frames"]
        require(
            len(votes) == 2
            and e["proposal_frame"] <= votes[0] < votes[1] == f
            and all(
                observed(history, n, i)["river_scores"][e["seat"]] >= 0.92
                and observed(history, n, i)["code"] == e["code"]
                for n in votes
            ),
            "重判落座证据不足",
        )
        return
    first = e["support_frame"]
    a = observed(history, first, i)
    require(
        first < f and strong(a) and strong(now) and key(a) == expected,
        "缺少前后两次清晰落点",
    )
    if e["basis"] == "count_increase":
        old = e["existing"]
        j = old["id"]
        require(
            i != j
            and key(old) == key(observed(history, old["frame"], j)) == expected
            and all(
                key(observed(history, k, j)) == expected
                and readable(observed(history, k, j))
                for k in (first, f)
            ),
            "同名旧牌没有与新牌同时出现",
        )
    elif e["basis"] == "changed_read":
        old = observed(history, e["prior_frame"], e["prior_id"])
        require(
            e["prior_frame"] < first
            and old["code"] != e["code"]
            and distance(old, a, row["size"][0]) <= 0.48,
            "遮挡后修正位置不符",
        )
    else:
        old = e["held"] if e["basis"] == "hand_pan" else [e["origin"]]
        require(
            all(
                key(observed(history, v["frame"], v["id"]))
                == key(v)
                == ("hand", 0, e["code"])
                and v["frame"] < first
                and history[v["frame"]]["t_ms"] == v["ms"]
                for v in old
            ),
            "缺少手内同名牌",
        )
        if e["basis"] == "hand_pan":
            require(
                len({v["frame"] for v in old}) == 1
                and len({v["id"] for v in old}) >= 2
                and distance(a, now, row["size"][0]) > 2.2,
                "转头前手牌或位移不足",
            )
        else:
            require(
                len(set(e["empty_frames"])) >= 2
                and all(
                    n < first
                    and vacant(plane(history[n]), plane(history[first]), i)
                    and vacant(plane(history[n]), plane(row), i)
                    for n in e["empty_frames"]
                ),
                "没有两处原空位观测",
            )


def verify_renewal(history, t):
    ref = t["renewed_read"]
    origin = ref["origin"]
    a = observed(history, origin["frame"], origin["id"])
    previous = observed(history, ref["previous_frame"], t["id"])
    require(
        ref["previous_frame"] < history[-1]["frame"]
        and key(a) == key(origin) == key(t)
        and previous["code"] == t["code"]
        and all(
            v["river_scores"][t["seat"]] >= 0.95 and v["state"] == "clear"
            for v in (t, previous)
        ),
        "已见牌复核的座位或牌面不符",
    )


def verify_position(history, t, flag):
    row = history[-1]
    link = t[flag]
    if flag in ("called_face", "called_peers"):
        if flag == "called_face":
            prior = link["origin"]
            original = observed(history, prior["frame"], prior["id"])
            require(
                key(original) == key(prior)
                and original["zone"] == "river"
                and original["id"] == t["id"]
                and original["code"] == t["code"],
                "原牌河来源不符",
            )
            ids = link["peers"] + [t["id"]]
        else:
            ids = link["peers"] + [link["anchor"]]
            require(
                t["id"] in ids
                and any(
                    u["kind"] == "river_to_meld"
                    and u["id"] == link["anchor"]
                    and u["seat"] == 0
                    and u["code"] == t["code"]
                    for u in history[link["transfer_frame"]]["memory"]["updates"]
                ),
                "同组观测无直接转移依据",
            )
        group = [observed(history, row["frame"], i) for i in ids]
        require(
            len(set(ids)) == 3
            and pattern([u["code"] for u in group])
            and alignment(group) is not None
            and all(u["zone"] == "meld" and u["seat"] == 0 for u in group),
            "邻牌未形成独立组",
        )
    elif flag == "prior_pack":
        require(
            t.get("region_conflict")
            and not readable(t)
            and any(
                p["pack"] == link and p["seat"] == 0 and p["codes"] == [t["code"]] * 3
                for p in history[-2]["memory"]["packs"]
            ),
            "原分组缺失",
        )
    elif flag == "held_location":
        require(
            key(observed(history, link["frame"], link["id"])) == key(link)
            and not readable(t)
            and link["frame"] < row["frame"],
            "未读到的牌被当作新读数",
        )
    else:
        require(
            link["frame"] <= row["frame"]
            and key(observed(history, link["frame"], link["id"]))
            == key(t)
            == key(link),
            "重现落座缺少来源",
        )


def frame_delta(f, prior, actual, truth, counts, deficits):
    """Record even a one-frame regression outside the action checkpoints."""
    if prior == actual:
        return
    counts["different_frames"] += 1
    removed = prior - actual
    added = actual - prior
    lost = removed & (truth - actual)
    wrong = added & (actual - truth)
    counts["removed"] += removed.total()
    counts["filled"] += (added & (truth - prior)).total()
    counts["fixed_excess"] += (removed & (prior - truth)).total()
    counts["lost"] += lost.total()
    counts["wrong"] += wrong.total()
    if lost or wrong:
        deficits.append(
            [
                f,
                [[*k, v] for k, v in lost.items()],
                [[*k, v] for k, v in wrong.items()],
            ]
        )


def inspect(
    job: Path, previous: Path, current: Path, report, profile="v15", baseline="v14"
):
    """Report regressions even on frames between official action checkpoints."""
    for folder, v in ((previous, baseline), (current, profile)):
        require(verify(job / "video.mp4", folder)["profile"] == v, "观察版本错误")
    seed, viewer = report["seed"], report["viewer"]
    decisions = {
        (e["pred"]["frame"], e["pred"]["id"]): e["outcome"]
        for e in report["discards"]["rows"]
        if "pred" in e
    }
    history = []
    events = []
    counts = Counter()
    deficits = []
    with (
        (previous / "tracks.jsonl").open() as older,
        (current / "tracks.jsonl").open() as newer,
        (job / "frames.jsonl").open() as labels,
    ):
        for f, (a, b, c) in enumerate(zip(older, newer, labels, strict=True)):
            old, row = json.loads(a), json.loads(b)
            history.append(row)
            require(old["frame"] == row["frame"] == f, "逐帧错位")
            prior = bag(old["memory"]["items"])
            actual = bag(row["memory"]["items"])
            changes = [u for u in row["memory"]["updates"] if u["kind"] in NEW_KINDS]
            flags = [
                t
                for t in row["tiles"]
                if t.get("group_support")
                or t.get("renewed_read")
                or any(t.get(k) for k in POSITION_FLAGS)
            ]
            plays = [e for e in row["changes"] if e.get("basis") in NEW_PLAYS]
            flips = [
                r
                for r in row["reviews"]
                if r["reason"] in ("simultaneous_faces", "possible_take", "old_pair")
            ]
            if not (changes or flags or plays or flips or prior != actual):
                continue
            frame = json.loads(c)
            require(frame["frame"] == f, "标注错位")
            truth = bag([dict(v, seat=side(v["seat"], viewer)) for v in frame["tiles"]])
            if prior != actual:
                frame_delta(f, prior, actual, truth, counts, deficits)
            if not (changes or flags or plays or flips):
                continue
            hits = visible_entities(frame, row)

            def mark(kind, i, hits=hits, f=f, **extra):
                target = hits.get(i)
                out = {"frame": f, "kind": kind, "id": i, **extra}
                if target:
                    out.update(
                        entity=target["id"],
                        zone=target["zone"],
                        seat=side(target["seat"], viewer),
                    )
                counts[kind] += 1
                events.append(out)

            for note in changes:
                verify_change(history, note)
                if note["kind"] == "separate_groups":
                    mark(
                        note["kind"],
                        note["pung"][0]["id"],
                        chow=note["chow"],
                        pung=note["pung"],
                    )
                elif note["kind"] == "separate_row":
                    mark(
                        note["kind"],
                        note["arrivals"][0]["id"],
                        first_frame=note["first_frame"],
                    )
                elif note["kind"] == "brief_arrival":
                    mark(
                        note["kind"], note["arrivals"][0]["id"], origin=note["removed"]
                    )
                elif note["kind"] == "hand_arrival":
                    mark(
                        note["kind"],
                        note["arrivals"][0]["id"],
                        removed=note["removed"],
                        transfer_frame=note["transfer_frame"],
                    )
                elif note["kind"] in ("source_vacated", "group_arrival"):
                    origin = note["removed"]
                    mark(
                        note["kind"],
                        note["arrivals"][-1]["id"],
                        origin=origin,
                        basis=note.get("basis", "group_arrival"),
                        excess_after=actual[key(origin)] - truth[key(origin)],
                    )
                else:
                    mark(note["kind"], note["observation"]["id"])
            for t in flags:
                for flag in POSITION_FLAGS:
                    if t.get(flag):
                        verify_position(history, t, flag)
                        mark(flag, t["id"])
                if not t.get("renewed_read") and not t.get("group_support"):
                    continue
                if t.get("renewed_read"):
                    verify_renewal(history, t)
                    mark(
                        "renewed_read",
                        t["id"],
                        origin=t["renewed_read"]["origin"]["frame"],
                    )
                    continue
                ref = t["group_support"]
                require(
                    any(
                        u["kind"] == "river_to_meld"
                        and u["id"] == t["id"]
                        and u["seat"] == t["seat"]
                        for u in history[ref["transfer_frame"]]["memory"]["updates"]
                    ),
                    "分组来源缺失",
                )
                mark("group_support", t["id"])
            for e in plays:
                i = e["id"]
                require(e["t_ms"] == e["reported_ms"] == row["t_ms"], "出牌事件回填")
                if e["basis"] in RECHECK_PLAYS:
                    verify_play(history, e)
                elif e["basis"] == "claim_seat":
                    require(
                        any(
                            u["kind"] == "river_to_meld" and u["seat"] == e["seat"]
                            for u in history[e["transfer_frame"]]["memory"]["updates"]
                        ),
                        "缺少副露接收座位",
                    )
                    require(
                        len(set(e["vote_frames"])) >= 3
                        and all(
                            any(
                                t["id"] == i
                                and t["code"] == e["code"]
                                and t.get("river_scores", [0] * 4)[e["seat"]] >= 0.6
                                for t in history[n]["tiles"]
                            )
                            for n in e["vote_frames"]
                        ),
                        "多帧落点证据不足",
                    )
                else:
                    early = history[e["support_frame"]]
                    require(
                        len(set(e["empty_frames"]))
                        >= (1 if e["basis"] == "interrupted_read" else 3)
                        and all(
                            vacant(plane(history[n]), plane(early), i)
                            and vacant(plane(history[n]), plane(row), i)
                            for n in e["empty_frames"]
                        ),
                        "弃牌缺少原空位",
                    )
                mark(e["basis"], i, outcome=decisions[f, i])
            for r in flips:
                require((f, r["id"]) not in decisions, "存疑翻牌仍然报出")
                if r["reason"] == "possible_take":
                    a = r["prior"]
                    require(
                        a["code"] == r["code"]
                        and a["seat"] != r["seat"]
                        and a["frame"] < f
                        and any(
                            e["kind"] == "discard" and e["id"] == a["id"]
                            for e in history[a["frame"]]["changes"]
                        ),
                        "缺少上一家的实际报出",
                    )
                if r["reason"] == "old_pair":
                    require(
                        all(
                            n < f
                            and sum(
                                strong(t) and key(t) == ("river", r["seat"], r["code"])
                                for t in history[n]["tiles"]
                            )
                            == 2
                            for n in r["prior_frames"]
                        ),
                        "旧牌张数不符",
                    )
                mark(r["reason"], r["id"])
    return {
        "seed": seed,
        "frames": len(history),
        "counts": counts,
        "events": events,
        "new_errors": deficits,
    }

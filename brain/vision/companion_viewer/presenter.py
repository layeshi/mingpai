"""Short-lived lens cues, deliberately separate from the frozen policy's trace."""

TTL = {"play": 5, "call": 2, "look": 5, "supplement": 3}


class Presenter:
    def __init__(self):
        self.prev = None
        self.tip = None
        self.spoken = False
        self.waiting = None
        self.asked = False
        self.obscured = 0
        self.ready = False
        self.pending_response = False

    def step(self, row):
        i, board = row["i"], row["board"]
        prev = self.prev
        if i != (prev["i"] + 1 if prev else 0):
            raise ValueError("non-contiguous input")
        events = []
        last = row["last"]
        action = row["action"] or {}
        own = action.get("seat") == 0
        fresh = last and last[2] == i
        if fresh:
            if row.get("recovered"):
                events.extend({"kind": "repair", "seat": seat, "tile": tile}
                              for seat, tile in row["recovered"])
            else:
                events.append({"kind": "river", "seat": last[0], "tile": last[1]})
            self.waiting = None
            self.asked = False
            self.pending_response = False
        if row["call"] or action.get("kind") == "claim_river_to_meld":
            self.pending_response = True
        for seat, groups in enumerate(board["melds"]):
            old = prev["board"]["melds"][seat] if prev else []
            for g, cards in enumerate(groups):
                if g >= len(old):
                    events.append({"kind": "meld", "seat": seat, "cards": cards})
                elif old[g] != cards:
                    kind = "upgrade" if len(cards) == 4 and len(old[g]) == 3 else "fix"
                    events.append({"kind": kind, "seat": seat, "cards": cards})
        if row["healed"]:
            events.append({"kind": "heal"})
        if not self.ready and len(board["hand"]) >= row["expected"]:
            events.append({"kind": "ready"})
            self.ready = True
        self.obscured = self.obscured + 1 if row["detected"] == 0 else 0
        # Losing both hand and river is stronger evidence than a missing
        # draw. A response on the last visible tile may already have expired.
        if (row.get("lost_table") == 8 and last and last[0] in (2, 3)
                and last[3] is None and self.ready and not self.asked
                and self.waiting is None and not row["call"]):
            self.waiting = i - 2
        # A draw entirely off camera produces no draw event. After an unclaimed
        # upstream discard, request a look only if the hand stays out of sight.
        if (
            last
            and last[0] == 3
            and i - last[2] == 8
            and last[3] is None
            and self.obscured >= 8
            and self.ready
            and not self.pending_response
            and self.waiting is None
        ):
            self.waiting = i - 2
        # The last deal also looks like a draw. A full standing hand alone
        # does not prove that the opening sequence is over.
        after_own = "lost_table" in row and last and last[0] == 0 and last[3] is None
        if own and action["kind"] == "draw" and not after_own and self.waiting is None and (last or row.get("seen")):
            self.waiting = i

        # 'glimpse_request' in the engine also means dealing, idle or locked.
        # Only ask once for a sustained missing hand on a likely own turn.
        ended = own and action["kind"] in ("discard", "hu")
        if (
            row["active"]
            or row["locked"]
            or ended
            or row["healed"]
            or (prev and prev.get("lost_table", 0) >= 8 and not row.get("lost_table"))
            or action.get("kind") == "claim_river_to_meld"
            or (self.asked and len(row["visible"]) >= row["expected"])
        ):
            self.waiting = None
        if not row["active"] or ended or fresh:
            self.spoken = bool(row["active"] and (ended or fresh))
        cue = self.tip
        if cue:
            age = i - cue["start"]
            expired = age >= TTL[cue["kind"]]
            if cue["kind"] == "play":
                expired |= (
                    row["best"] != cue["tile"]
                    or cue["tile"] not in board["hand"]
                    or cue["tile"] in row.get("covered", ())
                    or not row["active"]
                    or (age >= 3 and len(row["visible"]) < len(board["hand"]))
                )
            elif cue["kind"] == "call":
                expired |= bool(row["active"] or (last and last[3] is not None))
            elif cue["kind"] == "supplement":
                expired |= (row.get("kong_option") or {}).get("tile") != cue["tile"]
            else:
                expired |= self.waiting is None
            blocked = row["locked"] and ("kong_option" not in row or cue["kind"] in ("play", "look"))
            if expired or fresh or ended or blocked:
                self.tip = None

        new = None
        call = row["call"]
        if call:
            new = {
                "kind": "call",
                "tile": call["tile"],
                "seat": call["from_seat"],
                "calls": call["calls"],
            }
        elif row.get("kong_option"):
            if not prev or prev.get("kong_option") != row["kong_option"]:
                new = dict(kind="supplement", **row["kong_option"])
        elif (
            row["best"]
            and row["active"]
            and not self.spoken
            and not row["locked"]
            and row["best"] in board["hand"]
        ):
            new = {"kind": "play", "tile": row["best"]}
            self.spoken = True
        elif (
            self.waiting is not None
            and not self.asked
            and 2 <= i - self.waiting <= 6
            and self.ready
            and len(row["visible"]) < row["expected"]
        ):
            new = {"kind": "look"}
            self.asked = True
        if new:
            self.tip = dict(start=i, duration=TTL[new["kind"]], **new)
            events.append(new)
        self.prev = row
        return {
            "i": i,
            "generatedAt": row.get("generatedAt"),
            "ms": row["ms"],
            "board": board,
            "tip": self.tip,
            "events": events,
            "visible": len(row["visible"]),
            "seen": self.ready,
            "locked": row["locked"],
            "partial": row["visible"][:14] if not self.ready else [],
        }

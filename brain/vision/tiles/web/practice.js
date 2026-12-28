"use strict";

// Public activity in one continuous observation segment. Edits are an overlay:
// raw detections, the observer and its original evidence are never rewritten.
class PracticeBook {
  constructor() {
    this.reset();
  }
  reset() {
    this.entries = [];
    this.ids = new Set();
    this.edits = new Map();
    this.undoStack = [];
    this.redoStack = [];
    this.last = null;
    this.blocked = "";
  }
  add(event) {
    if (!this.ids.has(event.key)) {
      this.ids.add(event.key);
      this.entries.push(event);
    }
  }
  ingest(row) {
    if (row.duplicate) return;
    const interrupted =
      row.reset ||
      (this.last &&
        (row.segment !== this.last.segment ||
          row.t_ms <= this.last.ms ||
          row.t_ms - this.last.ms > 700));
    // The decoder's opening picture can be replaced immediately before
    // any action has been observed. Do not invent a missing play at startup.
    const opening =
      interrupted &&
      this.last?.ms === 0 &&
      row.frame === this.last.frame + 1 &&
      row.t_ms > 0 &&
      row.t_ms <= 700 &&
      !this.entries.length &&
      !this.blocked;
    if (interrupted) this.reset();
    const at = { frame: row.frame, ms: row.t_ms };
    const ref = (id) => ({ ...at, id });
    if (!this.last && !opening && (row.t_ms > 0 || interrupted)) {
      this.add({
        ...at,
        key: "gap",
        type: "gap",
        reason: "从中途开始，之前的动作未记录",
      });
    }
    this.last = { ...at, segment: row.segment };
    this.blocked = row.memory?.conflict
      ? "同种牌超过四张"
      : row.memory?.hand_pending
        ? "换牌尚未确认"
        : "";
    for (const e of row.changes) {
      if (e.kind !== "discard" || !e.code || !Number.isInteger(e.seat))
        continue;
      this.add({
        ...at,
        key: "play-" + e.id,
        type: "play",
        seat: e.seat,
        codes: [e.code],
        id: e.id,
        ref: ref(e.id),
        basis: e.basis || "observed",
      });
    }
    // Register the source before the set, including when the same frame contains both.
    const updates = row.memory?.updates || [];
    for (const u of updates) {
      if (
        ![
          "river_to_meld",
          "river_taken",
          "relinked_set",
          "chow_taken",
          "source_vacated",
          "group_arrival",
        ].includes(u.kind)
      )
        continue;
      const source = u.removed ?? u;
      const id = source.id;
      const dst = u.arrival || u.arrivals?.[0] || ref(u.crossings?.[0] ?? u.id);
      this.add({
        ...at,
        key: "move-" + id,
        type: "move",
        from: "play-" + id,
        seat: u.seat ?? dst.seat,
        codes: [source.code],
        pack: u.pack,
        id,
        arrival: dst.id,
        ...(u.crossings ? { crossings: u.crossings.slice() } : {}),
        ...(this.compare && u.arrivals
          ? { arrivals: u.arrivals.map((t) => t.id) }
          : {}),
        ref: dst,
        basis: u.kind,
      });
    }
    for (const u of updates) {
      if (
        ["pack_confirmed", "pack_upgraded", "pack_corrected"].includes(u.kind)
      ) {
        const group = row.memory.packs.find((p) => p.pack === u.pack);
        const seen =
          row.memory.items.find(
            (t) => t.pack === u.pack && t.frame === row.frame,
          ) ?? row.memory.items.find((t) => t.pack === u.pack);
        const type = u.kind === "pack_confirmed" ? "set" : "change";
        this.add({
          ...at,
          key: "set-" + u.pack + "-" + row.frame,
          type,
          seat: u.seat,
          codes: u.codes.slice(),
          pack: u.pack,
          basis: u.kind,
          ids: (group?.ids ?? u.ids).slice(),
          ref: seen ? { id: seen.id, ms: seen.ms, frame: seen.frame } : null,
        });
      }
      const reason = {
        transfer_pending: "跨区编号存疑，原弃牌暂留",
        face_dispute: "副露出现两种读数",
        kong_pending: "第四张尚未确认",
        pack_disputed: "副露有不同读数",
      }[u.kind];
      if (reason) {
        const hit = u.arrivals?.[0] || ref(u.id ?? u.ids?.[0]);
        this.add({
          ...at,
          type: "check",
          key: u.kind + "-" + (u.pack ?? u.id) + "-" + (u.origin_frame ?? ""),
          basis: u.kind,
          seat: u.seat ?? hit.seat,
          codes: u.codes ?? (u.code ? [u.code] : []),
          pack: u.pack,
          id: u.id,
          reason,
          ref: hit.id != null ? hit : null,
        });
      }
    }
    for (const t of row.tiles) {
      if (t.seat_pending && t.code && !this.ids.has("play-" + t.id)) {
        this.add({
          ...at,
          key: "question-" + t.id,
          type: "check",
          basis: "seat_pending",
          id: t.id,
          codes: [t.code],
          reason: "弃牌座位待核对",
          ref: ref(t.id),
        });
      }
    }
  }
  edit(key, patch) {
    if (!this.ids.has(key)) throw new Error("找不到这条记录");
    const previous = this.edits.get(key);
    const next = { ...previous, ...patch };
    this.edits.set(key, next);
    this.undoStack.push({ key, previous, next });
    this.redoStack = [];
  }
  undo() {
    const op = this.undoStack.pop();
    if (!op) return;
    if (op.previous) this.edits.set(op.key, op.previous);
    else this.edits.delete(op.key);
    this.redoStack.push(op);
  }
  redo() {
    const op = this.redoStack.pop();
    if (!op) return;
    this.edits.set(op.key, op.next);
    this.undoStack.push(op);
  }
  static meld(codes) {
    if (codes.length === 4 && new Set(codes).size === 1) return "杠";
    if (codes.length !== 3) return "";
    const [a, b, c] = [...codes].sort();
    if (a === c) return "碰";
    return a[0] === b[0] &&
      b[0] === c[0] &&
      +a[1] + 1 === +b[1] &&
      +b[1] + 1 === +c[1]
      ? "吃"
      : "";
  }
  replay({
    entries = this.entries,
    warning = this.blocked,
    edits = this.edits,
  } = {}) {
    const compare = this.compare;
    const items = entries.map((raw) => ({
      ...raw,
      ...edits.get(raw.key),
    }));
    // A manually confirmed seat candidate and a later automatic report are
    // two views of the same throw. Keep both raw sources and count it once.
    const confirmed = new Set();
    for (const item of items) {
      if (item.basis === "seat_pending" && item.accepted && !item.ignored) {
        item.type = "play";
        item.editKey = item.key;
        item.key = "play-" + item.id;
        confirmed.add(item.key);
      } else if (item.type === "play" && confirmed.has(item.key)) {
        item.resolved = true;
      }
    }
    const river = new Map(),
      sets = new Map(),
      moves = [];
    const plays = new Map();
    const valid = (e) =>
      Number.isInteger(e.seat) &&
      e.seat >= 0 &&
      e.seat <= 3 &&
      e.codes.every((c) => /^[WBT][1-9]$/.test(c));
    for (const e of items) {
      if (e.ignored || e.resolved) continue;
      if (e.type === "gap" || e.type === "check") {
        if (!e.checked) e.pending = e.reason;
      } else if (e.type === "play") {
        if (!valid(e) || e.codes.length !== 1) {
          e.pending = "核对弃牌";
          continue;
        }
        river.set(e.key, e);
        plays.set(e.key, e);
      } else if (e.type === "move") {
        moves.push(e);
        e.pending = "等待接收方副露";
      } else {
        const kind = PracticeBook.meld(e.codes);
        const prior = sets.get(e.pack);
        if (!kind || !valid(e)) {
          e.pending = "牌面组合不成立";
          continue;
        }
        if (e.type === "change") {
          if (
            !prior ||
            prior.seat !== e.seat ||
            (e.basis === "pack_upgraded" &&
              (kind !== "杠" ||
                prior.kind !== "碰" ||
                e.codes[0] !== prior.codes[0]))
          ) {
            e.pending = "请先核对原副露";
            continue;
          }
          e.from = prior.from;
        } else if (e.from === undefined) {
          const choices = moves.filter(
            (m) =>
              !m.used &&
              m.seat === e.seat &&
              (m.pack === e.pack ||
                (m.pack == null &&
                  e.ms - m.ms <= 8500 &&
                  (e.ids.includes(m.arrival) ||
                    (compare &&
                      (m.arrivals?.some((id) => e.ids.includes(id)) ||
                        (m.basis === "river_to_meld" && kind === "碰")))) &&
                  e.codes.includes(m.codes[0]))),
          );
          if (choices.length === 1) e.from = choices[0].from;
        }
        const origin = plays.get(e.from);
        if (e.from === "self" && kind === "杠") {
          // An unclaimed kong needs explicit confirmation by the reviewer.
        } else if (!origin || (!prior && !river.has(e.from))) {
          // A confirmed group is evidence of its faces even when its
          // source is missing. Never consume a river entry on that basis.
          if (compare && !e.from) {
            e.kind = kind;
            sets.set(e.pack, e);
          }
          e.pending = "来源弃牌未确认";
          continue;
        } else if (
          origin.seat === e.seat ||
          !e.codes.includes(origin.codes[0]) ||
          (kind === "吃" && (origin.seat + 1) % 4 !== e.seat)
        ) {
          e.pending = "来源与当前牌面或座位不符";
          continue;
        }
        e.kind = kind;
        sets.set(e.pack, e);
        if (origin) {
          river.delete(e.from);
          origin.taken = e.key;
          for (const m of moves)
            if (m.from === e.from) {
              m.used = true;
              delete m.pending;
              // Two apparent drops in the recipient's river have now
              // been independently traced into the same confirmed set.
              if (
                compare &&
                m.basis === "relinked_set" &&
                m.pack === e.pack &&
                m.seat === e.seat
              ) {
                for (const id of m.crossings) {
                  const drop = river.get("play-" + id);
                  if (
                    drop &&
                    !edits.has(drop.editKey ?? drop.key) &&
                    drop.seat === e.seat &&
                    drop.frame > origin.frame &&
                    drop.frame <= m.frame &&
                    drop.codes[0] === origin.codes[0] &&
                    e.ids.includes(id)
                  ) {
                    river.delete(drop.key);
                    drop.resolved = true;
                  }
                }
              }
            }
        }
      }
    }
    for (const e of items) {
      if (e.type !== "check" || !e.pending) continue;
      const p = sets.get(e.pack);
      if (
        (e.basis === "kong_pending" &&
          p?.kind === "杠" &&
          p.frame >= e.frame) ||
        (e.basis === "seat_pending" && plays.has("play-" + e.id)) ||
        (e.basis === "transfer_pending" && plays.get("play-" + e.id)?.taken) ||
        (e.basis === "pack_disputed" &&
          p?.type === "change" &&
          p.frame >= e.frame)
      ) {
        delete e.pending;
        e.resolved = true;
      }
    }
    const rivers = Array.from({ length: 4 }, () => []),
      melds = Array.from({ length: 4 }, () => []);
    const counts = {};
    for (const e of river.values()) rivers[e.seat].push(e.codes[0]);
    for (const e of sets.values())
      melds[e.seat].push({ kind: e.kind, codes: e.codes, from: e.from });
    for (const e of [...river.values(), ...sets.values()]) {
      for (const code of e.codes) counts[code] = (counts[code] || 0) + 1;
    }
    if (compare)
      for (const e of [...river.values(), ...sets.values()]) e.current = true;
    const pending = items.filter((e) => e.pending).length;
    const blocked =
      warning ||
      (Object.values(counts).some((n) => n > 4)
        ? "牌谱同种牌超过四张"
        : pending
          ? "仍有 " + pending + " 项待核对"
          : "");
    return { items, rivers, melds, counts, pending, blocked };
  }
  export() {
    return {
      profile: "v17",
      segment: this.last?.segment,
      through: this.last,
      observations: this.entries,
      edits: Object.fromEntries(this.edits),
      result: this.replay(),
    };
  }
}

if (typeof module !== "undefined") module.exports = PracticeBook;

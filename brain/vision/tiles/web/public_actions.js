"use strict";

const PublicParent =
  typeof module === "undefined" ? ResumeBook : require("./resume.js");

function visibleFace(t) {
  return (
    t.code &&
    t.state === "clear" &&
    !t.border &&
    !t.inferred_link &&
    !t.seat_pending &&
    !t.region_conflict &&
    !t.event_uncertain &&
    t.zone_score >= 0.85 &&
    t.seat_score >= 0.8 &&
    t.confidence >= 0.95
  );
}

// Check row shape and order as well as tracker continuity. Values on other
// players' cards are deliberately never used in this calculation.
function orderedRow(tiles) {
  if (
    tiles.length !== 13 ||
    new Set(tiles.map((t) => t.id)).size !== 13 ||
    tiles.some(
      (t) => t.quad?.length !== 4 || t.border || !Number.isInteger(t.id),
    )
  )
    return null;
  const pts = tiles.map((t) => ({
    id: t.id,
    xy: [0, 1].map((k) => t.quad.reduce((n, p) => n + p[k] / 4, 0)),
  }));
  const range = (k) =>
    Math.max(...pts.map((p) => p.xy[k])) - Math.min(...pts.map((p) => p.xy[k]));
  const axis = range(0) > range(1) ? 0 : 1;
  pts.sort((a, b) => a.xy[axis] - b.xy[axis]);
  const [x, y] = pts[0].xy,
    dx = pts[12].xy[0] - x,
    dy = pts[12].xy[1] - y;
  const length = Math.hypot(dx, dy),
    pitch = length / 12;
  if (!Number.isFinite(length) || pitch < 3) return null;
  for (let i = 1; i < pts.length; i++) {
    const [a, b] = pts[i].xy,
      [c, d] = pts[i - 1].xy;
    const gap = Math.hypot(a - c, b - d) / pitch;
    if (
      gap < 0.45 ||
      gap > 1.9 ||
      Math.abs((a - x) * dy - (b - y) * dx) > length * pitch * 0.55
    )
      return null;
  }
  return { ids: pts.map((p) => p.id), dx, dy, length, x, y };
}

function aligned(before, after) {
  if (!before || !after) return false;
  // A pan can change the dominant projection axis of a diagonal row.
  if (before.dx * after.dx + before.dy * after.dy < 0)
    after = {
      ...after,
      ids: [...after.ids].reverse(),
      dx: -after.dx,
      dy: -after.dy,
      x: after.x + after.dx,
      y: after.y + after.dy,
    };
  if (
    after.length / before.length < 0.7 ||
    after.length / before.length > 1.4 ||
    Math.hypot(after.x - before.x, after.y - before.y) > 0.55 * before.length ||
    before.dx * after.dx + before.dy * after.dy <
      0.94 * before.length * after.length
  )
    return false;
  // At most one adjacent swap, never a group assembled from different rows.
  let changes = 0;
  for (const [i, id] of after.ids.entries()) {
    const j = before.ids.indexOf(id);
    if (j < 0 || Math.abs(i - j) > 1) return false;
    if (i !== j) changes++;
  }
  return changes <= 2;
}

// A source and a group have separate clocks. The action can be ordered by the
// pickup only in prefixes that already contain the completed group.
class PublicBook extends PublicParent {
  reset() {
    super.reset();
    this.unfolding = new Map();
    this.receipts = new Map();
    this.heldBeforeCall = new Map();
    this.directGroup = [];
  }

  observeTurn(row) {
    super.observeTurn(row);
    if (this.options.turnover !== false) this.observeTurnover(row);
    const { frame, t_ms: ms, tiles, memory } = row;
    for (const [id, t] of this.heldBeforeCall)
      if (ms - t.ms > 5500) this.heldBeforeCall.delete(id);
    for (const t of tiles) {
      if (t.zone === "hand" && t.seat === 0 && visibleFace(t))
        this.heldBeforeCall.set(t.id, { frame, ms, code: t.code });
    }
    const direct = tiles.filter((t) => t.zone === "meld" && visibleFace(t));
    for (const set of this.entries) {
      if (
        set.frame !== frame ||
        set.basis !== "pack_confirmed" ||
        set.type !== "set" ||
        set.codes.length !== 3 ||
        set.ids.length !== 3 ||
        new Set(set.ids).size !== 3 ||
        memory.conflict ||
        memory.packs.find((p) => p.pack === set.pack)?.disputed
      )
        continue;
      const proof =
        set.seat === 0
          ? this.personalRow(set, row, direct)
          : this.movedPung(set, row);
      if (proof) this.receipts.set(set.key, proof);
    }
    this.reconcileRow(row, direct);
    this.directGroup = direct.map(({ id, seat, code }) => ({
      id,
      seat,
      code,
      frame,
      ms,
    }));
  }

  observeTurnover({ frame, t_ms: ms, tiles, memory }) {
    const prior = this.entries.findLast((e) =>
      ["play", "set", "change"].includes(e.type),
    );
    for (let seat = 1; seat <= 3; seat++) {
      let run = this.unfolding.get(seat);
      if (
        prior?.type !== "play" ||
        prior.seat === seat ||
        ms - prior.ms > 2400 ||
        this.reveals.some((e) => e.seat === seat) ||
        memory.packs.some((p) => p.seat === seat) ||
        this.entries.some((e) => e.type === "move" && e.from === prior.key)
      ) {
        this.unfolding.delete(seat);
        continue;
      }
      const hand = tiles.filter((t) => t.seat === seat && t.zone === "hand");
      if (hand.length > 13) {
        this.unfolding.delete(seat);
        continue;
      }
      const standing = orderedRow(
        hand.filter(
          (t) =>
            t.surface === "back" && t.seat_score >= 0.8 && t.zone_score >= 0.65,
        ),
      );
      const last = run?.standing.at(-1);
      if (standing) {
        const evidence = { frame, ms, backs: 13, faces: 0 };
        if (
          !last ||
          run.from !== prior.key ||
          last.frame !== frame - 1 ||
          !aligned(run.row, standing)
        ) {
          run = { from: prior.key, row: standing, standing: [], opened: [] };
          this.unfolding.set(seat, run);
        }
        run.standing.push(evidence);
        run.row = standing;
        continue;
      }
      if (
        !last ||
        run.from !== prior.key ||
        run.standing.length < 2 ||
        ms - last.ms > 1400
      )
        continue;
      const showing = tiles.filter(
        (t) =>
          run.row.ids.includes(t.id) &&
          t.surface === "face" &&
          (t.zone !== "hand" || t.seat === seat) &&
          !memory.items.some((m) => m.id === t.id && m.pack != null),
      );
      if (
        !aligned(run.row, orderedRow(showing)) ||
        showing.filter((t) => t.inferred_link).length > 1
      ) {
        run.opened = [];
        continue;
      }
      run.opened.push({ frame, ms, backs: 0, faces: 13 });
      if (
        run.opened.length < 3 ||
        ms - run.opened[0].ms < 300 ||
        run.opened[0].ms - last.ms > 800 ||
        run.opened[0].ms - prior.ms > 1400
      )
        continue;
      const key = "exit-" + seat + "-" + frame;
      this.ids.add(key);
      this.reveals.push({
        key,
        seat,
        kind: "hu",
        from: prior.key,
        origin: { key: prior.key, seat: prior.seat, codes: prior.codes },
        frame,
        ms,
        start: run.opened[0].frame,
        basis: "row_turnover",
        standing: run.standing,
        opened: run.opened,
      });
      this.unfolding.delete(seat);
    }
  }

  // An ungrouped row can already agree across direct readings, accumulated
  // counts and a unique pickup. Recognition date stays at the last witness.
  reconcileRow(row, direct) {
    const { frame, t_ms: ms, memory, tiles } = row;
    if (memory.conflict || memory.hand_pending || direct.length < 3) return;
    for (const move of this.entries) {
      if (
        move.basis !== "river_to_meld" ||
        !move.seat ||
        move.frame >= frame ||
        this.ids.has("row-" + move.key) ||
        this.links.some((x) => x.from === move.from)
      )
        continue;
      const source = this.entries.find(
        (e) => e.type === "play" && e.key === move.from,
      );
      if (
        !source ||
        (source.seat + 1) % 4 !== move.seat ||
        move.ms - source.ms > 3000 ||
        move.ms <= source.ms ||
        source.codes[0] !== move.codes[0]
      )
        continue;
      const events = this.entries.filter(
        (e) =>
          e.frame >= source.frame &&
          e !== move &&
          e !== source &&
          ["play", "set", "change", "move"].includes(e.type),
      );
      if (
        events.length !== 1 ||
        events[0].type !== "play" ||
        events[0].seat !== move.seat ||
        events[0].frame <= move.frame ||
        events[0].ms - move.ms > 5000 ||
        ms - events[0].ms > 1800
      )
        continue;
      const stored = memory.items.filter(
        (t) => t.zone === "meld" && t.seat === move.seat && t.pack == null,
      );
      const candidates = direct.filter((t) => t.seat === move.seat);
      const codes = candidates.map((t) => t.code).sort();
      if (
        stored.length !== 3 ||
        candidates.length !== 3 ||
        !stored.some((t) => t.id === source.id && t.code === source.codes[0]) ||
        stored
          .map((t) => t.code)
          .sort()
          .join() !== codes.join() ||
        PublicParent.meld(codes) !== "吃" ||
        new Set(candidates.map((t) => t.id)).size !== 3 ||
        !candidates.some(
          (t) => t.id === source.id && t.code === source.codes[0],
        ) ||
        candidates.some((t) => t.confidence < 0.97 || t.quad?.length !== 4) ||
        tiles.some(
          (t) =>
            (t.zone === "unknown" && codes.includes(t.code)) ||
            (t.zone === "meld" &&
              t.seat === move.seat &&
              !candidates.includes(t)),
        ) ||
        memory.items.some((t) => t.zone === "river" && t.id === source.id)
      )
        continue;
      const earlier = this.witnesses.filter(
        (w) => w.frame >= move.frame && w.frame < frame,
      );
      if (
        !candidates.every(
          (t) =>
            earlier.filter((w) =>
              w.visible.some(
                (v) =>
                  v.id === t.id &&
                  v.seat === move.seat &&
                  v.zone === "meld" &&
                  v.code === t.code &&
                  v.direct &&
                  v.clear,
              ),
            ).length >= 2,
        )
      )
        continue;
      // Check for a single contiguous line rather than three arbitrary faces.
      const pts = candidates.map((t) =>
        [0, 1].map((k) => t.quad.reduce((n, p) => n + p[k] / 4, 0)),
      );
      const lengths = pts
        .map(([x, y], i) =>
          Math.hypot(x - pts[(i + 1) % 3][0], y - pts[(i + 1) % 3][1]),
        )
        .sort((a, b) => a - b);
      const scale = Math.max(
        ...candidates.flatMap((t) =>
          t.quad.map(([x, y], j) => {
            const [a, b] = t.quad[(j + 1) % 4];
            return Math.hypot(x - a, y - b);
          }),
        ),
      );
      if (
        !Number.isFinite(scale) ||
        lengths[0] < scale * 0.15 ||
        lengths[1] > lengths[0] * 2.5 ||
        lengths[1] > scale * 1.3 ||
        lengths[2] < 0.94 * (lengths[0] + lengths[1])
      )
        continue;
      const set = {
        type: "set",
        basis: "direct_row",
        seat: move.seat,
        frame,
        ms,
        key: "row-" + move.key,
        pack: "row-" + move.key,
        codes,
        ids: candidates.map((t) => t.id),
        ref: { id: source.id, ms, frame },
      };
      this.add(set);
      this.receipts.set(set.key, this.receipt(set, source, move, "direct_row"));
    }
  }

  personalRow(set, row, direct) {
    // A clear, separate flat row containing the actual river track and both
    // standing tiles. Same-name counts alone cannot identify the claimed tile.
    if (new Set(set.codes).size !== 3) return;
    const last = this.entries.findLast(
      (e) => e.frame < set.frame && ["set", "change", "play"].includes(e.type),
    );
    if (
      last?.type !== "play" ||
      last.seat !== 3 ||
      !set.ids.includes(last.id) ||
      !set.codes.includes(last.codes[0]) ||
      set.ms - last.ms > 5500 ||
      this.entries.some((e) => e.type === "move" && e.from === last.key)
    )
      return;
    const separated = row.memory.updates.find(
      (u) =>
        u.kind === "separate_row" &&
        u.arrivals?.length === 3 &&
        set.ids.every((id) => u.arrivals.some((t) => t.id === id)),
    );
    if (
      !separated ||
      row.memory.items.some((t) => t.zone === "river" && t.id === last.id)
    )
      return;
    const current = direct.filter(
      (t) => t.seat === 0 && set.ids.includes(t.id),
    );
    if (
      current.length !== 3 ||
      new Set(current.map((t) => t.id)).size !== 3 ||
      current
        .map((t) => t.code)
        .sort()
        .join() !== [...set.codes].sort().join()
    )
      return;
    for (const t of current) {
      if (
        !this.directGroup.some(
          (a) =>
            a.seat === 0 &&
            a.id === t.id &&
            a.code === t.code &&
            a.frame === set.frame - 1 &&
            a.ms > last.ms &&
            set.ms - a.ms <= 500,
        )
      )
        return;
      if (t.id === last.id) {
        if (t.code !== last.codes[0]) return;
      } else {
        const held = this.heldBeforeCall.get(t.id);
        if (held?.code !== t.code || held.frame >= set.frame - 1) return;
      }
    }
    return this.receipt(set, last, set, "separate_contributions");
  }

  movedPung(set, row) {
    const code = set.codes[0];
    if (
      !set.codes.every((c) => c === code) ||
      row.tiles.some(
        (t) =>
          t.code === code &&
          (t.zone === "unknown" ||
            (t.zone === "meld" &&
              (!set.ids.includes(t.id) || t.seat !== set.seat))),
      ) ||
      row.memory.items.filter(
        (t) =>
          t.code === code &&
          t.zone === "meld" &&
          t.seat === set.seat &&
          set.ids.includes(t.id),
      ).length !== 3
    )
      return;
    const moves = this.entries.filter(
      (e) =>
        e.type === "move" &&
        e.seat === set.seat &&
        e.codes[0] === code &&
        e.frame <= set.frame &&
        (e.pack == null || e.pack === set.pack),
    );
    if (moves.length !== 1 || moves[0].basis !== "river_to_meld") return;
    const move = moves[0];
    const source = this.entries.find(
      (e) => e.key === move.from && e.type === "play",
    );
    if (
      !source ||
      source.seat === set.seat ||
      source.codes[0] !== code ||
      move.ms <= source.ms ||
      move.ms - source.ms > 3000 ||
      row.memory.items.some((t) => t.id === source.id && t.zone === "river")
    )
      return;
    const actions = this.entries.filter(
      (e) =>
        ["play", "change", "set"].includes(e.type) &&
        e !== source &&
        e !== set &&
        e.frame >= source.frame &&
        e.frame <= set.frame,
    );
    if (
      !actions.length ||
      actions[0].type !== "play" ||
      actions[0].seat !== set.seat ||
      actions[0].frame <= move.frame ||
      actions[0].ms - move.ms > 5000 ||
      actions.some((e) => e.codes.includes(code)) ||
      this.entries.some(
        (e) => e.type === "set" && e !== set && e.from === source.key,
      )
    )
      return;
    return this.receipt(set, source, move, "witnessed_pickup");
  }

  receipt(set, source, action, basis) {
    return {
      basis,
      from: source.key,
      pack: set.pack,
      seat: set.seat,
      source: source.seat,
      code: source.codes[0],
      sourceFrame: source.frame,
      frame: set.frame,
      confirmedMs: set.ms,
      actionFrame: action.frame,
      actionMs: action.ms,
      ms: action.ms,
      witness: action.key,
    };
  }

  // The tracker may replace both contributed tiles. The original discard
  // still identifies the same pung if both witnessed rows retain it.
  reconcilePickup(entries, edits, at) {
    for (const [i, early] of entries.entries()) {
      if (
        early.basis !== "observed_triple" ||
        early.resolved ||
        !early.proof ||
        early.codes.length !== 3 ||
        new Set(early.codes).size !== 1 ||
        !early.from ||
        early.proof.from !== early.from
      )
        continue;
      const origin = entries.find(
        (e) => e.type === "play" && e.key === early.from,
      );
      if (
        !origin ||
        origin.resolved ||
        early.seat === origin.seat ||
        !early.ids.includes(origin.id) ||
        origin.codes[0] !== early.codes[0] ||
        at.publicTiles.some((t) => t.zone === "river" && t.id === origin.id)
      )
        continue;
      const moves = entries.filter(
        (e) => e.type === "move" && e.from === origin.key,
      );
      if (
        moves.length !== 1 ||
        moves[0].basis !== "river_to_meld" ||
        moves[0].seat !== early.seat ||
        moves[0].id !== origin.id ||
        moves[0].frame !== early.actionFrame
      )
        continue;
      const candidates = entries.filter(
        (e) =>
          e.basis === "pack_confirmed" &&
          e.seat === early.seat &&
          e.frame > early.frame &&
          e.frame <= at.frame &&
          e.ids.includes(origin.id) &&
          e.codes.join() === early.codes.join(),
      );
      if (candidates.length !== 1) continue;
      const formal = candidates[0];
      if (
        formal.proof ||
        formal.resolved ||
        (formal.from && formal.from !== early.from) ||
        [early, formal, origin, moves[0]].some((e) => edits.has(e.key)) ||
        entries.some(
          (e) =>
            e !== early &&
            e !== formal &&
            e.type === "set" &&
            (e.from === origin.key || edits.get(e.key)?.from === origin.key),
        )
      )
        continue;
      entries[i] = { ...early, resolved: true, incorporated: formal.key };
      entries[entries.indexOf(formal)] = {
        ...formal,
        from: early.from,
        actionFrame: early.actionFrame,
        actionMs: early.actionMs,
        proof: { ...early.proof, pack: formal.pack, frame: formal.frame },
      };
    }
  }

  linkCalls(entries, edits, at) {
    super.linkCalls(entries, edits, at);
    if (!at) return;
    this.reconcilePickup(entries, edits, at);
    if (!this.receipts.size) return;
    for (const [i, e] of entries.entries()) {
      const p = this.receipts.get(e.key);
      if (p?.basis === "direct_row") {
        const formal = entries.find(
          (x) =>
            x.basis === "pack_confirmed" &&
            x.frame > e.frame &&
            x.seat === e.seat &&
            [...x.codes].sort().join() === e.codes.join() &&
            x.ids.filter((id) => e.ids.includes(id)).length >= 2,
        );
        // A later detector receipt for the same physical row is not a new
        // action between the hand snapshot and the reported discard.
        if (
          formal &&
          !edits.has(e.key) &&
          !edits.has(formal.key) &&
          !edits.has(p.from) &&
          !edits.has(p.witness) &&
          (!formal.from || formal.from === p.from) &&
          entries.some(
            (x) =>
              x.key === p.from &&
              !x.resolved &&
              x.seat === p.source &&
              x.codes[0] === p.code,
          ) &&
          !entries.some(
            (x) => x !== formal && x.type === "set" && x.from === p.from,
          )
        ) {
          entries[entries.indexOf(formal)] = {
            ...formal,
            resolved: true,
            incorporated: e.key,
          };
          entries[i] = {
            ...e,
            pack: formal.pack,
            from: p.from,
            actionFrame: p.actionFrame,
            actionMs: p.actionMs,
            proof: { ...p, pack: formal.pack, corroborated: formal.frame },
          };
          continue;
        }
      }
      if (
        !p ||
        e.proof ||
        e.resolved ||
        e.from ||
        p.frame > at.frame ||
        edits.has(e.key) ||
        edits.has(p.from) ||
        edits.has(p.witness)
      )
        continue;
      const origin = entries.find((s) => s.key === p.from);
      if (
        !origin ||
        origin.resolved ||
        origin.seat !== p.source ||
        origin.codes[0] !== p.code ||
        entries.some(
          (s) =>
            s !== e &&
            s.type === "set" &&
            (s.from === p.from || edits.get(s.key)?.from === p.from),
        ) ||
        entries.some(
          (s) => s.type === "change" && s.pack === p.pack && edits.has(s.key),
        ) ||
        at.publicTiles.some((t) => t.zone === "river" && t.id === origin.id)
      )
        continue;
      entries[i] = {
        ...e,
        from: p.from,
        actionFrame: p.actionFrame,
        actionMs: p.actionMs,
        proof: p,
      };
    }
  }
  confirmInterval(key, rule, missing, start, end) {
    if (
      rule !== "sc-v1" ||
      this.rule !== rule ||
      !["W", "B", "T"].includes(missing)
    )
      throw Error("长沙需逐手核对，跨手确认仅适用于已定缺的四川录像");
    return super.confirmInterval(key, rule, missing, start, end);
  }
  export() {
    return {
      ...super.export(),
      revision: "21",
      publicReceipts: [...this.receipts.values()],
    };
  }
}
if (typeof module !== "undefined") module.exports = PublicBook;

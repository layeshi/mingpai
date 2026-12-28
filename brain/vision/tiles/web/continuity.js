"use strict";

// V18.3 uses the same observation stream as V18.2. Evidence belongs to this
// segment and can only affect prefixes ending at or after its confirmation.
const OrderBook =
  typeof module === "undefined" ? TurnBook : require("./turn_order.js");
const isAction = (e) => e.type === "play" || e.type === "set";
const matchesCodes = (a, b) => [...a].sort().join() === [...b].sort().join();
function confirmedFace(t) {
  return (
    t.code &&
    !t.seat_pending &&
    !t.event_uncertain &&
    !t.region_conflict &&
    (t.state === "clear" ||
      (t.zone === "meld" &&
        t.state === "small" &&
        t.multi_frame &&
        t.consistent_reads >= 2)) &&
    t.confidence >= 0.95 &&
    t.zone_score >= 0.85
  );
}

class ContinuityBook extends OrderBook {
  reset() {
    super.reset();
    this.reads = [];
    this.reappearances = new Map();
    this.previews = [];
    this.restored = [];
    this.crossings = new Map();
    this.fourthReads = new Map();
    this.fourths = new Map();
  }

  ingest(row) {
    super.ingest({ ...row, memory: { ...row.memory } });
  }

  observeTurn(row) {
    const { frame, t_ms: ms } = row;
    this.reads = this.reads.filter((t) => ms - t.ms <= 6000);
    for (const t of row.tiles) {
      if (
        !["meld", "river"].includes(t.zone) ||
        !Number.isInteger(t.seat) ||
        !confirmedFace(t) ||
        !(t.seat_score >= 0.65)
      )
        continue;
      const { id, zone, seat, code, border, seat_score, inferred_link } = t;
      this.reads.push({
        id,
        zone,
        seat,
        code,
        border,
        seat_score,
        inferred_link,
        frame,
        ms,
      });
    }
    super.observeTurn(row);
    this.checkFourth(row);
    this.reviewReveals(row);
    for (const u of row.memory.updates) {
      if (u.kind !== "pack_confirmed") continue;
      const set = this.entries.find(
        (e) => e.type === "set" && e.pack === u.pack,
      );
      if (!set || set.codes.length !== 3) continue;
      if (!this.links.some((p) => p.pack === set.pack))
        this.findOrigin(set, row);
      if (set.seat === 0) this.afterCall(set, row);
    }
  }

  checkFormation(row) {
    super.checkFormation(row);
    const { frame, t_ms: ms, memory } = row;
    // A newly numbered row has to be read back into the *same* old pack.
    // A fourth copy, a pack dispute or merely seeing the same face won't do.
    for (const e of this.entries) {
      if (
        e.basis !== "forming" ||
        this.reappearances.has(e.key) ||
        e.ids.length !== 3 ||
        ms - e.ms > 3000
      )
        continue;
      const p = memory.packs.find(
        (p) =>
          p.seat === 0 &&
          !p.disputed &&
          p.frame === frame &&
          p.ids.length === 3 &&
          p.ids.every((id) => e.ids.includes(id)) &&
          p.codes.every((c) => c === e.codes[0]),
      );
      const old =
        p &&
        this.entries.find(
          (s) =>
            s.type === "set" &&
            s.pack === p.pack &&
            s.frame < e.frame &&
            s.seat === 0 &&
            matchesCodes(s.codes, p.codes),
        );
      if (old)
        this.reappearances.set(e.key, {
          frame,
          ms,
          pack: p.pack,
          original: old.key,
        });
    }
    const last = this.entries.findLast(isAction);
    if (
      last?.type !== "play" ||
      last.seat !== 3 ||
      ms - last.ms > 5000 ||
      last.frame >= frame ||
      this.links.some((l) => l.from === last.key)
    )
      return;
    // A possible chow can be visible before the claimed face has a zone.
    // Stop on two contributions, never add the missing third tile here.
    const faces = this.reads.filter(
      (t) =>
        t.frame === frame &&
        t.zone === "meld" &&
        t.seat === 0 &&
        !t.border &&
        !memory.packs.some((p) => p.ids.includes(t.id)),
    );
    for (const [i, a] of faces.entries())
      for (const b of faces.slice(i + 1)) {
        const codes = [a.code, b.code, last.codes[0]];
        if (OrderBook.meld(codes) !== "吃") continue;
        const pair = [a, b];
        const before = this.current?.hand || [];
        if (
          !pair.every((x) =>
            before.some(
              (t) =>
                t.code === x.code && t.ms >= last.ms - 600 && t.frame < frame,
            ),
          ) ||
          !pair.some((x) =>
            before.some((t) => t.id === x.id && t.code === x.code),
          ) ||
          !pair.every((x) =>
            this.reads.some(
              (t) =>
                t.frame === frame - 1 &&
                t.zone === "meld" &&
                t.id === x.id &&
                t.seat === 0 &&
                t.code === x.code,
            ),
          )
        )
          continue;
        const own = pair.map((t) => t.id);
        this.add({
          key: "chow-" + last.key,
          basis: "chow_forming",
          type: "check",
          seat: 0,
          frame,
          ms,
          own,
          codes: codes.slice(0, 2),
          from: last.key,
          ref: { frame, ms, id: a.id },
          reason: "本人两张手牌移入副露，可能吃了上家弃牌，请核对整组",
        });
      }
  }

  findOrigin(set, row) {
    const { frame, t_ms: ms, memory } = row;
    const previous = this.entries.findLast(
      (e) => isAction(e) && e.frame < frame,
    );
    if (
      !previous ||
      this.entries.some((e) => e !== set && isAction(e) && e.frame === frame)
    )
      return;
    const evidence = this.reads.filter(
      (t) =>
        t.zone === "meld" &&
        t.seat === set.seat &&
        t.frame > previous.frame &&
        set.ids.includes(t.id) &&
        set.codes.includes(t.code),
    );
    const proof = { frame, ms, pack: set.pack, seat: set.seat };
    if (OrderBook.meld(set.codes) === "吃") {
      // The original taken tile and its new track must be consecutive at the
      // recipient. Two coexisting copies cannot identify the same tile.
      const code = previous.codes[0];
      const move = this.entries.find(
        (e) => e.from === previous.key && e.basis === "river_to_meld",
      );
      if (
        !move ||
        previous.type !== "play" ||
        previous.seat !== (set.seat + 3) % 4 ||
        !set.codes.includes(code) ||
        move.seat !== set.seat ||
        move.codes[0] !== code ||
        move.frame <= previous.frame ||
        ms - move.ms > 5000 ||
        this.links.some((p) => p.from === previous.key) ||
        memory.items.some((t) => t.id === previous.id) ||
        this.entries.some(
          (e) => e.type === "move" && e.frame > previous.frame && e !== move,
        )
      )
        return;
      const early = this.reads.filter(
        (t) =>
          t.id === previous.id &&
          t.zone === "meld" &&
          t.code === code &&
          t.seat === set.seat &&
          t.frame > previous.frame,
      );
      const later = evidence.filter(
        (t) => t.code === code && t.id !== previous.id,
      );
      const arrival = later[0];
      if (
        early.length < 2 ||
        later.length < 2 ||
        early.at(-1).frame >= arrival.frame ||
        arrival.ms - early.at(-1).ms > 2200 ||
        !later.every((t) => t.id === arrival.id) ||
        this.reads.some(
          (t) =>
            t.frame >= move.frame &&
            t.code === code &&
            ((t.zone === "river" && [previous.id, arrival.id].includes(t.id)) ||
              (t.zone === "meld" &&
                t.seat === set.seat &&
                ![previous.id, arrival.id].includes(t.id))),
        )
      )
        return;
      this.links.push({
        ...proof,
        basis: "chow_reacquired",
        from: previous.key,
        source: previous.seat,
        code,
        arrival,
        actionFrame: move.frame,
        actionMs: move.ms,
      });
      return;
    }
    // A short landing is not a new throw until the tile reaches the pack.
    // Only other players' throws can be recovered this way.
    const code = set.codes[0];
    const reads = this.reads.filter(
      (t) =>
        t.zone === "river" &&
        t.frame > previous.frame &&
        t.code === code &&
        t.seat !== set.seat &&
        t.seat !== 0,
    );
    if (
      OrderBook.meld(set.codes) !== "碰" ||
      reads.length < 2 ||
      previous.type !== "play" ||
      this.entries.some((e) => e.type === "move" && e.frame > previous.frame) ||
      memory.items.some(
        (t) => t.zone === "river" && reads.some((r) => r.id === t.id),
      )
    )
      return;
    const last = reads.at(-1),
      first = reads[0];
    if (
      last.border ||
      last.inferred_link ||
      last.ms - first.ms > 1400 ||
      !reads.every(
        (t) => t.seat === last.seat && !this.ids.has("play-" + t.id),
      ) ||
      this.reads.some(
        (t) =>
          t.zone === "river" &&
          t.frame > previous.frame &&
          reads.some((r) => r.id === t.id) &&
          (t.seat !== last.seat || t.code !== code),
      )
    )
      return;
    let arrival = evidence.find((t) => t.id === last.id);
    let basis = "short_transfer";
    if (!arrival) {
      // Two separate views of an untracked drop, and two known contributions
      // leave just one possible arrival in the wearer's confirmed pung.
      if (
        set.seat !== 0 ||
        first.id === last.id ||
        reads.some(
          (r) =>
            r.id === first.id &&
            r.frame >= reads.find((t) => t.id === last.id).frame,
        ) ||
        reads.some((r) => set.ids.includes(r.id)) ||
        !first.border ||
        reads.some((t) => t.seat_score < 0.95) ||
        new Set(reads.map((t) => t.id)).size !== 2 ||
        !this.contributions(set)
      )
        return;
      const other = evidence.filter((t) => !this.contributed.has(t.id));
      if (other.length < 2 || new Set(other.map((t) => t.id)).size !== 1)
        return;
      arrival = other[0];
      basis = "paired_landing";
    } else if (
      !reads.every((t) => t.id === last.id && !t.border) ||
      evidence.filter((t) => t.id === last.id).length < 2
    )
      return;
    if (
      arrival.frame <= last.frame ||
      arrival.ms - last.ms > 2400 ||
      this.reads.some(
        (t) =>
          t.frame >= arrival.frame &&
          t.zone === "river" &&
          [first.id, last.id, arrival.id].includes(t.id),
      )
    )
      return;
    const key = "play-" + last.id;
    this.add({
      key,
      type: "play",
      seat: last.seat,
      codes: [code],
      id: last.id,
      frame,
      ms,
      actionFrame: last.frame,
      actionMs: last.ms,
      ref: last,
      basis,
      reads,
      confirmation: { frame, ms },
    });
    this.links.push({
      ...proof,
      basis,
      from: key,
      source: last.seat,
      code,
      arrival,
      actionFrame: arrival.frame,
      actionMs: arrival.ms,
    });
  }

  contributions(set) {
    const given = set.ids
      .map((id) => ({ id, ...this.contributed.get(id) }))
      .filter(
        (t) =>
          t.frame <= set.frame &&
          set.ms - t.ms <= 4000 &&
          set.codes.includes(t.code),
      );
    return given.length === 2 ? given : null;
  }

  afterCall(set, row) {
    const { memory, frame, t_ms: ms } = row;
    const given = this.contributions(set);
    if (
      !given ||
      memory.turn.state !== "stale" ||
      memory.hand_pending ||
      memory.conflict
    )
      return;
    const start = Math.min(...given.map((t) => t.frame));
    const before = this.frames.get(start - 1);
    const rest = memory.items.filter((t) => t.zone === "hand");
    if (
      !before ||
      before.blocked ||
      rest.length + 3 * memory.packs.filter((p) => p.seat === 0).length !==
        14 ||
      before.hand.length !== rest.length + 2 ||
      !given.every((g) =>
        before.hand.some((t) => t.id === g.id && t.code === g.code),
      ) ||
      before.hand.some((t) => ms - t.ms > 5000) ||
      this.entries.some(
        (e) => isAction(e) && e !== set && (e.actionFrame ?? e.frame) >= start,
      )
    )
      return;
    const kept = before.hand.filter((t) => !given.some((g) => g.id === t.id));
    if (
      !kept.every((t) => rest.some((r) => r.id === t.id && r.code === t.code))
    )
      return;
    const proof = {
      frame,
      ms,
      pack: set.pack,
      standing: before.frame,
      contributions: given,
    };
    this.restored.push(proof);
    // This publishes a single new observation. The original hand references
    // and the ordinary occlusion timeout are unchanged.
    memory.turn = { state: "ready", frame, ms, proof };
  }

  // Upgrade only a previously recognized pung. The fourth tile must leave
  // this seat's hand and be visible alongside the three existing tracks.
  checkFourth({ frame, t_ms: ms, memory, changes, tiles }) {
    for (const t of changes)
      if (
        t.kind === "transfer" &&
        t.zone === "meld" &&
        t.previous === "hand" &&
        t.seat > 0
      ) {
        const start = this.moving.get(t.id);
        if (start && ms - start.ms <= 1000)
          this.crossings.set(t.id, { ...start, seat: t.seat });
      }
    for (const u of memory.updates) {
      if (u.kind !== "kong_pending" || this.fourths.has(u.pack)) continue;
      const prior = memory.packs.find(
        (p) => p.pack === u.pack && p.kind === "pung" && !p.disputed,
      );
      if (!prior || prior.seat === 0 || u.arrivals.length !== 4) continue;
      const extra = u.arrivals.filter((t) => !prior.ids.includes(t.id));
      if (extra.length !== 1) continue;
      const t = extra[0],
        start = this.crossings.get(t.id);
      if (
        !start ||
        new Set(u.arrivals.map((a) => a.id)).size !== 4 ||
        start.seat !== prior.seat ||
        ms - start.ms > 4000 ||
        this.entries.some((e) => isAction(e) && e.frame >= start.frame) ||
        memory.items.some(
          (p) => p.id === t.id || (p.code === t.code && p.pack !== prior.pack),
        ) ||
        !u.arrivals.every(
          (a) =>
            a.frame === frame &&
            a.seat === prior.seat &&
            a.code === prior.codes[0] &&
            tiles.some(
              (v) =>
                v.id === a.id &&
                v.seat === prior.seat &&
                v.code === a.code &&
                v.zone === "meld" &&
                !v.border &&
                !v.event_uncertain &&
                !v.inferred_link &&
                v.seat_score >= 0.95 &&
                v.zone_score >= 0.9 &&
                v.confidence >= 0.85 &&
                (v.state === "clear" ||
                  (prior.ids.includes(v.id) &&
                    v.state === "small" &&
                    v.confidence >= 0.95) ||
                  (v.multi_frame && v.consistent_reads >= 3)),
            ),
        )
      )
        continue;
      const id = prior.pack + "/" + t.id;
      const hits = this.fourthReads.get(id) || [];
      if (hits.at(-1) === frame) continue;
      hits.push(frame);
      this.fourthReads.set(id, hits);
      const seen = hits.slice(-3);
      if (
        seen.length !== 3 ||
        frame - seen[0] > 5 ||
        this.reads.filter(
          (r) =>
            r.id === t.id &&
            r.seat === t.seat &&
            r.zone === "meld" &&
            r.code === t.code &&
            r.frame >= start.frame,
        ).length < 2
      )
        continue;
      const ref = { ...t, pack: prior.pack };
      this.fourths.set(prior.pack, ref);
      this.add({
        key: "fourth-" + prior.pack,
        pack: prior.pack,
        type: "change",
        basis: "pack_upgraded",
        codes: u.arrivals.map((a) => a.code),
        ids: u.arrivals.map((a) => a.id),
        seat: t.seat,
        ref,
        frame,
        ms,
        actionFrame: start.frame,
        actionMs: start.ms,
        simultaneous: seen,
      });
    }
    for (const [pack, t] of this.fourths) {
      const p = memory.packs.find((p) => p.pack === pack);
      if (
        !p ||
        p.codes.length !== 3 ||
        p.seat !== t.seat ||
        p.disputed ||
        !p.codes.every((c) => c === t.code) ||
        memory.items.some((o) => o.id === t.id)
      ) {
        this.fourths.delete(pack);
        continue;
      }
      memory.items = [...memory.items, t];
    }
  }

  reviewReveals({ frame, t_ms: ms, memory }) {
    for (let seat = 1; seat <= 3; seat++) {
      if (this.reveals.some((e) => e.seat === seat)) continue;
      const reads = this.rows[seat];
      const size = 13 - 3 * memory.packs.filter((p) => p.seat === seat).length;
      const opened = reads.slice(-4);
      if (
        size < 7 ||
        opened.length < 4 ||
        ms - opened[0].ms < 500 ||
        !opened.every((r) => r.backs <= 1 && r.faces >= Math.ceil(0.6 * size))
      )
        continue;
      const start = opened[0];
      const standing = reads.filter(
        (r) =>
          r.frame < start.frame &&
          start.ms - r.ms <= 1400 &&
          r.faces <= 1 &&
          r.backs >= size - 2,
      );
      const prior = this.entries.findLast(isAction);
      if (
        !standing.length ||
        prior?.type !== "play" ||
        prior.seat === seat ||
        prior.frame >= start.frame ||
        start.ms - prior.ms > 2000 ||
        this.entries.some((e) => e.type === "move" && e.from === prior.key)
      )
        continue;
      const candidate = {
        seat,
        frame,
        ms,
        start: start.frame,
        kind: "hu",
        from: prior.key,
        origin: { key: prior.key, seat: prior.seat, codes: prior.codes },
        standing,
        opened,
      };
      // If this is also the next seat, an unseen draw could mean self-draw.
      // A partial row alone cannot decide between these origins.
      if (
        standing.length < 2 ||
        !standing.some((r) => r.backs >= size - 1) ||
        standing.some((r) => r.backs > size) ||
        (prior.seat + 1) % 4 === seat ||
        this.reveals.length ||
        prior.frame > standing.at(-1).frame
      ) {
        if (!this.previews.some((e) => e.seat === seat))
          this.previews.push(candidate);
        continue;
      }
      const key = "exit-" + seat + "-" + frame;
      this.ids.add(key);
      this.reveals.push({ ...candidate, key, basis: "partial_reveal" });
    }
  }

  linkCalls(entries, edits, at) {
    // Keep the action time separate from the first prefix that may use it.
    for (const proof of this.links) {
      if (
        proof.frame > at.frame ||
        !["short_transfer", "paired_landing"].includes(proof.basis)
      )
        continue;
      const i = entries.findIndex((e) => e.key === proof.from);
      const j = entries.findIndex(
        (e) => e.type === "set" && e.pack === proof.pack,
      );
      if (i > j && j >= 0) entries.splice(j, 0, ...entries.splice(i, 1));
    }
    super.linkCalls(entries, edits, at);
    for (const [i, e] of entries.entries()) {
      if (edits.has(e.key)) continue;
      const again = this.reappearances.get(e.key);
      if (
        again &&
        again.frame <= at.frame &&
        !edits.has(again.original) &&
        !entries.some((s) => s.type === "change" && s.pack === again.pack)
      ) {
        entries[i] = { ...e, resolved: true, reappeared: again };
      }
      if (e.basis !== "chow_forming") continue;
      const source = entries.find((p) => p.key === e.from);
      if (
        !source ||
        edits.get(source.key)?.ignored ||
        edits.get(source.key)?.codes ||
        edits.get(source.key)?.seat != null
      )
        continue;
      const set = entries.find(
        (s) =>
          s.type === "set" &&
          s.seat === 0 &&
          s.frame >= e.frame &&
          !edits.has(s.key) &&
          e.own.every((id) => s.ids.includes(id)) &&
          matchesCodes(s.codes, [...e.codes, ...source.codes]),
      );
      if (
        set &&
        (set.from === e.from ||
          entries.some(
            (m) =>
              m.type === "move" &&
              m.from === e.from &&
              m.pack === set.pack &&
              !edits.get(m.key)?.ignored,
          ))
      )
        entries[i] = { ...e, resolved: true };
    }
  }

  decision(key, rule, missing) {
    const d = super.decision(key, rule, missing);
    const proof = d.at?.turn?.proof;
    if (!d.view || !proof || d.play.correctedHand) return d;
    // A changed source or a corrected set can invalidate the earlier
    // subtraction even when the visible hand still has the expected length.
    const set = d.record.items.find(
      (e) => e.type === "set" && e.pack === proof.pack && e.current,
    );
    const origin = d.record.items.find(
      (e) => e.key === set?.from && e.taken === set?.key,
    );
    if (
      !set ||
      !origin ||
      set.seat !== 0 ||
      !matchesCodes(set.codes, [
        ...origin.codes,
        ...proof.contributions.map((t) => t.code),
      ])
    ) {
      delete d.view;
      d.blocked = "副露或来源已改变，请重新核对吃碰后的手牌";
    }
    return d;
  }

  export() {
    return {
      ...super.export(),
      revision: "18.3",
      edition: 1,
      previews: this.previews,
      restored: this.restored,
    };
  }
}
if (typeof module !== "undefined") module.exports = ContinuityBook;

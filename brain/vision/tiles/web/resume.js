"use strict";
// V18.4. Reconstruct a taken tile only inside the prefix where all of its
// witnesses exist. These are ledger entries, never new practice opportunities.
const ResumeParent =
  typeof module === "undefined"
    ? RecheckedBook
    : require("./continuity_recheck.js");
const resumeLive = (e) =>
  !e.resolved && !e.ignored && (e.type === "play" || e.type === "set");
const sameHand = (a, b) =>
  a.length === b.length && [...a].sort().join() === [...b].sort().join();
const trusted = (t) =>
  t.code &&
  !t.border &&
  !t.seat_pending &&
  !t.region_conflict &&
  !t.event_uncertain &&
  t.confidence >= 0.95 &&
  t.zone_score >= 0.9 &&
  t.seat_score >= 0.9 &&
  (t.state === "clear" ||
    (t.zone === "meld" && t.state === "small" && t.multi_frame));

class ResumeBook extends ResumeParent {
  constructor(options = {}) {
    super();
    this.options = { origin: true, order: true, ...options };
  }
  reset() {
    super.reset();
    this.origins = [];
    this.awaitRest = [];
    this.witnesses = [];
    this.landed = new Map();
    this.contradictions = new Map();
  }
  observeTurn(row) {
    super.observeTurn(row);
    const { tiles, frame, t_ms: ms, memory } = row;
    const hand = tiles.filter(
      (t) => t.seat === 0 && t.zone === "hand" && t.surface === "face",
    );
    const allClear =
      hand.length && hand.every((t) => trusted(t) && t.state === "clear");
    const witness = {
      frame,
      ms,
      hand: allClear ? hand.map((t) => t.code) : [],
      ready:
        memory.turn?.state === "ready" &&
        !memory.conflict &&
        !memory.hand_pending,
      visible: tiles
        .filter(
          (t) =>
            t.code &&
            (t.seat === 0 || t.zone !== "hand") &&
            ["river", "meld", "unknown", "hand"].includes(t.zone),
        )
        .map((t) => ({
          id: t.id,
          seat: t.seat,
          zone: t.zone,
          code: t.code,
          clear: !!trusted(t),
          direct: !t.inferred_link,
        })),
      transfers: row.changes.filter(
        (c) =>
          c.kind === "transfer" && c.previous === "hand" && c.zone === "river",
      ),
    };
    this.witnesses = this.witnesses.filter((w) => ms - w.ms <= 11000);
    this.witnesses.push(witness);
    if (this.options.order) this.lateLanding(row, witness);
    if (!this.options.origin) return;
    for (const p of this.origins) {
      if (!this.contradictions.has(p.pack) && this.fourth(witness, p)) {
        this.contradictions.set(p.pack, frame);
      }
    }
    this.awaitRest = this.awaitRest.filter((p) => {
      if (
        ms - p.ms > 18000 ||
        this.fourth(witness, p) ||
        this.entries.some(
          (e) => e.frame > p.setFrame && resumeLive(e) && e.seat === 0,
        ) ||
        witness.visible.some(
          (t) =>
            t.code === p.code &&
            (t.zone === "unknown" || t.zone === "hand" || t.zone === "river"),
        )
      )
        return false;
      p.streak = sameHand(witness.hand, p.rest) ? p.streak + 1 : 0;
      if (p.streak < 2) return true;
      this.origins.push({ ...p, frame, confirmedMs: ms });
      return false;
    });
    for (const set of this.entries) {
      if (
        set.frame !== frame ||
        set.basis !== "pack_confirmed" ||
        set.codes.length !== 3 ||
        new Set(set.codes).size !== 1 ||
        new Set(set.ids).size !== 3 ||
        this.links.some((l) => l.pack === set.pack)
      )
        continue;
      this.observePeng(set, witness, row);
    }
  }
  fourth(w, p) {
    const same = w.visible.filter((t) => t.code === p.code);
    return (
      same.some((t) => t.zone === "unknown") ||
      same.filter((t) => t.zone === "meld" && t.seat === p.seat).length > 3
    );
  }
  observePeng(set, now, row) {
    const code = set.codes[0],
      seat = set.seat,
      ids = set.ids;
    const last = this.entries.findLast(
      (e) => e.frame < now.frame && resumeLive(e),
    );
    if (
      !last ||
      last.type !== "play" ||
      last.codes[0] === code ||
      this.entries.some(
        (e) =>
          e !== set &&
          e.frame >= last.frame &&
          (e.type === "move" ||
            e.type === "change" ||
            (e !== last && resumeLive(e))),
      ) ||
      row.memory.items.some((t) => t.code === code && t.zone === "river") ||
      row.memory.packs.some(
        (p) => p.pack !== set.pack && p.seat === seat && p.codes.includes(code),
      )
    )
      return;
    const timeline = this.witnesses.filter((w) => w.frame > last.frame);
    const seen = (w) => w.visible.filter((t) => t.code === code);
    const close = (w) =>
      seen(w).filter(
        (t) =>
          t.zone === "meld" &&
          t.seat === seat &&
          ids.includes(t.id) &&
          t.clear &&
          t.direct,
      );
    const first = timeline.find((w) => close(w).length === 1);
    if (
      !first ||
      close(now).length !== 3 ||
      timeline.filter((w) => close(w).length === 1).length < 2 ||
      !timeline.some((w) => close(w).length === 2) ||
      now.ms - first.ms > 5000 ||
      timeline.some((w) =>
        seen(w).some(
          (t) =>
            t.zone === "unknown" ||
            (t.zone === "meld" && (!ids.includes(t.id) || t.seat !== seat)),
        ),
      )
    )
      return;
    const base = {
      seat,
      ids,
      pack: set.pack,
      code,
      setFrame: set.frame,
      frame: now.frame,
      ms: now.ms,
      actionMs: first.ms,
      actionFrame: first.frame,
      previous: last.key,
      confirmedMs: now.ms,
    };
    const drops = timeline.flatMap((w) =>
      seen(w)
        .filter((t) => t.zone === "river")
        .map((t) => ({
          ...t,
          frame: w.frame,
          ms: w.ms,
          transfers: w.transfers,
        })),
    );
    if (drops.length === 1) {
      const d = drops[0];
      if (
        d.clear &&
        Number.isInteger(d.seat) &&
        d.seat !== seat &&
        d.seat !== 0 &&
        d.seat === (last.seat + 1) % 4 &&
        !ids.includes(d.id) &&
        d.ms - last.ms <= 5000 &&
        first.ms > d.ms &&
        first.ms - d.ms <= 2400 &&
        d.transfers.some(
          (x) => x.id === d.id && x.code === code && x.seat === d.seat,
        ) &&
        !this.ids.has("play-" + d.id) &&
        !this.witnesses.some(
          (w) => w.frame > d.frame && w.visible.some((t) => t.id === d.id),
        )
      )
        this.origins.push({
          ...base,
          basis: "witnessed_transfer",
          source: d.seat,
          ref: { id: d.id, frame: d.frame, ms: d.ms },
        });
      return;
    }
    // A unique missing tile in two complete hands can certify the owner of
    // a peng only after the second standing hand has actually been seen.
    if (
      drops.length ||
      seat === 0 ||
      last.seat !== 3 ||
      first.ms - last.ms > 7000
    )
      return;
    const before = timeline.filter(
      (w) =>
        w.frame < first.frame &&
        w.ready &&
        w.hand.length === 14 &&
        w.hand.filter((c) => c === code).length === 1,
    );
    const prior = before.at(-1);
    if (
      before.length < 2 ||
      !sameHand(before.at(-2).hand, prior.hand) ||
      first.ms - prior.ms > 3500 ||
      timeline.some(
        (w) => w.frame >= first.frame && seen(w).some((t) => t.zone === "hand"),
      )
    )
      return;
    const ref = seen(prior).find((t) => t.zone === "hand" && t.seat === 0);
    if (!ref) return;
    this.awaitRest.push({
      ...base,
      basis: "hand_difference",
      source: 0,
      streak: 0,
      rest: prior.hand.filter((c) => c !== code),
      ref: { id: ref.id, frame: prior.frame, ms: prior.ms },
    });
  }
  lateLanding(row, witness) {
    for (const c of row.changes) {
      if (
        c.kind !== "discard" ||
        c.seat !== 0 ||
        c.reported_ms !== row.t_ms ||
        c.t_ms >= c.reported_ms ||
        c.reported_ms - c.t_ms > 1400
      )
        continue;
      const earlier = this.witnesses.find((w) => w.ms === c.t_ms);
      if (
        !earlier ||
        !earlier.transfers.some(
          (t) => t.id === c.id && t.code === c.code && t.seat === 0,
        )
      )
        continue;
      const matches = (w) =>
        w.visible.some(
          (t) =>
            t.id === c.id &&
            t.clear &&
            t.code === c.code &&
            t.zone === "river" &&
            t.seat === 0,
        );
      const held = this.witnesses.filter(
        (w) =>
          w.ready &&
          w.ms < c.t_ms &&
          c.t_ms - w.ms < 3000 &&
          w.visible.some(
            (t) =>
              t.id === c.id &&
              t.code === c.code &&
              t.zone === "hand" &&
              t.clear,
          ),
      );
      if (
        held.length < 2 ||
        !matches(earlier) ||
        !matches(witness) ||
        !witness.visible.some((t) => t.id === c.id && t.direct) ||
        this.witnesses.some(
          (w) =>
            w.ms > c.t_ms &&
            w.visible.some(
              (t) => t.id === c.id && (t.code !== c.code || t.zone !== "river"),
            ),
        ) ||
        this.entries.some(
          (e) => e.frame >= earlier.frame && e.id !== c.id && resumeLive(e),
        )
      )
        continue;
      const key = "play-" + c.id;
      const point = {
        frame: earlier.frame,
        ms: earlier.ms,
        seat: c.seat,
        code: c.code,
        confirmed: row.frame,
      };
      this.landed.set(key, point);
      this.landings.set(key, point);
    }
  }
  linkCalls(entries, edits, at) {
    super.linkCalls(entries, edits, at);
    for (const p of this.origins) {
      if (p.frame > at.frame || this.contradictions.get(p.pack) <= at.frame)
        continue;
      const i = entries.findIndex((e) => e.type === "set" && e.pack === p.pack);
      const set = entries[i],
        from = "resume-" + p.pack;
      if (
        !set ||
        set.proof ||
        set.from ||
        edits.has(set.key) ||
        edits.has(from) ||
        edits.has(p.previous) ||
        !sameHand(set.codes, [p.code, p.code, p.code]) ||
        entries.slice(0, i).findLast(resumeLive)?.key !== p.previous ||
        entries.some(
          (e) =>
            (e.type === "play" && e.id === p.ref.id) ||
            (e.type === "move" && e.pack === p.pack),
        ) ||
        at.publicTiles.some((t) => t.zone === "river" && t.code === p.code)
      )
        continue;
      entries[i] = {
        ...set,
        from,
        actionFrame: p.actionFrame,
        actionMs: p.actionMs,
        proof: p,
      };
      entries.splice(i, 0, {
        type: "play",
        basis: p.basis,
        key: from,
        id: p.ref.id,
        seat: p.source,
        codes: [p.code],
        frame: p.frame,
        ms: p.confirmedMs,
        actionFrame: p.ref.frame,
        actionMs: p.ref.ms,
        ref: p.ref,
        sourceOnly: true,
      });
    }
  }
  plays() {
    return super.plays().filter((e) => !e.sourceOnly);
  }
  gapProof(q, gap, rule) {
    return JSON.stringify([
      rule,
      this.last.segment,
      gap,
      q.order.filter((e) => e.actionFrame <= gap.frame),
      q.items
        .filter((e) => e.frame <= gap.frame)
        .map((e) => [e.key, e.seat, e.codes, e.from, !!e.ignored, !!e.pending]),
      q.exits.filter((e) => e.frame <= gap.frame),
    ]);
  }
  checkOrder(q, at, edits, rule) {
    const blocked = q.blocked;
    super.checkOrder(q, at, edits, rule);
    q.reviewedGaps = [];
    q.gaps = q.gaps.filter((g) => {
      if (!g.reason.startsWith("弃牌间隔较长") || q.invalidOrder) return true;
      const stamp = this.gapProof(q, g, rule);
      if (edits.get("interval-" + g.start + "-" + g.frame)?.stamp !== stamp)
        return true;
      q.reviewedGaps.push(g);
      return false;
    });
    if (!blocked && q.reviewedGaps.length) q.blocked = q.gaps[0]?.reason || "";
    return q;
  }
  confirmInterval(key, rule, missing, start, end) {
    const q = this.decision(key, rule, missing).record;
    const g = q?.gaps.find(
      (g) =>
        g.start === start &&
        g.frame === end &&
        g.reason.startsWith("弃牌间隔较长"),
    );
    if (
      !g ||
      q.invalidOrder ||
      !this.frames.has(start) ||
      !this.frames.has(end)
    )
      throw Error("间隔已改变，请重新核对");
    const editKey = "interval-" + start + "-" + end;
    this.ids.add(editKey);
    this.edit(editKey, { stamp: this.gapProof(q, g, rule) });
  }
  export() {
    return {
      ...super.export(),
      revision: "18.4",
      edition: 4,
      origins: this.origins,
      lateLandings: [...this.landed],
      intervals: [...this.edits].filter(([k]) => k.startsWith("interval-")),
    };
  }
}
if (typeof module !== "undefined") module.exports = ResumeBook;

"use strict";

const FirstBook =
  typeof module === "undefined" ? ContinuityBook : require("./continuity.js");
const stepEntry = (e) =>
  e.type === "play" || e.type === "set" || e.type === "change";
const sameFaces = (a, b) => [...a].sort().join() === [...b].sort().join();
const strong = (t) =>
  t.code &&
  t.state === "clear" &&
  t.confidence >= 0.97 &&
  !t.border &&
  !t.inferred_link;

// Use the separation relative to a tile's apparent width. Both readings
// must move together through a pan, even when the seat classifier drops out.
function offset(a, b) {
  if (a.quad?.length !== 4 || b.quad?.length !== 4) return null;
  const x = a.quad.map((p) => p[0]),
    y = a.quad.map((p) => p[1]);
  const scale = Math.max(
    Math.max(...x) - Math.min(...x),
    Math.max(...y) - Math.min(...y),
  );
  if (!(scale > 0)) return null;
  return [0, 1].map(
    (i) =>
      a.quad.reduce((sum, p, j) => sum + p[i] - b.quad[j][i], 0) / (4 * scale),
  );
}

class RecheckedBook extends FirstBook {
  reset() {
    super.reset();
    this.pair = null;
    this.riverPairs = [];
    this.packReturns = new Map();
    this.triples = new Map();
    this.pendingChow = null;
    this.chowOrigins = [];
    this.drawnRows = [[], [], [], []];
    this.kongs = new Map();
    this.holds = new Map();
    this.visibleHand = new Map();
    this.returns = new Map();
    this.contributionsBySeat = new Map();
  }
  observeTurn(row) {
    const { frame, t_ms: ms, changes } = row;
    for (const c of changes) {
      if (c.kind !== "transfer" || c.zone !== "meld" || c.seat == null)
        continue;
      if (c.previous === "hand")
        this.contributionsBySeat.set(c.id, {
          frame,
          ms,
          seat: c.seat,
          code: c.code,
        });
      if (c.previous === "river")
        this.returns.set(c.id, { frame, ms, seat: c.seat, code: c.code });
    }
    super.observeTurn(row);
    this.pairedRiver(row);
    this.returnToPack(row);
    this.checkTriple(row);
    this.checkChow(row);
    this.directKong(row);
    this.inspectHand(row);
    this.visibleHand = new Map(
      row.tiles
        .filter((t) => t.zone === "hand" && t.seat === 0 && strong(t))
        .map((t) => [t.id, t.code]),
    );
  }

  checkFormation(row) {
    super.checkFormation(row);
    const { frame, t_ms: ms, tiles, memory } = row;
    const source = this.entries.findLast(stepEntry);
    if (
      source?.type !== "play" ||
      source.seat !== 3 ||
      ms - source.ms > 5000 ||
      this.ids.has("chow-" + source.key) ||
      this.links.some((l) => l.from === source.key)
    )
      return;
    // Two contributed IDs may have split zone votes while the actual
    // upstream tile is already visible. Keep the uncertain face out of
    // the counts. A later confirmed pack can resolve this check.
    const arrival = tiles.find(
      (t) =>
        t.id === source.id &&
        t.zone === "meld" &&
        t.seat === 0 &&
        t.code === source.codes[0] &&
        strong(t) &&
        t.zone_score >= 0.9,
    );
    if (!arrival) return;
    const own = tiles.filter(
      (t) =>
        strong(t) &&
        !t.event_uncertain &&
        this.current?.hand.some(
          (r) => r.id === t.id && r.code === t.code && ms - r.ms <= 4500,
        ) &&
        !memory.packs.some((p) => p.ids.includes(t.id)),
    );
    const moved = own.filter(
      (t) => t.zone === "meld" && t.seat === 0 && t.zone_score >= 0.9,
    );
    const pending = own.filter((t) => t.zone === "unknown" && t.seat == null);
    for (const a of moved)
      for (const b of pending) {
        if (FirstBook.meld([a.code, b.code, arrival.code]) !== "吃") continue;
        if (
          ![a, arrival].every((x) =>
            this.reads.some(
              (r) =>
                r.zone === "meld" &&
                r.seat === 0 &&
                r.frame === frame - 1 &&
                r.id === x.id &&
                r.code === x.code,
            ),
          )
        )
          continue;
        this.add({
          key: "chow-" + source.key,
          basis: "forming",
          type: "check",
          seat: 0,
          frame,
          ms,
          own: [a.id, b.id],
          ids: [a.id, b.id, arrival.id],
          codes: [arrival.code],
          from: source.key,
          ref: { frame, ms, id: a.id },
          reason: "上家弃牌进入本人副露，另有手牌分区待核对",
        });
        return;
      }
  }

  inspectHand({ memory, frame, t_ms: ms, tiles }) {
    if (memory.turn?.state !== "ready") return;
    const set = this.entries.findLast(stepEntry);
    if (set?.type !== "set" || set.seat !== 0 || ms - set.ms > 900) return;
    const hand = memory.items.filter((t) => t.zone === "hand");
    const before = this.current;
    if (
      before?.turn?.state === "ready" &&
      before.hand.length === hand.length &&
      !sameFaces(
        before.hand.map((t) => t.code),
        hand.map((t) => t.code),
      )
    ) {
      this.holds.set(frame, "吃碰后连续整手读数不一致，请回看余牌");
    } else if (
      set.frame === frame &&
      hand.length &&
      hand.every((t) => t.ms < ms) &&
      tiles.some(
        (t) =>
          t.zone === "hand" &&
          t.seat === 0 &&
          !t.code &&
          // Only the onset of a new loss of visibility marks a possible
          // throw. An existing occlusion during a transfer is not a new one.
          hand.some(
            (x) => x.id === t.id && x.code === this.visibleHand.get(x.id),
          ) &&
          this.moving.get(t.id)?.ms >= ms - 1000,
      )
    ) {
      this.holds.set(frame, "成组时手牌已移动且牌面不清，请核对出牌前时点");
    }
  }

  pairedRiver({ frame, t_ms: ms, tiles, memory }) {
    const reliable = (t) =>
      strong(t) &&
      t.zone === "river" &&
      t.seat > 0 &&
      t.seat_score >= 0.95 &&
      t.zone_score >= 0.95 &&
      !t.seat_pending &&
      !t.event_uncertain;
    const last = this.entries.findLast(stepEntry);
    const pair = this.pair;
    this.pair = null;
    if (
      pair &&
      last?.key === pair.previous &&
      frame === pair.last + 1 &&
      ms - pair.ms <= 1200 &&
      !memory.items.some(
        (t) => t.id === pair.fresh.id || t.id === pair.known.id,
      )
    ) {
      const both = [pair.fresh, pair.known].map((original) =>
        tiles.find(
          (t) =>
            t.id === original.id &&
            strong(t) &&
            t.zone === "unknown" &&
            t.seat == null &&
            t.event_uncertain &&
            t.code === original.code,
        ),
      );
      if (both.every(Boolean)) {
        const now = offset(...both);
        if (
          now &&
          Math.hypot(...now.map((x, i) => x - pair.offset[i])) < 0.35
        ) {
          if (frame - pair.frame < 3) this.pair = { ...pair, last: frame };
          else {
            const ref = pair.fresh;
            this.riverPairs.push({ ...pair, confirmed: frame });
            this.add({
              key: "play-" + ref.id,
              frame,
              ms,
              type: "play",
              basis: "paired_pan",
              seat: ref.seat,
              codes: [ref.code],
              id: ref.id,
              ref,
              peer: pair.known,
              actionFrame: ref.frame,
              actionMs: ref.ms,
            });
          }
        }
      }
    }
    if (last?.type === "play" && ms - last.ms <= 5000 && !this.pair) {
      const visible = tiles.filter(reliable);
      const additions = visible.filter(
        (t) =>
          t.status === "new" &&
          t.seen === 1 &&
          t.seat === last.seat + 1 &&
          !this.ids.has("play-" + t.id) &&
          !memory.items.some(
            (e) =>
              e.id === t.id ||
              (e.zone === "river" && e.seat === t.seat && e.code === t.code),
          ),
      );
      if (additions.length === 1) {
        const fresh = additions[0];
        const refs = visible.filter(
          (t) =>
            t.seat === fresh.seat &&
            t.code !== fresh.code &&
            memory.items.some(
              (v) =>
                v.zone === "river" &&
                v.frame < frame &&
                v.id === t.id &&
                v.seat === t.seat &&
                v.code === t.code,
            ) &&
            this.entries.some(
              (e) =>
                e.type === "play" &&
                e.id === t.id &&
                e.seat === t.seat &&
                e.codes[0] === t.code &&
                e.frame < last.frame &&
                !this.links.some((l) => l.from === e.key),
            ),
        );
        const nearby = refs
          .map((t) => [t, offset(fresh, t)])
          .filter(
            ([, d]) => d && Math.hypot(...d) >= 0.4 && Math.hypot(...d) <= 1.15,
          );
        if (nearby.length === 1) {
          const ref = ({ id, code, seat, zone }) => ({
            id,
            code,
            seat,
            zone,
            frame,
            ms,
          });
          this.pair = {
            frame,
            ms,
            last: frame,
            previous: last.key,
            fresh: ref(fresh),
            known: ref(nearby[0][0]),
            offset: nearby[0][1],
          };
        }
      }
    }
    for (const pair of this.riverPairs) {
      if (pair.ended) continue;
      const refs = [pair.fresh, pair.known];
      if (
        refs.some(
          (r) =>
            memory.items.some(
              (t) =>
                t.id === r.id ||
                (t.zone === "river" && t.seat === r.seat && t.code === r.code),
            ) ||
            tiles.some(
              (t) =>
                t.id === r.id &&
                ((t.zone === "moving" && !t.event_uncertain) ||
                  t.zone === "meld" ||
                  (t.code && t.code !== r.code) ||
                  (t.seat != null && t.seat !== r.seat)),
            ) ||
            this.entries.some((e) => e.type === "move" && e.id === r.id),
        )
      ) {
        pair.ended = frame;
        continue;
      }
      if (
        tiles.some(
          (t) => t.zone === "moving" && refs.some((r) => r.id === t.id),
        )
      ) {
        pair.suspended = frame;
        pair.streak = 0;
      }
      if (pair.suspended != null) {
        const readings = refs.map((r) =>
          tiles.find(
            (t) =>
              t.id === r.id &&
              t.code === r.code &&
              strong(t) &&
              t.zone === "unknown",
          ),
        );
        const d = readings.every(Boolean) && offset(...readings);
        pair.streak =
          d && Math.hypot(...d.map((v, i) => v - pair.offset[i])) < 0.35
            ? pair.streak + 1
            : 0;
        if (pair.streak < 3) continue;
        pair.resumed = frame;
        delete pair.suspended;
      }
      memory.items = [...memory.items, ...refs];
    }
  }

  returnToPack({ frame, t_ms: ms, memory }) {
    // A river re-read of a returning *member* of a pung is not another play.
    for (const drop of this.entries) {
      if (
        drop.basis !== "river_reads" ||
        this.packReturns.has(drop.key) ||
        ms - drop.ms > 8000
      )
        continue;
      const x = this.returns.get(drop.id);
      if (
        !x ||
        x.frame <= drop.frame ||
        x.seat !== drop.seat ||
        x.code !== drop.codes[0] ||
        this.entries.some((e) => e.type === "move" && e.from === drop.key) ||
        memory.items.some((t) => t.zone === "river" && t.id === drop.id)
      )
        continue;
      const p = memory.packs.find(
        (p) =>
          p.kind === "pung" &&
          p.frame === frame &&
          p.seat === drop.seat &&
          p.codes[0] === x.code &&
          !p.disputed &&
          p.ids.includes(drop.id),
      );
      const old =
        p &&
        this.entries.find(
          (e) =>
            e.type === "set" &&
            e.pack === p.pack &&
            e.frame < drop.ref.frame &&
            e.seat === p.seat &&
            sameFaces(e.codes, p.codes),
        );
      if (
        old &&
        this.reads.filter(
          (t) =>
            t.id === drop.id &&
            t.frame >= x.frame &&
            t.seat === x.seat &&
            t.code === x.code &&
            t.zone === "meld",
        ).length >= 2
      )
        this.packReturns.set(drop.key, {
          frame,
          original: old.key,
          pack: p.pack,
        });
    }
  }

  checkTriple({ frame, t_ms: ms, tiles, memory }) {
    for (const move of this.entries) {
      if (
        move.basis !== "river_to_meld" ||
        !move.seat ||
        ms - move.ms > 4800 ||
        this.links.some((p) => p.from === move.from) ||
        this.entries.some((e) => e.type === "set" && e.frame >= move.frame)
      )
        continue;
      const ref = this.entries.find((e) => e.key === move.from);
      if (
        !ref ||
        ref.seat === move.seat ||
        this.entries.some(
          (e) => stepEntry(e) && e.frame > ref.frame && e.frame < frame,
        )
      )
        continue;
      const group = memory.items.filter(
        (t) =>
          t.zone === "meld" &&
          t.pack == null &&
          t.seat === move.seat &&
          t.code === ref.codes[0],
      );
      if (
        group.length !== 3 ||
        !group.some((t) => t.id === ref.id) ||
        memory.items.some((t) => t.zone === "river" && t.id === ref.id)
      )
        continue;
      const ids = group.map((t) => t.id);
      const trial = this.triples.get(move.key);
      if (
        !trial &&
        group.every(
          (t) =>
            t.frame === frame &&
            tiles.some(
              (v) =>
                v.id === t.id &&
                v.zone === "meld" &&
                v.seat === move.seat &&
                v.code === t.code &&
                v.seat_score >= 0.95 &&
                v.zone_score >= 0.95 &&
                v.confidence >= 0.95 &&
                !v.inferred_link &&
                !v.border,
            ),
        ) &&
        ids.some(
          (id) =>
            id !== ref.id &&
            this.contributionsBySeat.get(id)?.seat === move.seat &&
            this.contributionsBySeat.get(id).frame >= move.frame,
        )
      )
        this.triples.set(move.key, { ids, frame });
      if (
        !trial ||
        !ids.every((id) => trial.ids.includes(id)) ||
        !this.entries.some(
          (e) => e.type === "play" && e.frame === frame && e.seat === move.seat,
        )
      )
        continue;
      const reread = this.reads.filter(
        (r) =>
          r.frame > trial.frame &&
          r.frame < frame &&
          r.seat === move.seat &&
          r.zone === "meld" &&
          r.code === ref.codes[0] &&
          ids.includes(r.id),
      );
      if (
        !reread.some((t) => t.id === ref.id) ||
        !reread.some((t) => t.id !== ref.id)
      )
        continue;
      const pack = "triple-" + ref.id;
      this.add({
        key: "set-" + pack,
        pack,
        frame,
        ms,
        seat: move.seat,
        type: "set",
        basis: "observed_triple",
        ref: group[0],
        codes: group.map((t) => t.code),
        ids,
        source: ref.key,
        seen: trial.frame,
      });
      this.links.push({
        frame,
        ms,
        basis: "observed_triple",
        from: ref.key,
        source: ref.seat,
        seat: move.seat,
        pack,
        code: ref.codes[0],
        actionFrame: move.frame,
        actionMs: move.ms,
      });
    }
  }

  checkChow({ frame, t_ms: ms, tiles, memory }) {
    // A right-hand chow requires the wearer's throw. Verify both contributions
    // and a later independent full standing hand before identifying the source.
    // Never submit a comparison for the throw inferred in this way.
    const pending = this.pendingChow;
    if (pending) {
      const { set, prior, arrival, rest } = pending;
      if (
        ms - set.ms > 14000 ||
        this.entries.some(
          (e) => e.frame > set.frame && e.seat === 0 && stepEntry(e),
        ) ||
        memory.hand_pending ||
        memory.conflict
      )
        this.pendingChow = null;
      else {
        const visible = tiles.filter((t) => t.zone === "hand" && t.seat === 0);
        if (
          visible.length === rest.length &&
          visible.every(
            (t) => strong(t) && t.seat_score >= 0.95 && t.zone_score >= 0.95,
          ) &&
          sameFaces(
            visible.map((t) => t.code),
            rest,
          )
        ) {
          pending.hits = frame === pending.last + 1 ? pending.hits + 1 : 1;
          pending.last = frame;
          if (pending.hits >= 3) {
            const key = "chow-source-" + set.pack;
            this.add({
              key,
              frame,
              ms,
              type: "play",
              seat: 0,
              codes: [arrival.code],
              basis: "chow_source",
              ref: arrival,
              // Order this interval at the last complete hand. The exact
              // throw is unobserved, so the interval is not a landing time.
              actionFrame: prior.frame,
              actionMs: prior.ms,
              through: arrival.frame,
              before: prior.frame,
              after: frame,
            });
            this.chowOrigins.push({
              key,
              frame,
              ms,
              pack: set.pack,
              code: arrival.code,
              seat: 1,
              source: 0,
              from: key,
              actionFrame: arrival.frame,
              actionMs: arrival.ms,
              basis: "chow_source",
            });
            this.pendingChow = null;
          }
        }
      }
    }
    const set = this.entries.find(
      (e) =>
        e.frame === frame &&
        e.type === "set" &&
        e.seat === 1 &&
        FirstBook.meld(e.codes) === "吃",
    );
    if (!set || this.links.some((p) => p.pack === set.pack)) return;
    const previous = this.entries.findLast(
      (e) => e.frame < frame && stepEntry(e),
    );
    if (
      previous?.type !== "play" ||
      previous.seat !== 3 ||
      ms - previous.ms > 9500 ||
      this.entries.some((e) => e.frame >= previous.frame && e.type === "move")
    )
      return;
    const given = set.ids.filter((i) => {
      const x = this.contributionsBySeat.get(i);
      return (
        x &&
        x.seat === 1 &&
        x.frame > previous.frame &&
        set.codes.includes(x.code) &&
        tiles.some(
          (t) =>
            t.id === i &&
            t.seat === 1 &&
            t.zone === "meld" &&
            t.code === x.code,
        )
      );
    });
    if (given.length !== 2) return;
    const reads = this.reads.filter(
      (t) =>
        t.zone === "meld" &&
        t.seat === 1 &&
        set.ids.includes(t.id) &&
        !given.includes(t.id) &&
        t.frame > previous.frame,
    );
    if (
      reads.length < 2 ||
      !reads.every((t) => t.code === reads[0].code) ||
      !sameFaces(set.codes, [
        reads[0].code,
        ...given.map((id) => this.contributionsBySeat.get(id).code),
      ])
    )
      return;
    const arrival = reads[0];
    let prior;
    for (let i = arrival.frame - 1; i > previous.frame; i--) {
      const f = this.frames.get(i);
      if (!f || arrival.ms - f.ms > 3500 || f.blocked) break;
      if (f.turn?.state === "ready") {
        prior = f;
        break;
      }
    }
    if (
      !prior ||
      prior.hand.length !==
        14 - 3 * memory.packs.filter((p) => p.seat === 0).length
    )
      return;
    const rest = prior.hand.map((t) => t.code);
    const pos = rest.indexOf(arrival.code);
    if (pos < 0) return;
    rest.splice(pos, 1);
    this.pendingChow = { set, prior, rest, arrival, last: frame, hits: 0 };
  }

  directKong({ frame, memory }) {
    for (const u of memory.updates) {
      if (u.kind !== "pack_upgraded" || this.kongs.has(u.pack)) continue;
      const link = this.links.find(
        (p) => p.pack === u.pack && p.basis === "group_track",
      );
      if (
        !link ||
        !this.entries.some(
          (e) =>
            e.type === "move" &&
            e.basis === "group_arrival" &&
            e.from === link.from,
        )
      )
        continue;
      const play = this.entries.find(
        (e) =>
          e.type === "play" &&
          e.seat === u.seat &&
          e.frame > link.actionFrame &&
          e.frame < link.frame,
      );
      if (!play || frame - link.frame > 6 || u.ids.length !== 4) continue;
      const early = u.ids.every(
        (id) =>
          this.entries.some(
            (e) =>
              e.type === "move" &&
              e.from === link.from &&
              e.frame < play.frame &&
              e.arrivals?.includes(id),
          ) ||
          (this.arrivals.get([id, u.seat, link.code].join("/"))?.frame >=
            link.actionFrame &&
            this.arrivals.get([id, u.seat, link.code].join("/")).frame <
              play.frame) ||
          this.reads.some(
            (t) =>
              t.id === id &&
              t.zone === "meld" &&
              t.seat === u.seat &&
              t.code === link.code &&
              t.frame >= link.actionFrame &&
              t.frame < play.frame,
          ),
      );
      if (early) this.kongs.set(u.pack, { frame, play: play.key });
    }
  }

  reviewReveals(row) {
    super.reviewReveals(row);
    // A partly eclipsed back is accepted only when the same row turns over.
    // The player must be next, with no matching recent response window.
    for (let seat = 1; seat <= 3; seat++) {
      const history = this.drawnRows[seat];
      history.push(
        row.tiles
          .filter(
            (t) =>
              t.seat === seat &&
              t.zone === "hand" &&
              !t.border &&
              t.seat_score >= 0.95 &&
              t.zone_score >= 0.5,
          )
          .map(({ id, surface }) => ({ id, surface })),
      );
      if (history.length > 12) history.shift();
      const e = this.reveals.find(
        (e) => e.frame === row.frame && e.seat === seat && e.kind === "unknown",
      );
      if (!e) continue;
      const count =
        13 - 3 * row.memory.packs.filter((p) => p.seat === seat).length;
      const prior = this.entries.findLast(stepEntry);
      if (
        prior?.type !== "play" ||
        (prior.seat + 1) % 4 !== seat ||
        count < 4 ||
        e.opened[0].ms - prior.ms <= 2200 ||
        e.opened[0].ms - prior.ms > 5000 ||
        !e.opened.every((r) => r.faces >= Math.ceil(0.65 * count))
      )
        continue;
      const visible = new Set(
        history
          .slice(-3)
          .flat()
          .filter((t) => t.surface === "face")
          .map((t) => t.id),
      );
      const back = history
        .slice(0, -3)
        .find(
          (h) =>
            h.length === count + 1 &&
            h.every((t) => t.surface === "back") &&
            h.filter((t) => visible.has(t.id)).length >=
              Math.ceil(0.65 * count),
        );
      if (back && e.standing.length >= 3) {
        e.kind = "self";
        e.basis = "drawn_row";
        e.backIds = back.map((t) => t.id);
      }
    }
  }

  linkCalls(entries, edits, at) {
    super.linkCalls(entries, edits, at);
    // A delayed formal pack replaces a provisional triple. Retain both
    // observations, but consume the source only once and only at this prefix.
    for (const [i, e] of entries.entries()) {
      if (e.basis !== "observed_triple" || !e.proof || edits.has(e.key))
        continue;
      const j = entries.findIndex(
        (s) =>
          s.type === "set" &&
          s.basis === "pack_confirmed" &&
          s.frame > e.frame &&
          s.seat === e.seat &&
          sameFaces(s.codes, e.codes) &&
          s.ids.filter((id) => e.ids.includes(id)).length >= 2 &&
          !edits.has(s.key) &&
          !s.proof,
      );
      if (j < 0) continue;
      entries[i] = { ...e, resolved: true, incorporated: entries[j].key };
      entries[j] = {
        ...entries[j],
        from: e.from,
        actionFrame: e.actionFrame,
        actionMs: e.actionMs,
        proof: { ...e.proof, pack: entries[j].pack, frame: entries[j].frame },
      };
    }
    for (const [i, e] of entries.entries()) {
      const again = this.packReturns.get(e.key);
      if (
        again &&
        again.frame <= at.frame &&
        !edits.has(e.key) &&
        !edits.has(again.original)
      )
        entries[i] = { ...e, resolved: true, reappeared: again };
      const kong = this.kongs.get(e.pack);
      if (
        kong &&
        kong.frame <= at.frame &&
        e.type === "set" &&
        e.proof &&
        !edits.has(e.key) &&
        !edits.has(kong.play) &&
        !entries.some(
          (x) => x.pack === e.pack && x.type === "change" && edits.has(x.key),
        )
      )
        entries[i] = {
          ...e,
          proof: { ...e.proof, basis: "kong_transfer", frame: kong.frame },
        };
    }
    for (const p of this.chowOrigins) {
      if (p.frame > at.frame) continue;
      const i = entries.findIndex((e) => e.key === p.key);
      const j = entries.findIndex((e) => e.type === "set" && e.pack === p.pack);
      if (i < 0 || j < 0) continue;
      const set = entries[j];
      if (
        !edits.has(set.key) &&
        !edits.get(p.key)?.ignored &&
        !edits.get(p.key)?.codes &&
        edits.get(p.key)?.seat == null
      )
        entries[j] = {
          ...set,
          from: p.key,
          actionFrame: p.actionFrame,
          actionMs: p.actionMs,
          proof: { ...p, ms: set.ms, confirmedMs: p.ms },
        };
      entries.splice(j, 0, ...entries.splice(i, 1));
    }
  }
  decision(key, rule, missing) {
    if (this.chowOrigins.some((p) => p.key === key)) {
      const play = this.plays().find((e) => e.key === key);
      if (play && !play.correctedHand)
        return {
          play,
          actual: play.codes[0],
          blocked: "仅从下家吃牌和手牌变化追认来源，请核对弃牌时点",
        };
    }
    const d = super.decision(key, rule, missing);
    if (d.view && !d.play.correctedHand && this.holds.has(d.at.frame)) {
      delete d.view;
      d.blocked = this.holds.get(d.at.frame);
    }
    return d;
  }
  export() {
    return {
      ...super.export(),
      edition: 3,
      handChecks: [...this.holds],
      riverPairs: this.riverPairs,
      packReturns: [...this.packReturns],
      chowOrigins: this.chowOrigins,
    };
  }
}
if (typeof module !== "undefined") module.exports = RecheckedBook;

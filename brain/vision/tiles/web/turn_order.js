"use strict";

// One ledger per continuous recording. The recognizer never receives these edits.
const PreviousBook =
  typeof module === "undefined" ? ReplayBook : require("./replay.js");
const live = (e) => !e.ignored && !e.resolved;
const action = (e) => live(e) && ["play", "set"].includes(e.type);
const otherSeat = (s) => Number.isInteger(s) && s >= 1 && s <= 3;
const nextSeat = (seat, active) =>
  active.length < 2 ? null : (active.find((s) => s > seat) ?? active[0]);

class TurnBook extends PreviousBook {
  reset() {
    super.reset();
    this.rule = "";
    this.reveals = [];
    this.exits = [];
    this.rows = [[], [], [], []];
    this.links = [];
    this.arrivals = new Map();
    this.transfers = new Map();
    this.moving = new Map();
    this.upgrades = new Map();
    this.contributed = new Map();
    this.riverRead = new Map();
    this.landings = new Map();
  }
  observeTurn(row) {
    const { frame, t_ms: ms, memory } = row;
    // The confirmation can be a frame later than the physical landing.
    // Keep both times. The earlier observation never commits a play.
    for (const event of row.changes) {
      const read = this.riverRead.get(event.id);
      if (
        event.kind === "discard" &&
        read &&
        event.t_ms === read.ms &&
        read.seat === event.seat &&
        read.code === event.code &&
        event.reported_ms === ms
      )
        this.landings.set("play-" + event.id, read);
    }
    this.riverRead.clear();
    for (const t of row.tiles)
      if (
        t.zone === "river" &&
        t.code &&
        t.seat != null &&
        !t.seat_pending &&
        !t.event_uncertain
      )
        this.riverRead.set(t.id, { frame, ms, seat: t.seat, code: t.code });
    // Only orientation and counts enter the proof. No hidden face values.
    for (let seat = 1; seat <= 3; seat++) {
      if (this.reveals.some((e) => e.seat === seat)) continue;
      const hand = row.tiles.filter(
        (t) =>
          t.zone === "hand" &&
          t.seat === seat &&
          !t.border &&
          t.seat_score >= 0.8 &&
          t.zone_score >= 0.65,
      );
      const backs = hand.filter((t) => t.surface === "back").length;
      const faces = hand.filter((t) => t.surface === "face").length;
      const reads = (this.rows[seat] = this.rows[seat].filter(
        (r) => ms - r.ms <= 2400,
      ));
      reads.push({ frame, ms, backs, faces });
      const size = 13 - 3 * memory.packs.filter((p) => p.seat === seat).length;
      const opened = reads.slice(-3);
      if (
        size < 4 ||
        opened.length < 3 ||
        ms - opened[0].ms < 300 ||
        !opened.every(
          (r) => r.backs <= 1 && r.faces >= Math.max(4, Math.ceil(size / 2)),
        )
      )
        continue;
      // With one occluded back require a longer row of exposed faces, across
      // all three observations. Never decide from a skip or a time gap alone.
      const partial =
        size >= 7 && opened.every((r) => r.faces >= Math.ceil(size * 0.6));
      const standing = reads.filter(
        (r) =>
          r.frame < opened[0].frame &&
          r.backs >= size - Number(partial) &&
          r.faces <= 1,
      );
      if (standing.length < 2 || opened[0].ms - standing.at(-1).ms > 1400)
        continue;
      const from = this.entries.findLast(
        (e) => e.type === "play" && e.frame < opened[0].frame,
      );
      const drawn = standing.filter((r) => r.backs === size + 1).length >= 2;
      const response =
        from && from.seat !== seat && opened[0].ms - from.ms <= 2200;
      const kind =
        response && !drawn ? "hu" : !response && drawn ? "self" : "unknown";
      const key = "exit-" + seat + "-" + frame;
      this.ids.add(key);
      this.reveals.push({
        key,
        seat,
        kind,
        from: kind === "hu" ? from.key : undefined,
        origin:
          kind === "hu"
            ? { key: from.key, seat: from.seat, codes: from.codes }
            : undefined,
        frame,
        ms,
        basis: "reveal",
        start: opened[0].frame,
        standing,
        opened,
      });
    }
    this.observeClaims(row);
  }
  confirmExit(frame, seat, kind, from) {
    const at = this.frames.get(frame);
    if (!at || !otherSeat(seat) || !["hu", "self"].includes(kind))
      throw Error("请核对本段帧号、和牌座位与方式");
    const q = this.replay(at, false, "sc-v1");
    const prior = q.items.findLast(action);
    if (
      kind === "hu" &&
      (!from ||
        prior?.key !== from ||
        prior.type !== "play" ||
        prior.seat === seat ||
        prior.taken ||
        prior.pending ||
        prior.frame >= frame)
    )
      throw Error("请选择亮牌前尚未被取走的最近弃牌");
    if (kind === "self" && (from || q.expected !== seat))
      throw Error("自摸座位与当时的顺序不符");
    if (this.departures(at, this.edits).some((e) => e.seat === seat))
      throw Error("该座位已有离场记录，请先撤销或排除原记录");
    const key = "manual-exit-" + ++this.sequence;
    this.ids.add(key);
    this.exits.push({
      key,
      frame,
      ms: at.ms,
      seat,
      kind,
      from,
      basis: "manual",
      start: frame,
      origin:
        kind === "hu"
          ? { key: prior.key, seat: prior.seat, codes: prior.codes }
          : undefined,
    });
    this.edit(key, { accepted: true });
    return key;
  }
  departures(at, edits) {
    if (!at) return [];
    return [...this.reveals, ...this.exits]
      .filter(
        (e) =>
          e.frame <= at.frame &&
          (e.basis !== "manual" || edits.get(e.key)?.accepted) &&
          !edits.get(e.key)?.ignored,
      )
      .sort((a, b) => a.frame - b.frame);
  }
  checkOrder(q, at, edits, rule) {
    const active = (q.activeSeats = [0, 1, 2, 3]);
    const gaps = (q.gaps = []);
    const exits = (q.exits = []);
    const sequence = (q.order = []);
    const steps = q.items
      .filter(
        (e) =>
          action(e) ||
          (live(e) &&
            !e.pending &&
            e.basis === "pack_upgraded" &&
            !q.items.some(
              (s) => s.pack === e.pack && s.proof?.basis === "kong_transfer",
            )),
      )
      .map((e) => ({
        ...e,
        actionFrame: e.actionFrame ?? e.frame,
        actionMs: e.actionMs ?? e.ms,
      }));
    if (rule === "sc-v1") {
      for (const e of this.departures(at, edits))
        steps.push({
          ...e,
          type: "exit",
          actionFrame: e.start,
          actionMs: this.frames.get(e.start).ms,
        });
    }
    steps.sort((a, b) => a.actionFrame - b.actionFrame);
    let previous = null,
      expected = null,
      clock = null;
    const gap = (e, reason, invalid = false) => {
      gaps.push({
        start: previous?.actionFrame ?? e.actionFrame,
        frame: e.actionFrame,
        expected,
        reason,
      });
      if (invalid) q.invalidOrder = true;
    };
    for (const e of steps) {
      sequence.push({
        key: e.key,
        seat: e.seat,
        actionFrame: e.actionFrame,
        frame: e.frame,
        from: e.from,
      });
      if (active.length < 2 || !active.includes(e.seat)) {
        gap(e, "已离场座位出现新动作或重复离场", true);
        continue;
      }
      if (e.type === "exit") {
        if (
          e.origin &&
          (e.origin.key !== previous?.key ||
            e.origin.seat !== previous.seat ||
            e.origin.codes.join() !== previous.codes?.join())
        ) {
          gap(e, "离场确认的原动作已更正", true);
          continue;
        }
        if (clock != null && e.actionMs - clock > 5000)
          gap(e, "离场前的动作间隔较长，请核对");
        if (
          e.kind === "hu" &&
          previous?.type === "play" &&
          previous.key === e.from &&
          !previous.taken &&
          !previous.pending &&
          previous.seat !== e.seat
        ) {
          active.splice(active.indexOf(e.seat), 1);
          expected = nextSeat(previous.seat, active);
        } else if (e.kind === "self" && expected === e.seat) {
          active.splice(active.indexOf(e.seat), 1);
          expected = nextSeat(e.seat, active);
          previous = e;
        } else {
          gap(e, "亮牌的来源或和牌方式待核对", true);
          continue;
        }
        exits.push(e);
        clock = e.ms;
        continue;
      }
      if (e.type === "play" || e.type === "change") {
        const landing = this.landings.get(e.key);
        const observed =
          landing &&
          landing.frame < e.frame &&
          !edits.has(e.key) &&
          landing.ms >= clock &&
          e.seat === landing.seat &&
          e.codes[0] === landing.code;
        if (observed) sequence.at(-1).landing = landing.frame;
        if (previous && (observed ? landing.ms : e.actionMs) - clock > 5000)
          gap(e, "弃牌间隔较长，核对是否漏记吃碰杠");
        if (expected != null && e.seat !== expected) gap(e, "出牌顺序有缺口");
        expected = e.type === "change" ? e.seat : nextSeat(e.seat, active);
      } else {
        if (!e.pending && e.from !== "self" && e.from !== previous?.key)
          gap(e, "副露与来源弃牌之间仍有其他动作", true);
        if (e.from === "self" && expected != null && e.seat !== expected)
          gap(e, "暗杠与摸牌顺序不符", true);
        expected = e.seat;
      }
      previous = e;
      clock =
        e.type === "set" || e.type === "change"
          ? (e.proof?.ms ?? e.ms)
          : e.actionMs;
    }
    q.expected = expected;
    const ready = ["ready", "pending"].includes(at?.turn?.state);
    if (previous && !ready && at.ms - clock > 5000)
      gap({ actionFrame: at.frame }, "较长时间未确认新动作");
    if (previous && ready && expected !== 0)
      gap({ actionFrame: at.frame }, "本人回合与出牌顺序不符");
    if (active.length < 2) gap({ actionFrame: at.frame }, "本盘已结束", true);
    if (!q.blocked && gaps.length) q.blocked = gaps[0].reason;
    return q;
  }
  observeClaims(row) {
    const { frame, t_ms: ms, memory } = row;
    const point = { frame, ms };
    for (const u of memory.updates) {
      if (u.kind === "distinct_landing")
        this.riverSeats.set(u.observation.id, u.observation.seat);
      if (u.kind === "group_box")
        this.add({
          ...point,
          key: "group-box-" + u.origin.id,
          type: "check",
          basis: u.kind,
          seat: u.origin.seat,
          codes: [u.origin.code],
          ref: u.origin,
          reason: "边缘读数可能覆盖整组副露，未计为弃牌，请核对",
          evidence: u,
        });
    }
    for (const t of row.tiles) {
      if (t.zone === "moving") this.moving.set(t.id, point);
      if (
        t.zone === "meld" &&
        t.code &&
        t.seat != null &&
        t.seat_score >= 0.9 &&
        t.zone_score >= 0.9
      ) {
        const key = [t.id, t.seat, t.code].join("/");
        if (!this.arrivals.has(key))
          this.arrivals.set(key, { ...point, id: t.id });
      }
    }
    for (const t of row.changes) {
      if (
        t.kind === "transfer" &&
        t.previous === "hand" &&
        t.zone === "meld" &&
        t.seat === 0 &&
        t.code
      )
        this.contributed.set(t.id, { ...point, code: t.code });
      if (
        t.kind === "transfer" &&
        t.previous === "river" &&
        t.zone === "meld" &&
        t.seat != null
      )
        this.transfers.set(t.id, { ...point, seat: t.seat, code: t.code });
    }
    this.checkFormation(row);
    for (const u of memory.updates) {
      if (u.kind === "fourth_checked") {
        const start = this.moving.get(u.observation?.id);
        if (start && start.frame < u.first_frame && ms - start.ms <= 1600)
          this.upgrades.set(u.pack, { ...start, confirmed: frame });
      }
      if (!["pack_confirmed", "pack_upgraded"].includes(u.kind)) continue;
      const set = this.entries.find(
        (e) => e.type === "set" && e.pack === u.pack,
      );
      if (!set || this.links.some((l) => l.pack === u.pack)) continue;
      const choices = [];
      for (const source of this.entries) {
        if (
          source.type !== "play" ||
          source.frame >= set.frame ||
          source.seat === set.seat ||
          !set.codes.includes(source.codes[0]) ||
          this.links.some((l) => l.from === source.key)
        )
          continue;
        const code = source.codes[0];
        const move = this.entries.find(
          (e) => e.type === "move" && e.from === source.key,
        );
        const transfer = this.transfers.get(source.id);
        const taken = move || transfer;
        if (
          !taken ||
          taken.seat !== set.seat ||
          taken.frame < source.frame ||
          taken.frame > set.frame ||
          (move?.pack != null && move.pack !== set.pack) ||
          (transfer?.code && transfer.code !== code) ||
          memory.items.some((t) => t.zone === "river" && t.id === source.id)
        )
          continue;
        const intervening = this.entries.filter(
          (e) =>
            e.type === "play" && e.frame > source.frame && e.frame < set.frame,
        );
        if (
          intervening.some((e) => e.frame <= taken.frame) ||
          (intervening.length && intervening[0].seat !== set.seat)
        )
          continue;
        const arrival = u.ids
          .map((id) => this.arrivals.get([id, set.seat, code].join("/")))
          .filter((a) => a && a.frame >= source.frame)
          .sort((a, b) => a.frame - b.frame)[0];
        let basis;
        if (
          move &&
          (move.pack === set.pack ||
            set.ids.includes(move.arrival) ||
            move.arrivals?.some((id) => set.ids.includes(id)))
        )
          basis = "group_track";
        else if (
          !move &&
          transfer?.code === code &&
          set.ids.includes(source.id)
        )
          basis = "direct_transfer";
        else if (
          move?.basis === "river_to_meld" &&
          intervening.length &&
          new Set(set.codes).size === 1 &&
          arrival &&
          this.continuousCall(move, set, intervening)
        )
          basis = "reacquired_group";
        else if (
          move?.basis === "river_to_meld" &&
          arrival &&
          intervening.length === 1 &&
          intervening[0].ms - taken.ms <= 5000 &&
          arrival.ms >= taken.ms &&
          arrival.ms - intervening[0].ms <= 5000 &&
          (source.seat + 1) % 4 === set.seat &&
          new Set(set.codes).size === 3
        )
          basis = "chow_transfer";
        else if (
          !move &&
          transfer &&
          !transfer.code &&
          !intervening.length &&
          u.kind === "pack_upgraded" &&
          memory.updates.some(
            (v) => v.kind === "fourth_checked" && v.pack === u.pack,
          ) &&
          arrival &&
          arrival.ms >= taken.ms &&
          arrival.ms - taken.ms <= 1000 &&
          memory.items.some(
            (t) =>
              t.id === source.id &&
              t.zone === "meld" &&
              t.seat === set.seat &&
              t.code !== code &&
              t.pack !== set.pack,
          ) &&
          this.frames
            .get(source.frame)
            .publicTiles.filter((t) => t.code === code && t.zone === "river")
            .length === 1
        )
          basis = "kong_transfer";
        if (basis)
          choices.push({
            ...point,
            basis,
            pack: u.pack,
            from: source.key,
            source: source.seat,
            seat: set.seat,
            code,
            arrival,
            actionFrame: taken.frame,
            actionMs: taken.ms,
          });
      }
      if (choices.length === 1) this.links.push(choices[0]);
    }
  }
  checkFormation({ frame, t_ms: ms, tiles, memory }) {
    // Two observed contributions and a third visible face are grounds to
    // pause, not to assign a source or count a new meld.
    const groups = new Map();
    for (const t of tiles) {
      if (
        t.zone !== "meld" ||
        t.seat !== 0 ||
        !t.code ||
        memory.packs.some((p) => p.seat === 0 && p.ids.includes(t.id))
      )
        continue;
      if (!groups.has(t.code)) groups.set(t.code, []);
      groups.get(t.code).push(t);
    }
    for (const [code, faces] of groups) {
      if (faces.length < 3) continue;
      const ids = faces.map((t) => t.id);
      const own = ids.filter((i) => {
        const x = this.contributed.get(i);
        return x && x.code === code && ms - x.ms <= 4000;
      });
      if (own.length < 2) continue;
      this.add({
        key: "forming-" + own.sort().join("-"),
        basis: "forming",
        type: "check",
        seat: 0,
        frame,
        ms,
        ids,
        own,
        codes: [code],
        ref: { frame, ms, id: own[0] },
        reason: "本人手牌移入副露，整组与来源尚未确认",
      });
    }
  }
  continuousCall(move, set, plays) {
    // A viewpoint change can replace every ID. Require an unbroken record
    // at this seat, with two copies present before the recipient plays.
    if (
      plays[0].ms - move.ms > 5000 ||
      plays.slice(1).some((p) => p.seat === set.seat)
    )
      return false;
    const code = move.codes[0];
    let paired = false,
      seenSource = false;
    for (let f = move.frame; f < set.frame; f++) {
      const frame = this.frames.get(f);
      if (!frame) return false;
      const visible = frame.publicTiles.filter(
        (t) => t.zone === "meld" && t.seat === set.seat && t.code === code,
      );
      if (
        !visible.length ||
        visible.length > set.codes.length ||
        frame.publicTiles.some((t) => t.zone === "river" && t.id === move.id)
      )
        return false;
      if (f < plays[0].frame) {
        seenSource ||= visible.some((t) => t.id === move.id);
        paired ||= visible.length >= 2;
      }
    }
    return seenSource && paired;
  }
  linkCalls(entries, edits, at) {
    for (const [i, e] of entries.entries()) {
      if (e.basis !== "forming" || edits.has(e.key)) continue;
      if (
        entries.some(
          (s) =>
            s.type === "set" &&
            !edits.get(s.key)?.ignored &&
            (edits.get(s.key)?.seat ?? s.seat) === 0 &&
            s.frame >= e.frame &&
            (edits.get(s.key)?.codes ?? s.codes).includes(e.codes[0]) &&
            e.own.every((id) => s.ids.includes(id)),
        )
      )
        entries[i] = { ...e, resolved: true };
    }
    for (const [pack, start] of this.upgrades) {
      if (start.confirmed > at.frame) continue;
      const i = entries.findIndex(
        (e) =>
          e.pack === pack &&
          e.basis === "pack_upgraded" &&
          e.frame === start.confirmed,
      );
      if (i >= 0 && !edits.has(entries[i].key))
        entries[i] = {
          ...entries[i],
          actionFrame: start.frame,
          actionMs: start.ms,
        };
    }
    for (const proof of this.links) {
      if (proof.frame > at.frame) break;
      const i = entries.findIndex(
        (e) => e.type === "set" && e.pack === proof.pack,
      );
      if (i < 0) continue;
      const group = entries[i],
        origin = entries.find((e) => e.key === proof.from);
      const a = edits.get(group.key),
        b = edits.get(proof.from);
      if (
        !origin ||
        a?.ignored ||
        b?.ignored ||
        (a?.from !== undefined && a.from !== proof.from) ||
        (a?.seat ?? group.seat) !== proof.seat ||
        (b?.seat ?? origin.seat) !== proof.source ||
        (b?.codes ?? origin.codes)[0] !== proof.code ||
        !(a?.codes ?? group.codes).includes(proof.code) ||
        edits.get("move-" + origin.id)?.ignored
      )
        continue;
      if (
        proof.basis === "kong_transfer" &&
        entries.some(
          (e) =>
            e.pack === group.pack && e.type === "change" && edits.has(e.key),
        )
      )
        continue;
      entries[i] = {
        ...group,
        from: proof.from,
        actionFrame: proof.actionFrame,
        actionMs: proof.actionMs,
        proof,
      };
      // A tile briefly classified as a new discard can turn out to be
      // one of the recipient's own contributions. Require its exact track
      // in the confirmed group, and never override a manual correction.
      if (
        proof.basis === "group_track" &&
        group.ids.includes(origin.id) &&
        new Set(group.codes).size === 1 &&
        !a
      ) {
        for (const [j, drop] of entries.entries()) {
          if (
            drop.type === "play" &&
            drop.seat === group.seat &&
            drop.frame > proof.actionFrame &&
            drop.frame < group.frame &&
            drop.codes[0] === proof.code &&
            group.ids.includes(drop.id) &&
            !edits.has(drop.key) &&
            !at.publicTiles.some(
              (t) => t.id === drop.id && t.zone === "river",
            ) &&
            this.frames
              .get(drop.frame)
              ?.publicTiles.filter(
                (t) =>
                  t.zone === "meld" &&
                  t.seat === group.seat &&
                  t.code === proof.code &&
                  group.ids.includes(t.id),
              ).length >= 2
          )
            entries[j] = { ...drop, resolved: true, incorporated: group.key };
        }
      }
    }
  }

  decision(key, rule, missing) {
    const d = super.decision(key, rule, missing);
    if (!d.view || d.play.correctedHand || d.play.basis !== "river_reads")
      return d;
    // A re-read after a long loss of the whole hand may be an older
    // discard. A matching face alone cannot date that observation.
    const stop = d.play.ref ?? d.play;
    let last = d.at.ms;
    for (let f = d.at.frame + 1; f < stop.frame; f++) {
      const frame = this.frames.get(f);
      if (!["ready", "pending"].includes(frame?.turn?.state)) break;
      last = frame.ms;
    }
    if (stop.ms - last > 1500) {
      delete d.view;
      d.blocked = "整手牌失去连续依据，落牌时间待核对";
    }
    return d;
  }
  export() {
    return {
      ...super.export(),
      revision: "18.2",
      edition: 2,
      rule: this.rule,
      reveals: this.reveals,
      confirmedExits: this.exits.filter((e) => this.edits.has(e.key)),
      links: this.links,
    };
  }
}
if (typeof module !== "undefined") module.exports = TurnBook;

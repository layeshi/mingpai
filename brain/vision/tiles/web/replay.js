"use strict";

const BaseBook =
  typeof module === "undefined" ? PracticeBook : require("./practice.js");
const locationKey = (t) => [t.zone, t.seat, t.code].join("/");
const samePosition = (a, b) => {
  // Ignore tracking-number churn but never merge different public layouts.
  const signature = (f) =>
    [...f.publicTiles, ...f.hand].map(locationKey).sort().join(",");
  return signature(a) === signature(b);
};
const refOf = ({ id, frame, ms }) => ({ id, frame, ms });

// Compare multisets. A refreshed track number must not create another discard.
function differences(publicTiles, result) {
  const groups = new Map();
  function add(t, side) {
    const key = locationKey(t);
    if (!groups.has(key))
      groups.set(key, {
        zone: t.zone,
        seat: t.seat,
        code: t.code,
        seen: [],
        recorded: [],
      });
    groups.get(key)[side].push(t);
  }
  for (const t of publicTiles) add(t, "seen");
  for (const e of result.items) {
    if (e.ignored || e.resolved || e.taken || !e.current) continue;
    for (const code of e.codes)
      add(
        {
          zone: e.type === "play" ? "river" : "meld",
          seat: e.seat,
          code,
          ref: e.ref ?? { frame: e.frame, ms: e.ms },
          key: e.key,
        },
        "recorded",
      );
  }
  const diffs = [];
  for (const { zone, seat, code, seen, recorded } of groups.values()) {
    const delta = seen.length - recorded.length;
    if (!delta) continue;
    const unknown = seen.filter(
      (t) => !recorded.some((e) => e.ref?.id === t.id),
    );
    const extra =
      recorded.find((e) => !seen.some((t) => t.id === e.ref?.id)) ||
      recorded.at(-1);
    const tile = unknown.at(-1) || seen.at(-1);
    diffs.push({
      zone,
      seat,
      code,
      delta,
      ref: delta > 0 ? refOf(tile) : extra.ref,
      key: delta < 0 ? extra.key : undefined,
      unique: unknown.length === 1,
    });
  }
  return diffs;
}

class ReplayBook extends BaseBook {
  reset() {
    super.reset();
    this.compare = true;
    this.current = null;
    this.frames = new Map();
    this.insertions = [];
    this.sequence = 0;
    this.activity = { edits: 0, undo: 0, redo: 0 };
    this.candidates = new Map();
    this.riverSeats = new Map();
    this.seatRechecks = [];
  }
  ingest(row) {
    if (row.duplicate) return;
    super.ingest(row);
    const memory = row.memory;
    for (const u of memory.updates)
      if (u.kind === "seat_rechecked") this.seatRechecks.push(u);
    this.observeTurn?.(row);
    const publicTiles = memory.items.filter((t) => t.zone !== "hand");

    this.current = {
      ...this.last,
      publicTiles,
      blocked: this.blocked,
      turn: memory.turn,
      hand: memory.items.filter((t) => t.zone === "hand"),
    };
    this.frames.set(row.frame, this.current);
    const result = this.replay(this.current, true);
    const candidates = new Map();
    const last = this.entries.findLast((e) => ["play", "set"].includes(e.type));
    for (const t of publicTiles) {
      if (t.zone === "river" && !this.riverSeats.has(t.id))
        this.riverSeats.set(t.id, t.seat);
    }
    for (const d of result.differences) {
      if (
        d.zone !== "river" ||
        d.delta !== 1 ||
        !d.unique ||
        d.ref.frame !== row.frame ||
        this.ids.has("play-" + d.ref.id) ||
        this.riverSeats.get(d.ref.id) !== d.seat ||
        (last?.type === "play" &&
          last.seat === d.seat &&
          last.codes[0] === d.code)
      )
        continue;
      const t = row.tiles.find(
        (v) => v.id === d.ref.id && locationKey(v) === locationKey(d),
      );
      if (!t || t.seat_pending || t.event_uncertain || t.region_conflict)
        continue;
      const old = this.candidates.get(t.id);
      if (!old || locationKey(old) !== locationKey(d)) {
        candidates.set(t.id, d);
        continue;
      }
      this.add({
        ...this.last,
        key: "play-" + t.id,
        type: "play",
        seat: t.seat,
        codes: [t.code],
        id: t.id,
        ref: old.ref,
        confirmation: d.ref,
        basis: "river_reads",
      });
    }
    this.candidates = candidates;
  }
  supplement(frame, seat, codes, from) {
    if (
      !this.frames.has(frame) ||
      !Number.isInteger(seat) ||
      seat < 0 ||
      seat > 3 ||
      !codes.every((c) => /^[WBT][1-9]$/.test(c)) ||
      (codes.length !== 1 && !BaseBook.meld(codes))
    )
      throw new Error("请核对本段帧号、座位与牌面组合");
    const key = "manual-" + ++this.sequence;
    this.ids.add(key);
    this.insertions.push({
      key,
      frame,
      ms: this.frames.get(frame).ms,
      seat,
      codes: [...codes],
      type: codes.length === 1 ? "play" : "set",
      basis: "manual",
      ids: [],
      pack: key,
      from,
    });
    this.edit(key, { accepted: true });
    return key;
  }
  replay(at = this.current, raw = false, rule = this.rule) {
    const edits = raw ? new Map() : this.edits;
    const entries = [
      ...this.entries,
      ...this.insertions.filter((e) => edits.get(e.key)?.accepted),
    ]
      .filter((e) => at && e.frame <= at.frame)
      .sort((a, b) => a.frame - b.frame);
    // Later evidence may revise the current public count, never a prefix
    // ending before the evidence. BaseBook applies manual edits last.
    for (const u of this.seatRechecks) {
      if (u.frame > at.frame) break;
      const i = entries.findIndex(
        (e) =>
          e.type === "play" &&
          e.id === u.origin.id &&
          e.seat === u.origin.seat &&
          e.codes[0] === u.origin.code &&
          e.frame <= u.frame,
      );
      if (i >= 0)
        entries[i] = {
          ...entries[i],
          seat: u.observation.seat,
          rechecked: u.observation,
        };
    }
    this.linkCalls?.(entries, edits, at);
    const result = super.replay({ entries, warning: at?.blocked || "", edits });
    result.differences = differences(at?.publicTiles || [], result);
    if (result.differences.length && !result.blocked)
      result.blocked = "视觉与牌谱不一致";
    if (this.checkOrder) return this.checkOrder(result, at, edits, rule);
    // A confirmed call takes the next turn. A jump might also mean a
    // retirement or a missed call. Do not guess which of these occurred.
    const gaps = [];
    let previous = null;
    for (const e of result.items) {
      if (e.ignored || e.resolved || !["play", "set"].includes(e.type))
        continue;
      if (e.type === "play" && previous) {
        const expected =
          previous.type === "set" ? previous.seat : (previous.seat + 1) % 4;
        if (previous.type === "play" && e.ms - previous.ms > 5000)
          gaps.push({
            frame: e.frame,
            start: previous.frame,
            reason: "弃牌间隔较长，核对是否漏记吃碰杠",
          });
        if (e.seat !== expected)
          gaps.push({
            frame: e.frame,
            expected,
            start: previous.frame,
            reason: "出牌顺序有缺口",
          });
      }
      previous = e;
    }
    if (
      previous &&
      at.ms - previous.ms > 5000 &&
      !["ready", "pending"].includes(at.turn?.state)
    )
      gaps.push({
        frame: at.frame,
        start: previous.frame,
        reason: "较长时间未确认新动作",
      });
    if (
      previous &&
      ["ready", "pending"].includes(at.turn?.state) &&
      (previous.type === "play" ? previous.seat !== 3 : previous.seat !== 0)
    )
      gaps.push({
        frame: at.frame,
        start: previous.frame,
        reason: "本人回合与出牌顺序不符",
      });
    result.gaps = gaps;
    if (!result.blocked && gaps.length) result.blocked = gaps[0].reason;
    return result;
  }
  plays() {
    return this.replay().items.filter(
      (e) =>
        e.type === "play" &&
        e.seat === 0 &&
        !e.ignored &&
        !e.resolved &&
        !e.pending,
    );
  }
  correctHand(key, frame, codes) {
    const play = this.plays().find((e) => e.key === key);
    if (
      !play ||
      !this.frames.has(frame) ||
      frame >= (play.ref?.frame ?? play.frame) ||
      ![2, 5, 8, 11, 14].includes(codes.length) ||
      !codes.every((c) => /^[WBT][1-9]$/.test(c))
    )
      throw new Error(
        "请选弃牌前的画面，按当时手牌填写 14、11、8、5 或 2 张牌",
      );
    this.edit(play.editKey ?? key, {
      correctedHand: { frame, codes: [...codes] },
    });
  }
  confirmRecord(key) {
    const { play, confirmation } = this.decision(key, this.rule || "", "");
    if (!confirmation) throw new Error("请先解决尚未核对的动作与来源");
    this.edit(play.editKey ?? key, { verified: confirmation });
  }
  decision(key, rule, missing) {
    const play = this.plays().find((e) => e.key === key);
    if (!play) return { blocked: "本人弃牌已改变，请重新选择" };
    // Never search for a hand that happens to contain the reported discard.
    // Only a complete observation before the first river evidence is eligible.
    const stop = play.ref?.frame ?? play.frame;
    const ms = play.ref?.ms ?? play.ms;
    let at;
    for (let i = stop - 1; i >= 0 && stop - i <= 64; i--) {
      const f = this.frames.get(i);
      if (!f) continue;
      if (ms - f.ms > 3500) break;
      // A late edge re-read can be reported during the throw. Walk back
      // through this uninterrupted position to the first complete snapshot.
      if (
        at &&
        (!["ready", "pending"].includes(f.turn?.state) ||
          f.blocked ||
          !samePosition(at, f))
      )
        break;
      if (f.turn?.state === "ready") {
        at = f;
        if (f.blocked) break;
      }
    }
    if (play.correctedHand) at = this.frames.get(play.correctedHand.frame);
    const actual = play.codes[0];
    if (!at) return { play, actual, blocked: "未找到出牌前看清的整手牌" };
    const q = this.replay(at, false, rule);
    const hand = play.correctedHand?.codes ?? at.hand.map((t) => t.code);
    const { rivers } = q,
      melds = q.melds.map((groups) => groups.map((g) => g.codes));
    const data = { play, actual, at, hand, rivers, melds, record: q };
    const stopWith = (blocked) => ({ ...data, blocked });
    if (q.pending || q.invalidOrder || at.blocked === "换牌尚未确认")
      return stopWith(q.blocked);
    const prior = q.items.findLast(
      (e) => !e.ignored && !e.resolved && ["play", "set"].includes(e.type),
    );
    const jump = q.activeSeats
      ? q.expected != null && q.expected !== 0
      : prior && (prior.type === "play" ? prior.seat !== 3 : prior.seat !== 0);
    if (q.blocked || jump) {
      const confirmation = JSON.stringify([
        at.frame,
        hand,
        rivers,
        melds,
        q.differences,
        q.gaps,
        prior?.key,
        ...(q.activeSeats ? [rule, q.exits, q.order, play.codes] : []),
      ]);
      if (confirmation !== play.verified) {
        data.confirmation = confirmation;
        return stopWith(q.blocked || "本人出牌前的动作顺序有缺口");
      }
    }
    const before = this.frames.get(stop - 1);
    const final = before && this.replay(before, false, rule);
    if (
      q.activeSeats &&
      final &&
      (final.exits.length !== q.exits.length ||
        final.invalidOrder ||
        this.seatRechecks.some((u) => u.frame > at.frame && u.frame < stop))
    )
      return stopWith("看清手牌后回合证据已改变，请重新核对");
    if (
      final &&
      final.items.some(
        (e) =>
          !e.ignored &&
          !e.resolved &&
          e.frame > at.frame &&
          e.frame < stop &&
          (["play", "set", "change", "move"].includes(e.type) ||
            (e.pending && !(e.basis === "seat_pending" && e.id === play.id))),
      )
    )
      return stopWith("看清手牌后有新动作或争议，请重新核对");
    if (hand.length + 3 * melds[0].length !== 14 || !hand.includes(actual))
      return stopWith("手牌张数或实际弃牌不符");
    const counts = { ...q.counts };
    if (Object.values(counts).some((n) => n > 4))
      return stopWith("公开牌同种牌超过四张");
    for (const c of hand) {
      counts[c] = (counts[c] || 0) + 1;
      if (counts[c] > 4) return stopWith("手牌与公开牌合计超过四张");
    }
    if (!["cs-v1", "cs-v2", "sc-v1"].includes(rule))
      return stopWith("请选择录像规则，确认这是普通弃牌");
    if (rule === "sc-v1") {
      if (!["W", "B", "T"].includes(missing))
        return stopWith("请先确认本人定缺");
      if (hand.some((c) => c[0] === missing) && actual[0] !== missing)
        return stopWith("实际弃牌不符合定缺，请核对玩法和手牌");
      if (
        melds.flat().some((g) => BaseBook.meld(g) === "吃") ||
        melds[0].flat().some((c) => c[0] === missing)
      )
        return stopWith("副露与四川规则或本人定缺不符");
    } else {
      if (melds[0].some((g) => g.length === 4))
        return stopWith("长沙开杠后可能锁牌，暂停比较");
      missing = "";
    }
    return {
      ...data,
      blocked: "",
      view: { rule, missing, hand, rivers, melds },
    };
  }
  edit(key, patch) {
    super.edit(key, patch);
    this.activity.edits++;
  }
  undo() {
    if (this.undoStack.length) this.activity.undo++;
    super.undo();
  }
  redo() {
    if (this.redoStack.length) this.activity.redo++;
    super.redo();
  }
  export() {
    return {
      ...super.export(),
      profile: "v18",
      revision: "18.1",
      seatRechecks: this.seatRechecks,
      supplements: this.insertions.filter((e) => this.edits.has(e.key)),
      corrections: this.activity.edits,
      activity: { ...this.activity, active: this.undoStack.length },
      decisions: this.plays().map((p) => {
        const { at, actual, hand, rivers, melds } = this.decision(
          p.key,
          this.rule || "",
          "",
        );
        return {
          key: p.key,
          actual,
          frame: at?.frame,
          ms: at?.ms,
          hand,
          rivers,
          melds,
        };
      }),
    };
  }
}
if (typeof module !== "undefined") module.exports = ReplayBook;

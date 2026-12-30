"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { gunzipSync } = require("node:zlib");
const { Readable } = require("node:stream");
const { spawnSync } = require("node:child_process");
const v21 = require("../vision/tiles/public_stream.cjs");
const Book = require("../vision/tiles/web/event_book.js");
const ledger = require("../vision/tiles/event_stream.cjs");
const report = {};
let corrections, stability;

const root = path.resolve(__dirname, "../..");
const frozen = path.join(root, "build/v21/new");
const sealed = path.join(frozen, "sealed");
const read = (file) => JSON.parse(fs.readFileSync(file));
const prefix = read(path.join(root, "outputs/识别瓶颈复核-20261230/prefix.json"));
const games = read(path.join(frozen, "scored-games.json"));
const game = games.find((g) => g.seed === 3690766);
const unzip = (clip, file) => gunzipSync(fs.readFileSync(path.join(sealed, clip, file)));
const tracks = (clip) => unzip(clip, "candidate.tracks.gz");
const lines = (buffer) => buffer.toString().trimEnd().split("\n").map(JSON.parse);
const stream = (rows) => Readable.from(rows.map((r) => JSON.stringify(r) + "\n"));
const revision = {
  revision_id: "test-618",
  kind: "seat_rechecked",
  segment: 1,
  target_key: "play-618",
  occurred_frame: 416,
  evidence_frame: 570,
  payload: { id: 618, code: "T1", from_seat: 0, seat: 2 },
  invalidated_by: ["play-605", "play-640"],
  basis: { verified: true, reference: "explicit interface fixture" },
};

function fixture() {
  const rows = lines(tracks(game.clip));
  const f = revision.evidence_frame;
  rows[f].revisions = [revision, structuredClone(revision)];
  return rows;
}

// Labels are read by the scorer only after the stream has finished.
function truthAtFrames() {
  const file = path.join(frozen, game.batch, game.clip, "frames.jsonl");
  return lines(fs.readFileSync(file)).map(({ frame, tiles }, i) => {
    assert.equal(frame, i);
    const visible = tiles.filter((t) => ["river", "meld"].includes(t.zone));
    return {
      public: visible.map((t) => [t.zone, (t.seat + 4 - game.viewer) % 4, t.code].join("/")).sort(),
      hand: tiles
        .filter((t) => t.zone === "hand" && t.seat === game.viewer)
        .map((t) => t.code)
        .sort(),
    };
  });
}
function layout({ rivers, melds }) {
  return [
    ...rivers.flatMap((r, seat) => r.map((c) => "river/" + seat + "/" + c)),
    ...melds.flatMap((m, seat) => m.flat().map((c) => "meld/" + seat + "/" + c)),
  ].sort();
}

test("3690766 第 570 帧的证据不能补写 455、514，四手取证和报出可重现，30 帧继续观察", async () => {
  const rows = fixture();
  const states = [];
  const { source } = await ledger.run(stream(rows), ["source"], (book, record, issued) => {
    const gates = book.gates(book.current, "sc-v1", "T");
    const published = issued.filter((p) => p.candidates.T.view);
    const hand = gates.comparison_allowed ? book.current.hand.map((t) => t.code).sort() : null;
    states.push({ ...gates, hand, issued_views: published.length });
    if (record.frame === rows.at(-1).frame) corrections = [...book.revisions.values()];
  });
  assert.equal(corrections.length, 1);
  assert.equal(corrections[0].applied_frame, 570);
  assert.deepEqual(source.changed, []);
  const before = JSON.parse(unzip(game.clip, "candidate.json.gz"));
  const truth = truthAtFrames();
  assert.equal(prefix.event_frame, 570);
  assert.deepEqual(source.records.slice(0, 570), before.records.slice(0, 570));
  const candidate = (result, turn) =>
    result.plays.find((p) => p.frame === turn.candidate.reported).candidates.T;
  const at = (f) => game.turns.find((t) => t.frame === f);
  for (const f of [455, 514]) {
    const old = candidate(before, at(f));
    assert.ok(old.blocked && !old.view);
    assert.deepEqual(JSON.parse(JSON.stringify(candidate(source, at(f)))), old);
    assert.equal(states[f].history_resolved, false);
    assert.equal(states[f].comparison_allowed, false);
  }
  assert.deepEqual(prefix.confirmed_prefixes, [572, 624, 708, 747]);
  for (const f of prefix.confirmed_prefixes) {
    const turn = at(f),
      d = candidate(source, turn);
    assert.ok(candidate(before, turn).blocked);
    assert.equal(d.frame, turn.candidate.source);
    assert.ok(d.frame >= 570 && d.frame <= f);
    assert.equal(d.blocked, "");
    assert.equal(states[d.frame].comparison_allowed, true);
    assert.deepEqual(layout(d.view), truth[d.frame].public);
    assert.deepEqual(layout(source.records[f].sc), truth[f].public);
    assert.deepEqual([...d.view.hand].sort(), truth[f].hand);
  }
  assert.equal(new Set(prefix.differences.map((d) => d.frame)).size, 30);
  for (const { frame: f, state } of prefix.differences) {
    assert.equal(rows[f].memory.turn.state, state);
    assert.ok(before.records[f].sc.blocked && !source.records[f].sc.blocked);
    assert.notDeepEqual(layout(source.records[f].sc), truth[f].public);
    assert.equal(states[f].history_resolved, true);
    assert.equal(states[f].current_action_stable, false, "#" + f);
    assert.equal(states[f].comparison_allowed, false, "#" + f);
  }
  score(rows, states, source, before, truth);
});

// Run both entrypoints over the very same bytes, with no labels or revision.
test("零修订逐帧逐字段等价，包括封存 V21 的所有候选及另外两种观测输入", async () => {
  const clips = fs
    .readdirSync(sealed)
    .filter((d) => /^[a-f0-9]{16}$/.test(d))
    .sort();
  assert.equal(clips.length, 20);
  assert.deepEqual(clips, games.map((g) => g.clip).sort());
  const checks = {};
  for (const branch of ["candidate", "control", "secondary"]) {
    const stats = (checks[branch] = { clips: 0, frames: 0, plays: 0 });
    for (const clip of clips) {
      const input = unzip(clip, branch + ".tracks.gz");
      const variants = branch === "control" ? ["source", "control"] : ["source"];
      const old = await v21.run(Readable.from([input]), variants);
      const now = await ledger.run(Readable.from([input]), variants);
      assert.deepEqual(now, old, branch + "/" + clip);
      // secondary.json.gz belongs to resume_stream, not public_stream.
      if (branch !== "secondary") {
        const wire = JSON.parse(JSON.stringify(now[variants.at(-1)]));
        assert.deepEqual(wire, JSON.parse(unzip(clip, branch + ".json.gz")), clip);
      }
      stats.frames += now.source.records.length;
      stats.plays += now.source.plays.length;
      stats.clips++;
    }
    assert.equal(stats.frames, 12034);
  }
  report.zero_revisions = {
    ...checks,
    mismatches: 0,
    reference: "public_stream.cjs",
    frozen_files: ["candidate.json.gz", "control.json.gz"],
  };
});

// Two physical copies, only play-7 belongs to the correction. Its original
// seat is 1. With seat 2, the next observed seat (3) agrees again.
const proof = {
  ...revision,
  revision_id: "seat-7",
  target_key: "play-7",
  occurred_frame: 0,
  evidence_frame: 2,
  payload: { id: 7, code: "T1", from_seat: 1, seat: 2 },
  invalidated_by: ["play-8"],
};
function row(frame, revisions = [], seat = 2) {
  const item = (id, seat) => ({ id, code: "T1", zone: "river", seat, frame, ms: frame * 200 });
  const items = [item(7, seat)];
  if (frame) items.push(item(8, 3));
  const changes = frame <= 1 ? [{ ...item(frame ? 8 : 7, frame ? 3 : 1), kind: "discard" }] : [];
  return {
    frame,
    segment: 1,
    t_ms: frame * 200,
    changes,
    tiles: [],
    revisions,
    memory: { items, updates: [], packs: [], turn: { state: "ready", frame } },
  };
}
function corrected(extra = []) {
  const b = new Book();
  b.ingest(row(0, [], 1));
  b.ingest(row(1, [], 1));
  b.ingest(row(2, [proof, ...extra]));
  return b;
}
const seatOf = (b, f = b.current.frame) =>
  b.replay(b.frames.get(f)).items.find((e) => e.key === "play-7").seat;

test("证据预送、迟到、重复送达，均以证据与接收两者较晚帧起算", () => {
  const b = new Book();
  b.ingest(row(0, [proof], 1));
  b.ingest(row(1, [], 1));
  b.ingest(row(2, [proof, proof]));
  b.ingest(row(3, [proof]));
  assert.deepEqual(
    [0, 1, 2, 3].map((f) => seatOf(b, f)),
    [1, 1, 2, 2],
  );
  assert.equal(b.revisions.size, 1);
  assert.equal(b.entries.find((e) => e.key === proof.target_key).seat, 1);
  assert.deepEqual(b.replay().rivers, [[], [], ["T1"], ["T1"]]);
  const late = new Book();
  for (let f = 0; f < 4; f++) late.ingest(row(f, f === 3 ? [proof] : [], f < 2 ? 1 : 2));
  assert.deepEqual(
    [0, 1, 2, 3].map((f) => seatOf(late, f)),
    [1, 1, 1, 2],
  );
});

test("同名牌、原位遮挡、换号未核实、错段和错时均不构成修订", () => {
  for (const bad of [
    { target_key: "play-8" },
    { occurred_frame: 1 },
    { segment: 9 },
    { payload: { ...proof.payload, code: "T2" } },
    { payload: { ...proof.payload, id: 8 } },
    { basis: { verified: false, reference: "occluded" } },
    { basis: "tracker only" },
    { payload: { ...proof.payload, seat: 4 } },
    { invalidated_by: undefined },
  ]) {
    const b = new Book();
    for (let i = 0; i < 3; i++)
      b.ingest(row(i, i === 2 ? [{ ...proof, ...bad }] : [], i < 2 ? 1 : 2));
    assert.equal(seatOf(b), 1);
    assert.equal(b.gates(b.current, "sc-v1", "W").history_resolved, false);
  }
});

test("切段丢弃生效和待生效证明，重复帧不重放", () => {
  const b = corrected([{ ...proof, revision_id: "later", evidence_frame: 4 }]);
  b.ingest({ ...row(2, [{ ...proof, revision_id: "duplicate" }]), duplicate: true });
  assert.equal(b.revisions.size, 2);
  b.ingest({ ...row(3, [proof]), reset: true, segment: 2 });
  assert.equal(b.revisions.size, 0);
  assert.equal(b.frames.has(2), false);
  assert.ok(b.replay().pending);
});

test("撤回、冲突通知或矛盾的已核实座位使旧证明失效，重送旧编号不复活", () => {
  for (const patch of [
    { kind: "revoke", payload: { revision_id: proof.revision_id } },
    { kind: "conflict", payload: {} },
    { payload: { ...proof.payload, seat: 0 } },
  ]) {
    const b = corrected();
    b.ingest(row(3, [{ ...proof, ...patch, revision_id: "new", evidence_frame: 3 }]));
    b.ingest(row(4, [proof]));
    assert.deepEqual(
      [2, 3, 4].map((f) => seatOf(b, f)),
      [2, 1, 1],
    );
    assert.equal(b.revisions.get(proof.revision_id).invalidated_frame, 3);
    assert.ok(b.replay().blocked);
  }
});

test("目标或依赖经编辑、撤销、重做时失效，独立疑点和无关编辑互不覆盖", () => {
  for (const key of [proof.target_key, "play-8"]) {
    const b = corrected();
    b.ingest(row(3));
    b.edit(key, { ignored: true });
    b.undo();
    assert.equal(seatOf(b, 2), 2);
    assert.equal(seatOf(b), 1);
    b.ingest(row(4, [{ ...proof, revision_id: "new", evidence_frame: 4 }]));
    assert.equal(seatOf(b), 2);
    b.redo();
    b.undo();
    assert.equal(seatOf(b), 1);
  }
  const other = new Book();
  const start = row(0, [], 1);
  start.memory.updates.push({ kind: "kong_pending", pack: 23 });
  other.ingest(start);
  other.ingest(row(1, [], 1));
  other.ingest(row(2, [proof]));
  const key = "kong_pending-23-";
  assert.deepEqual(
    other
      .replay()
      .items.filter((e) => e.pending)
      .map((e) => e.key),
    [key],
  );
  assert.equal(other.gates(other.current, "cs-v1", "").history_resolved, false);
  other.edit(key, { checked: true });
  assert.equal(seatOf(other), 2);
  other.undo();
  assert.equal(seatOf(other), 2);
  assert.equal(other.replay().pending, 1);
});

test("历史已解、动作稳定和比较输入合法分开判定，缺牌、非法定缺或第五张不放行", () => {
  const b = corrected();
  const gates = () => b.gates(b.current, "sc-v1", "W");
  assert.deepEqual(gates(), {
    history_resolved: true,
    current_action_stable: true,
    comparison_allowed: false,
  });
  const next = (
    overrides = {},
    codes = ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "B1", "B2", "B3", "B4", "B5"],
  ) => {
    const r = row(b.current.frame + 1);
    r.memory.items.push(
      ...codes.map((code, i) => ({
        id: 100 + i,
        code,
        seat: 0,
        zone: "hand",
        frame: r.frame,
        ms: r.t_ms,
      })),
    );
    Object.assign(r.memory, overrides);
    b.ingest(r);
  };
  next();
  assert.equal(gates().comparison_allowed, true);
  assert.equal(b.gates(b.current, "sc-v1", "").comparison_allowed, false);
  assert.equal(b.gates(b.current, "unknown", "W").comparison_allowed, false);
  for (const c of ["T1", "?"]) {
    next({}, ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "B1", "B2", c, c, c]);
    assert.equal(gates().current_action_stable, true);
    assert.equal(gates().comparison_allowed, false);
  }
  for (const flag of [
    { action_in_progress: true },
    { hand_pending: true },
    { conflict: true },
    ...["pending", "played", "observing", "stale", "unknown"].map((state) => ({ turn: { state } })),
  ]) {
    next(flag);
    assert.deepEqual(gates(), {
      history_resolved: true,
      current_action_stable: false,
      comparison_allowed: false,
    });
  }
});

test("3551736 跟踪号 558 六次来回变化不生成证明，独立杠疑点保留", () => {
  const b = new Book(),
    seats = [];
  for (const r of lines(tracks(games.find((g) => g.seed === 3551736).clip))) {
    b.ingest(r);
    const t = r.memory.items.find((t) => t.zone === "river" && t.id === 558);
    if (t && seats.at(-1) !== t.seat) seats.push(t.seat);
  }
  assert.deepEqual(seats, [2, 0, 2, 0, 2, 0, 2]);
  assert.equal(b.revisions.size, 0);
  assert.ok(b.replay().items.some((e) => e.key === "kong_pending-1-" && e.pending));
});

async function trace(rows) {
  const frames = [];
  const { source } = await ledger.run(stream(rows), ["source"], (b, record, issued) => {
    frames.push(JSON.stringify({ record, issued, gates: b.gates(b.current, "sc-v1", "T") }));
  });
  return { frames, source };
}

test("观测前缀截断、拼接另一条后续动作流，逐帧公开快照、三层门控和已发比较均不变", async () => {
  const rows = fixture();
  const other = lines(tracks(games.find((g) => g.seed === 3551736).clip));
  const full = await trace(rows);
  const cuts = [569, 570, 580, 623, 631, 703, 715, 744, 755];
  const forks = [569, 631];
  for (const cut of cuts) {
    const head = rows.slice(0, cut + 1);
    const short = await trace(head);
    assert.deepEqual(full.frames.slice(0, head.length), short.frames);
    assert.deepEqual(
      full.source.plays.filter((p) => p.frame <= cut),
      short.source.plays,
    );
    if (!forks.includes(cut)) continue;
    const alt = await trace(head.concat(other.slice(head.length)));
    assert.notDeepEqual(alt.frames.at(-1), full.frames[other.length - 1]);
    assert.deepEqual(alt.frames.slice(0, head.length), short.frames);
    assert.deepEqual(
      alt.source.plays.filter((p) => p.frame <= cut),
      short.source.plays,
    );
    assert.ok(short.source.plays.some((p) => p.candidates.T.view));
  }
  report.prefix = { cuts, forks, alternative_seed: 3551736, mismatches: 0 };
});

// Verify only the public inputs with the existing B10 executable. Neither
// the actual discard nor any part of the answer file enters this call.
function checkB10({ rule, missing, hand, rivers, melds }) {
  const fields = [rule, "WBT".indexOf(missing), "H0" + hand.join("")];
  rivers.forEach((r, s) => {
    if (r.length) fields.push("R" + s + r.join(""));
  });
  melds.forEach((m, s) => m.forEach((g) => fields.push("M" + s + g.join(""))));
  const check = spawnSync(path.join(root, "build/v18/core/mingju_review"), [], {
    input: fields.join(" ") + "\n",
    encoding: "utf8",
  });
  assert.equal(check.status, 0, check.error?.message || check.stderr);
  assert.ok(hand.includes(check.stdout.split("\n")[0]));
}

function score(rows, states, source, before, truth) {
  assert.equal(states.length, truth.length);
  const csv = states.map(({ hand, ...s }, frame) => {
    const a = before.records[frame].sc,
      b = source.records[frame].sc;
    const expected = truth[frame].public.join();
    const before_error = layout(a).join() !== expected,
      after_error = layout(b).join() !== expected;
    const changed = JSON.stringify(a) !== JSON.stringify(b);
    const new_unblocked = !!a.blocked && !b.blocked;
    const stable = s.history_resolved && s.current_action_stable;
    return {
      frame,
      state: rows[frame].memory.turn.state,
      before_error,
      after_error,
      changed,
      blocked_before: a.blocked,
      blocked_after: b.blocked,
      new_unblocked,
      unblocked_mismatch: new_unblocked && after_error,
      ...s,
      stable_public_error: stable && after_error,
      comparison_error:
        s.comparison_allowed && (after_error || hand.join() !== truth[frame].hand.join()),
      deadline: game.turns.some((t) => t.frame === frame),
      source_of: game.turns.find((t) => t.candidate.source === frame)?.frame ?? "",
      report_of: game.turns.find((t) => t.candidate.reported === frame)?.frame ?? "",
    };
  });
  const count = (fn) => csv.filter(fn).length;
  const impact = {
    changed: count((r) => r.changed),
    now_correct: count((r) => r.before_error && !r.after_error),
    lost_correct: count((r) => !r.before_error && r.after_error),
    both_differ: count((r) => r.changed && r.before_error && r.after_error),
    new_unblocked: count((r) => r.new_unblocked),
    unblocked_mismatch: count((r) => r.unblocked_mismatch),
  };
  assert.deepEqual(impact, prefix.all_frame_checks);
  const examples = csv.filter((r) => r.unblocked_mismatch);
  assert.deepEqual(
    examples.map((r) => r.frame),
    prefix.differences.map((d) => d.frame),
  );
  assert.ok(examples.every((r) => !r.issued_views && !r.deadline && !r.source_of));
  assert.equal(
    count((r) => r.stable_public_error || r.comparison_error),
    0,
  );
  const accepted = (result) => result.plays.filter((p) => p.candidates.T.view);
  const recovered = [];
  const decisions = accepted(source).map((p) => {
    const t = game.turns.find((t) => t.candidate.reported === p.frame);
    assert.ok(t);
    const { frame, view } = p.candidates.T;
    assert.ok(frame <= t.frame && states[frame].comparison_allowed);
    assert.equal(p.code, t.actual);
    assert.deepEqual(layout(view), truth[t.frame].public);
    assert.deepEqual([...view.hand].sort(), truth[t.frame].hand);
    checkB10(view);
    if (!t.candidate.ok) recovered.push(t.frame);
    return { deadline: t.frame, source: frame, reported: p.frame };
  });
  for (const p of accepted(before))
    assert.deepEqual(JSON.parse(JSON.stringify(source.plays.find((q) => q.key === p.key))), p);
  assert.deepEqual(recovered, prefix.confirmed_prefixes);
  stability = csv;
  report.interface_test = {
    seed: game.seed,
    clip: game.clip,
    rule: "sc-v1",
    missing: "T",
    frames: csv.length,
    mode: "injected verified revision only",
    deliveries: rows[570].revisions.length,
    applied: corrections.length,
    first_changed_frame: csv.find((r) => r.changed).frame,
    raw_public_mismatch: {
      before: count((r) => r.before_error),
      after: count((r) => r.after_error),
      first_before: csv.find((r) => r.before_error).frame,
      first_after: csv.find((r) => r.after_error).frame,
      first_after_evidence_before: csv.find((r) => r.frame >= 570 && r.before_error).frame,
      first_after_evidence_after: csv.find((r) => r.frame >= 570 && r.after_error).frame,
    },
    all_frame_checks: impact,
    counterexamples: {
      total: examples.length,
      observing: examples.filter((r) => r.state === "observing").length,
      stale: examples.filter((r) => r.state === "stale").length,
      current_action_stable: examples.filter((r) => r.current_action_stable).length,
      comparison_allowed: examples.filter((r) => r.comparison_allowed).length,
    },
    action_stable_but_history_unresolved_errors: count(
      (r) => r.after_error && r.current_action_stable && !r.history_resolved,
    ),
    stable_public_errors: count((r) => r.stable_public_error),
    allowed_frames: count((r) => r.comparison_allowed),
    allowed_hand_or_public_errors: count((r) => r.comparison_error),
    turns: game.turns.length,
    previous_views: accepted(before).length,
    recovered,
    still_paused_before_evidence: [455, 514],
    b10_verified: decisions,
    wrong_or_late_comparisons: 0,
    changed_after_report: source.changed,
  };
}

test("输入不能伪造更早的生效时刻，旧的 ready 不能冒充新手牌", () => {
  const b = new Book();
  b.ingest(row(0, [{ ...proof, applied_frame: 0 }], 1));
  assert.equal(seatOf(b), 1);
  const pending = row(1, [], 1);
  pending.memory.turn.frame = 0;
  b.ingest(pending);
  assert.equal(b.gates(b.current, "cs-v1", "").current_action_stable, false);
});

test("冲突后原记录碰巧对齐也不能放行，独立新证明允许恢复", () => {
  const b = new Book();
  const only = (f, seat, revisions = []) => {
    const r = row(f, revisions, seat);
    r.memory.items.length = 1;
    if (f) r.changes = [];
    r.memory.turn.state = "observing";
    b.ingest(r);
  };
  only(0, 1);
  only(1, 1);
  only(2, 2, [proof]);
  only(3, 1, [
    {
      ...proof,
      revision_id: "reverse",
      evidence_frame: 3,
      payload: { ...proof.payload, from_seat: 2, seat: 1 },
    },
  ]);
  assert.equal(seatOf(b), 1);
  assert.ok(b.replay().blocked);
  only(4, 2, [{ ...proof, revision_id: "fresh", evidence_frame: 4 }]);
  assert.equal(seatOf(b), 2);
  assert.equal(b.replay().blocked, "");
  assert.ok(b.replay(b.frames.get(3)).blocked);
});

test("取证时动作进行中或取证后证明撤回，实际报出比较也必须暂停", () => {
  for (const cause of ["motion", "revoke"]) {
    const b = new Book(),
      rows = fixture();
    if (cause === "motion") rows[570].action_in_progress = true;
    else
      rows[571].revisions = [
        {
          ...revision,
          kind: "revoke",
          revision_id: "withdraw",
          evidence_frame: 571,
          payload: { revision_id: revision.revision_id },
        },
      ];
    for (const r of rows.slice(0, 581)) b.ingest(r);
    const d = b.decision("play-795", "sc-v1", "T");
    assert.equal(d.at.frame, 570);
    assert.equal(d.history_resolved, true);
    assert.equal(d.current_action_stable, cause !== "motion");
    assert.equal(d.comparison_allowed, false);
    assert.ok(d.blocked && !d.view);
  }
});

test("上游原生复核替代修订后，旧前缀仍保留原证明", () => {
  const b = corrected();
  const next = row(3, [], 0);
  next.memory.updates = [
    {
      kind: "seat_rechecked",
      frame: 3,
      origin: { id: 7, seat: 1, code: "T1" },
      observation: next.memory.items[0],
    },
  ];
  b.ingest(next);
  assert.equal(seatOf(b, 2), 2);
  assert.equal(seatOf(b), 0);
  assert.equal(b.revisions.get(proof.revision_id).invalidated_frame, 3);
});

// Opt in to exporting the verified development replay, never from runtime.
if (process.argv.includes("--export"))
  test("导出已核对的 V22.2 接口测试结果", () => {
    assert.ok(report.zero_revisions && report.interface_test && report.prefix);
    const out = path.join(root, "build/v22/02-ledger");
    fs.mkdirSync(out, { recursive: true });
    const write = (name, lines) => fs.writeFileSync(path.join(out, name), lines.join("\n") + "\n");
    const columns = Object.keys(stability[0]);
    const cell = (v) => (typeof v === "string" ? '"' + v.replaceAll('"', '""') + '"' : v);
    write("stability.csv", [
      columns.join(","),
      ...stability.map((r) => columns.map((k) => cell(r[k])).join(",")),
    ]);
    write(
      "corrections.jsonl",
      corrections.map((r) => JSON.stringify(r)),
    );
    write("summary.json", [JSON.stringify(report, null, 2)]);
  });

// These proofs use local event keys and the public wire protocol, with no
// controller, scorer or inference code in the book.
function blank(frame, revisions = []) {
  return {
    frame, segment: 1, t_ms: 200 * frame, tiles: [], changes: [], revisions,
    memory: { items: [], packs: [], updates: [], turn: { state: "observing" } },
  };
}

function binding(kind, id, frame, key, occurred, payload, deps) {
  return {
    kind, revision_id: id, segment: 1, occurred_frame: occurred, evidence_frame: frame,
    target_key: key, payload, invalidated_by: deps, basis: { verified: true },
  };
}

function claimFixture() {
  const rows = Array.from({ length: 7 }, (_, i) => blank(i));
  for (const i of [0, 1])
    rows[i].changes.push({ id: i + 1, seat: i + 1, kind: "discard", code: "B7" });
  const pack = { pack: 4, codes: ["B7", "B7", "B7"], ids: [31, 32, 33], seat: 3 };
  rows[3].memory.packs.push(pack);
  rows[3].memory.updates.push({ ...pack, kind: "pack_confirmed" });
  const source = { key: "play-2", id: 2, frame: 1, seat: 2, code: "B7" };
  const msg = binding("claim_origin_resolved", "claim", 4, "set-4-3", 3,
    { ...pack, source, action: 2 }, [source.key]);
  rows[4].revisions.push(msg, structuredClone(msg));
  return { rows, msg };
}

test("来源只消费一张同名牌，重复、撤回、冲突及不同后续不更改旧前缀", async () => {
  for (const kind of ["conflict", "revoke", "alternative"]) {
    const {rows, msg} = claimFixture();
    const other = { ...msg, revision_id: "other", evidence_frame: 5 };
    rows[5].revisions.push(kind === "alternative"
      ? { ...other, payload: { ...msg.payload, source: { id: 1, key: "play-1", frame: 0, seat: 1, code: "B7" }}}
      : { ...other, kind, payload: {} });
    rows[6].revisions.push(msg);
    const full = await ledger.trace(stream(rows), false);
    const short = await ledger.trace(stream(rows.slice(0, 5)), false);
    assert.deepEqual(full.records.slice(0, 5), short.records);
    assert.deepEqual(full.records.map(r => r.cs.rivers[2].length), [0,1,1,1,0,1,1]);
    assert.equal(full.records[4].receipts.length, 1);
    assert.deepEqual(full.records[4].cs.rivers[1], ["B7"]);
    assert.equal(full.records[5].receipts[0].invalidated_frame, 5);
  }
});

function exitFixture() {
  const b = new Book();
  const start = blank(0);
  start.changes.push({ id: 1, seat: 1, kind: "discard", code: "W1" });
  b.ingest(start);
  b.ingest(blank(1));
  b.ingest(blank(2));
  b.reveals.push({ key: "exit", kind: "unknown", seat: 2, frame: 2, start: 1, ms: 400 });
  const msg = binding("seat_exit_resolved", "out", 4, "exit", 2,
    { seat: 2, mode: "self", rule: "sc-v1", prior: "play-1", following: "play-2" },
    ["play-1","play-2"]);
  b.ingest(blank(3));
  const next = blank(4, [msg, structuredClone(msg)]);
  next.changes.push({ id: 2, seat: 3, kind: "discard", code: "W2" });
  b.ingest(next);
  return { b, msg };
}

test("离场仅对四川分支生效，失效、冲突和切段均不回写", () => {
  for (const kind of ["conflict","revoke","alternative"]) {
    const { b, msg } = exitFixture();
    assert.equal(b.revisions.size, 1);
    const seats = (f, rule = "sc-v1") => b.replay(b.frames.get(f), false, rule).activeSeats;
    assert.deepEqual(seats(3), [0,1,2,3]);
    assert.deepEqual(seats(4, "cs-v1"), [0,1,2,3]);
    assert.deepEqual(seats(4), [0,1,3]);
    const other = { ...msg, revision_id: "different", evidence_frame: 5 };
    b.ingest(blank(5, [kind === "alternative"
      ? { ...other, payload: { ...msg.payload, mode: "hu" }}
      : { ...other, kind, payload: {} }]));
    b.ingest(blank(6, [msg]));
    assert.deepEqual(seats(6), [0,1,2,3]);
    assert.deepEqual(seats(4), [0,1,3]);
    b.ingest({ ...blank(7, [msg]), segment: 2, reset: true });
    assert.equal(b.revisions.size, 0);
  }
});

test("补充整手为一次性候选，冲突或撤回时不选牌，保持首次取证前缀", async () => {
  const hand = ["W1","W2","W3","W4","W5","W6","W7","W8","W9","B1","B2","B3","B4","B5"];
  const h = { hand, verified:true, segment:1, frame:1, revision_id:"h1" };
  const msg = binding("hand_candidate","h1",1,"hand-1",1,h,[]);
  for (const kind of ["duplicate","conflict","revoke","alternative"]) {
    const middle = blank(1,[msg,structuredClone(msg)]);
    middle.hand_candidate = h;
    if (kind === "alternative")
      middle.revisions.push({ ...msg, revision_id:"h2", payload:{ hand:hand.map(c=>c==="W1"?"T2":c) } });
    const late = ["revoke","conflict"].includes(kind)
      ? [{ ...msg, kind, revision_id:"later", evidence_frame:2, payload:{} }] : [];
    const end = blank(3);
    end.changes.push({ id:51, seat:0, code:"W1", kind:"discard" });
    const rows = [blank(0), middle, blank(2,late), end];
    const short = await ledger.trace(stream(rows.slice(0,2)), false);
    const full = await ledger.trace(stream(rows), false);
    assert.deepEqual(full.records.slice(0,2),short.records);
    assert.equal(full.records[1].candidate,kind!=="alternative");
    assert.equal(!!full.plays[0].candidates[""].view,kind==="duplicate");
  }
});

test("声明式修订的依赖被编辑后，撤销也不能复活旧证据", () => {
  const {rows} = claimFixture();
  const b = new Book();
  for (const row of rows) b.ingest(row);
  b.edit("play-2", {ignored:true});
  b.undo();
  assert.equal(b.revisions.get("claim").invalidated_frame,6);
  assert.deepEqual(b.replay().rivers[2], ["B7"]);
  const {b:exit} = exitFixture();
  exit.edit("play-1",{ignored:true});
  assert.equal(exit.revisions.get("out").reason,"edit");
});

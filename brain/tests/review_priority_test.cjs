"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {
  rankReviews,
  coverageChange,
} = require("../vision/tiles/web/review_priority.js");
const Desktop = require("../vision/tiles/web/desktop_resume.js");
const gap = { key: "gap", frame: 2, type: "gap", pending: "开局" };
const set = { key: "set-1", frame: 5, type: "set", pending: "来源未确认" };
const seat = {
  key: "question-1",
  frame: 4,
  type: "check",
  pending: "弃牌座位",
};
function list(...sets) {
  const fake = {
    plays: () => sets.map((_, key) => ({ key })),
    frames: new Map([
      [2, {}],
      [4, {}],
      [5, {}],
    ]),
    decision: (key) => ({
      play: { key },
      blocked: "暂停",
      record: { items: sets[key], gaps: [] },
    }),
  };
  return fake;
}
test("sole blocker first, shared play counted once, chronological control available", () => {
  const b = list([gap, set], [gap, seat], [gap, seat], [set, set]);
  const results = rankReviews(b, "sc-v1", "W");
  assert.deepEqual(
    results.map((t) => [t.key, t.keys.length, t.sole]),
    [
      ["set-1", 2, 1],
      ["gap", 3, 0],
      ["question-1", 2, 0],
    ],
  );
  assert.equal(rankReviews(b, "sc-v1", "W", "time")[0].key, "gap");
  assert.deepEqual(rankReviews(b, "sc-v1", ""), []);
  assert.deepEqual(rankReviews(b, "", ""), []);
});
test("pending but unavailable, resolved and ignored actions are not prompts", () => {
  const b = list(
    [{ ...gap, resolved: true }],
    [{ ...seat, ignored: true }],
    [{ ...set, frame: 999 }],
  );
  assert.deepEqual(rankReviews(b, "sc-v1", "B"), []);
});
test("restored and lost comparisons are counted separately", () => {
  assert.deepEqual(coverageChange(["x", "y"], ["z", "y"]), {
    added: 1,
    lost: 1,
  });
});
test("opening proof is scoped to the recording and rule, undo never modifies raw", () => {
  const b = new Desktop();
  b.ingest({
    frame: 4,
    t_ms: 800,
    segment: 2,
    reset: true,
    tiles: [],
    changes: [],
    memory: { turn: {}, items: [], packs: [], updates: [] },
  });
  b.rule = "sc-v1";
  assert.throws(() => b.confirmOpening(4, 1));
  b.confirmOpening(4, 2);
  assert.equal(b.replay().pending, 0);
  assert.equal(b.replay(b.current, true).pending, 1);
  assert.equal(b.replay(b.current, false, "cs-v1").pending, 1);
  b.undo();
  assert.equal(b.replay().pending, 1);
  b.redo();
  assert.equal(b.replay().pending, 0);
  b.reset();
  assert.equal(b.edits.size, 0);
});
test("an uncertain landing offers a replay only, never an automatic discard", () => {
  const book = new Desktop();
  const face = (id, zone) => ({
    id,
    zone,
    seat: zone === "hand" ? 0 : null,
    code: id === 1 ? "W2" : "T2",
    confidence: 0.99,
    surface: "face",
    state: "clear",
    zone_score: 1,
    seat_score: 1,
  });
  for (let frame = 0; frame < 5; frame++) {
    const hand =
      frame < 2 ? [face(1, "hand"), face(2, "hand")] : [face(2, "hand")];
    const tiles = frame > 2 ? [...hand, face(1, "unknown")] : hand;
    book.ingest({
      frame,
      t_ms: frame * 200,
      segment: 1,
      tiles,
      changes: [],
      memory: {
        items: hand.map((t) => ({ ...t, frame, ms: frame * 200 })),
        packs: [],
        turn: { state: frame < 2 ? "ready" : "observing" },
        updates: [],
      },
    });
    if (frame === 3) assert.deepEqual(book.landingHints, []);
  }
  assert.deepEqual(
    book.landingHints.map((h) => [h.frame, h.code]),
    [[3, "W2"]],
  );
  assert.deepEqual(book.plays(), []);
  assert.equal(book.activity.edits, 0);
  book.reset();
  assert.deepEqual(book.landingHints, []);
});

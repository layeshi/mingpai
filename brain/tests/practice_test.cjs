// Exercise the same replay reducer that the offline viewer uses.
const assert = require("node:assert/strict");
const test = require("node:test");
const Book = require("../vision/tiles/web/practice.js");

const play = (id, seat = 1, code = "W2") => ({
  kind: "discard",
  id,
  seat,
  code,
});
const pack = (
  seat = 2,
  codes = ["W2", "W2", "W2"],
  kind = "pack_confirmed",
) => ({
  kind,
  seat,
  codes,
  pack: 1,
  ids: [1, 2, 3, 4].slice(0, codes.length),
});
const move = { kind: "river_to_meld", id: 1, source: 1, seat: 2, code: "W2" };
const frame = (f, changes = [], updates = []) => ({
  frame: f,
  t_ms: f * 200,
  segment: 1,
  tiles: [],
  changes,
  memory: { items: [], packs: [], updates },
});
function history(first = play(1), set = pack()) {
  const b = new Book();
  b.ingest(frame(0, [first]));
  b.ingest(frame(1, [], [move]));
  b.ingest(frame(2, [], [set]));
  return b;
}
test("同一张连续十帧只记一次，两家同名弃牌独立保留", () => {
  const book = new Book();
  for (let i = 0; i < 10; i++) book.ingest(frame(i, [play(1)]));
  book.ingest(frame(10, [play(5, 2)]));
  assert.equal(book.entries.length, 2);
  assert.deepEqual(book.replay().rivers, [[], ["W2"], ["W2"], []]);
  assert.equal(book.replay().counts.W2, 2);
});
test("从弃牌到碰只能计三张，补杠与撤销按原组替换", () => {
  const b = history();
  assert.equal(b.replay().counts.W2, 3);
  assert.equal(b.replay().pending, 0);
  assert.deepEqual(b.replay().rivers[1], []);
  b.ingest(frame(3, [], [pack(2, Array(4).fill("W2"), "pack_upgraded")]));
  assert.equal(b.replay().counts.W2, 4);
  assert.equal(b.replay().melds[2][0].kind, "杠");
  b.ingest(frame(4, [], [pack(2, Array(3).fill("W2"), "pack_corrected")]));
  assert.equal(b.replay().counts.W2, 3);
  assert.equal(b.replay().melds[2].length, 1);
});
test("同帧先登记副露后确认来源时也能自动配对", () => {
  const b = new Book();
  b.ingest(frame(0, [play(11)]));
  b.ingest(
    frame(
      1,
      [],
      [
        pack(),
        {
          kind: "river_taken",
          pack: 1,
          seat: 2,
          removed: { id: 11, code: "W2" },
          arrival: { id: 2, frame: 1, ms: 200 },
        },
      ],
    ),
  );
  assert.equal(b.replay().pending, 0);
  assert.equal(b.replay().counts.W2, 3);
});
test("改座后重放与更正后的输入从头计算一致，原观测未变", () => {
  const b = history();
  const raw = JSON.stringify(b.entries);
  b.edit("play-1", { seat: 3 });
  assert.deepEqual(b.replay(), history(play(1, 3)).replay());
  assert.equal(JSON.stringify(b.entries), raw);
  b.edit("play-1", { seat: 2 });
  assert.equal(b.replay().melds[2].length, 0);
  assert.match(b.replay().blocked, /待核对/);
  b.undo();
  assert.deepEqual(b.replay(), history(play(1, 3)).replay());
  b.redo();
  assert.deepEqual(b.replay(), history(play(1, 2)).replay());
  b.undo();
  b.edit("play-1", { codes: ["T1"] });
  assert.equal(b.redoStack.length, 0);
  assert.deepEqual(b.replay().rivers[3], ["T1"]);
});
test("吃牌需有上家来源，忽略原弃牌会使后续动作待确认", () => {
  const b = history(play(1), pack(2, ["W1", "W2", "W3"]));
  assert.equal(b.replay().melds[2][0].kind, "吃");
  b.edit("play-1", { seat: 3 });
  assert.equal(b.replay().melds[2].length, 0);
  b.undo();
  b.edit("play-1", { ignored: true });
  assert.equal(b.replay().counts.W2, undefined);
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().pending, 0);
});
test("没有拍到来源时不自动移牌，人工指定后只更改牌谱", () => {
  const b = new Book();
  b.ingest(frame(0, [play(4)]));
  b.ingest(frame(1, [], [pack()]));
  assert.equal(b.replay().pending, 1);
  assert.deepEqual(b.replay().rivers[1], ["W2"]);
  b.edit("set-1-1", { from: "play-4" });
  assert.equal(b.replay().pending, 0);
  assert.equal(b.export().observations[1].from, undefined);
  assert.equal(b.export().result.counts.W2, 3);
});
test("副露反证、待核对座位及同种牌超量暂停复盘提示", () => {
  const b = history();
  b.ingest(
    frame(
      3,
      [],
      [
        {
          kind: "face_dispute",
          seat: 2,
          pack: 1,
          arrivals: [{ id: 1, code: "W1" }],
        },
      ],
    ),
  );
  assert.ok(b.replay().blocked);
  b.edit(b.entries.at(-1).key, { checked: true });
  assert.equal(b.replay().blocked, "");
  b.ingest({
    ...frame(4),
    tiles: [{ id: 31, seat_pending: "seat_unseen", code: "B2" }],
  });
  assert.ok(b.replay().blocked);
  b.ingest(frame(5, [play(31, 3, "B2")]));
  assert.equal(b.replay().blocked, "");
  b.ingest(frame(6, [play(71), play(81)]));
  assert.equal(b.replay().counts.W2, 5);
  assert.ok(b.replay().blocked);
});
test("断流、拖动、切段、清空和重复回调均不会留下上一段的状态", () => {
  for (const change of [
    { reset: true },
    { segment: 2 },
    { t_ms: 4000 },
    { t_ms: 100 },
  ]) {
    const b = history();
    b.edit("play-1", { seat: 3 });
    b.ingest({ ...frame(2, [play(7)]), duplicate: true });
    assert.equal(b.entries.length, 3);
    b.ingest({ ...frame(3), ...change });
    assert.equal(b.replay().counts.W2, undefined);
    assert.equal(b.replay().pending, 1);
    assert.equal(b.edits.size, 0);
    b.undo();
    assert.equal(b.replay().items[0].type, "gap");
    b.reset();
    assert.equal(b.replay().items.length, 0);
  }
});
test("人工确认座位后，迟到的自动报出不再增加张数，撤销后恢复原报出", () => {
  const b = new Book();
  b.ingest({
    ...frame(0),
    tiles: [{ id: 3, seat_pending: "seat_unseen", code: "T2" }],
  });
  const question = b.entries[0].key;
  b.edit(question, { accepted: true, seat: 2, codes: ["T2"] });
  assert.equal(b.replay().counts.T2, 1);
  b.ingest(frame(1, [play(3, 1, "T2")]));
  assert.deepEqual(b.replay().rivers, [[], [], ["T2"], []]);
  b.undo();
  assert.deepEqual(b.replay().rivers, [[], ["T2"], [], []]);
  assert.equal(b.replay().pending, 0);
});
test("连续录像首个空画面重置后仍可复盘，有动作或中途接入则保留缺口", () => {
  for (const first of [[], [play(1)]]) {
    const b = new Book();
    b.ingest(frame(0, first));
    b.ingest({ ...frame(1), reset: true, segment: 2 });
    assert.equal(b.replay().pending, first.length);
    assert.equal(b.replay().counts.W2, undefined);
  }
  const b = new Book();
  b.ingest({ ...frame(1), reset: true });
  assert.equal(b.replay().pending, 1);
});

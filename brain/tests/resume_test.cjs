const test = require("node:test");
const assert = require("node:assert/strict");
const Book = require("../vision/tiles/web/resume.js");

function face(id, zone, seat, code = "B1") {
  return {
    id,
    code,
    seat,
    zone,
    state: "clear",
    confidence: 0.99,
    seat_score: 0.99,
    zone_score: 0.99,
    surface: "face",
  };
}
function row(frame, tiles = [], changes = [], packs = [], updates = []) {
  const items = tiles
    .filter(
      (t) => t.zone === "meld" || (t.zone === "river" && !t.pending_landing),
    )
    .map((t) => ({ ...t, frame, ms: frame * 200 }));
  return {
    frame,
    t_ms: frame * 200,
    segment: 1,
    tiles,
    changes,
    memory: { items, packs, updates, turn: { state: "observing" } },
  };
}
function example(extra = false, ambiguous = false) {
  const b = new Book();
  b.ingest(row(0));
  b.ingest(
    row(
      1,
      [face(5, "river", 2, "T1")],
      [{ kind: "discard", seat: 2, code: "T1", id: 5 }],
    ),
  );
  const transfer = {
    kind: "transfer",
    previous: "hand",
    zone: "river",
    id: 6,
    seat: 3,
    code: "B1",
  };
  b.ingest(
    row(2, [{ ...face(6, "river", 3), pending_landing: true }], [transfer]),
  );
  b.ingest(
    row(
      3,
      ambiguous ? [face(7, "river", 3)] : [],
      ambiguous ? [{ ...transfer, id: 7 }] : [],
    ),
  );
  const triple = [8, 9, 10].map((i) => face(i, "meld", 1));
  b.ingest(row(4, triple.slice(0, 1)));
  b.ingest(row(5, triple.slice(0, 1)));
  b.ingest(row(6, triple.slice(0, 2)));
  b.ingest(row(7, triple));
  const pack = {
    kind: "pack_confirmed",
    pack: 1,
    codes: ["B1", "B1", "B1"],
    ids: [8, 9, 10],
    seat: 1,
    frame: 8,
  };
  b.ingest(
    row(
      8,
      extra ? [...triple, face(11, "unknown", null)] : triple,
      [],
      [pack],
      [pack],
    ),
  );
  return b;
}
test("来源短暂露面后接回碰牌，只在确认时生效", () => {
  const b = example(),
    q = b.replay();
  assert.equal(
    q.items.find((e) => e.type === "set").proof.basis,
    "witnessed_transfer",
  );
  assert.equal(q.items.filter((e) => e.taken).length, 1);
  assert.equal(b.replay(b.frames.get(7)).items.length, 1);
  assert.equal(b.plays().length, 0);
  const key = q.items.find((e) => e.type === "set").key;
  b.edit(key, { seat: 3 });
  assert.ok(b.replay().pending);
  b.undo();
  assert.equal(b.replay().pending, 0);
});
test("第四张未分区、两个竞争落点都不能消除歧义", () => {
  for (const b of [example(true), example(false, true)])
    assert.ok(b.replay().pending);
});
test("未来证据不能改写已成立的前缀，断流清理状态", () => {
  const b = example(),
    prev = b.replay(b.frames.get(7));
  b.ingest(row(9, [face(99, "unknown", null)]));
  assert.deepEqual(b.replay(b.frames.get(7)), prev);
  b.ingest({ ...row(10), reset: true, segment: 2 });
  assert.equal(b.origins.length, 0);
});

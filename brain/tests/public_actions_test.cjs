"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const Book = require("../vision/tiles/web/public_actions.js");

function tile(id, code, seat, zone, frame) {
  return {
    id,
    code,
    seat,
    zone,
    frame,
    ms: 200 * frame,
    confidence: 0.999,
    state: "clear",
    zone_score: 1,
    seat_score: 1,
    surface: "face",
  };
}
function feed(
  b,
  frame,
  tiles,
  changes = [],
  packs = [],
  updates = [],
  extra = {},
) {
  b.ingest({
    frame,
    t_ms: frame * 200,
    segment: 1,
    tiles,
    changes,
    ...extra,
    memory: {
      items: tiles.filter((x) => x.zone !== "unknown"),
      updates,
      packs,
      turn: { state: "observing" },
    },
  });
}
function pung({
  other = false,
  unseen = false,
  repeat = false,
  changed = false,
} = {}) {
  const b = new Book();
  const old = tile(5, "B3", 1, "river", 0);
  const drop = tile(7, "B3", 2, "river", 1);
  const next = tile(8, "T6", 3, "river", 4);
  const discard = (t) => ({ ...t, kind: "discard" });
  feed(b, 0, [old], [discard(old)]);
  feed(b, 1, [old, drop], [discard(drop)]);
  const move = {
    kind: "river_to_meld",
    id: 7,
    code: "B3",
    source: 2,
    seat: 3,
    frame: 2,
    origin_frame: 1,
    ms: 400,
  };
  feed(
    b,
    2,
    [old],
    [],
    [],
    other ? [move, { ...move, id: 5, source: 1 }] : [move],
  );
  feed(b, 3, [old]);
  feed(b, 4, [old, next], [discard(next)]);
  const group = {
    pack: 1,
    seat: 3,
    kind: "pung",
    codes: ["B3", "B3", "B3"],
    ids: [21, 22, repeat ? 22 : 23],
    frame: 50,
    ms: 10000,
  };
  const members = group.ids.map((id) => ({
    ...tile(id, "B3", 3, "meld", 50),
    pack: 1,
  }));
  if (unseen) members.push(tile(30, "B3", null, "unknown", 50));
  if (changed) members.push(drop);
  for (let i = 5; i < 50; i++) feed(b, i, [old, next]);
  feed(
    b,
    50,
    [old, next, ...members],
    [],
    [group],
    [{ ...group, kind: "pack_confirmed" }],
  );
  return b;
}
test("delayed set takes one source only once and keeps the earlier namesake", () => {
  const b = pung(),
    at = b.replay(b.frames.get(4));
  assert.equal(at.pending, 1);
  assert.deepEqual(at.rivers[2], ["B3"]);
  const q = b.replay();
  assert.equal(q.pending, 0);
  assert.deepEqual(q.rivers, [[], ["B3"], [], ["T6"]]);
  assert.equal(q.melds[3][0].from, "play-7");
  assert.equal(q.order.find((x) => x.key === "set-1-50").actionFrame, 2);
  assert.deepEqual(b.replay(b.frames.get(4)), at);
  assert.equal(b.activity.edits, 0);
  b.edit("play-7", { ignored: true });
  assert.ok(b.replay().pending);
  b.undo();
  assert.equal(b.replay().pending, 0);
});
for (const option of ["other", "unseen", "repeat", "changed"])
  test("ambiguous claim remains unresolved: " + option, () => {
    const b = pung({ [option]: true });
    assert.ok(b.replay().pending);
    assert.deepEqual(b.replay().rivers[2], ["B3"]);
  });
test("confirmed personal chow requires two standing contributions and two direct views", () => {
  for (const missing of [true, false]) {
    const b = new Book();
    const drop = tile(1, "W2", 3, "river", 1);
    const group = {
      pack: 2,
      seat: 0,
      kind: "chow",
      ids: [2, 1, 3],
      codes: ["W1", "W2", "W3"],
      frame: 5,
      ms: 1000,
    };
    feed(b, 0, []);
    feed(
      b,
      1,
      [drop, tile(2, "W1", 0, "hand", 1), tile(3, "W3", 0, "hand", 1)],
      [{ ...drop, kind: "discard" }],
    );
    feed(b, 2, [drop]);
    feed(b, 3, []);
    const row = group.ids.map((id, i) => ({
      ...tile(id, group.codes[i], 0, "meld", 5),
      pack: 2,
    }));
    feed(b, 4, missing ? row.slice(1) : row);
    feed(
      b,
      5,
      row,
      [],
      [group],
      [
        { kind: "separate_row", arrivals: row, first_frame: 4 },
        { ...group, kind: "pack_confirmed" },
      ],
    );
    const q = b.replay();
    assert.equal(
      q.items.find((x) => x.type === "set").from,
      missing ? undefined : "play-1",
    );
    assert.deepEqual(b.replay(b.frames.get(2)).rivers[3], ["W2"]);
  }
});
function turnover(fault, options = {}) {
  const book = new Book(options);
  const drop = tile(200, "B4", 2, "river", 1);
  for (let i = 0; i <= 7; i++) {
    const face = i >= 4;
    const cards = Array.from({ length: 13 }, (_, k) => {
      const x = k * 16 + 20 + i,
        y = 40 + (fault === "scatter" && face && k === 4 ? 50 : 0);
      return {
        id: k + 1 + (fault === "other" && face ? 1000 : 0),
        seat: face ? null : 3,
        zone: face ? "unknown" : "hand",
        surface: face ? "face" : "back",
        zone_score: 1,
        seat_score: 1,
        quad: [
          [x, y],
          [x + 14, y],
          [x + 14, y + 20],
          [x, y + 20],
        ],
      };
    });
    if (fault === "partial" && face) cards.pop();
    if (fault === "draw" && i === 3) cards.push({ ...cards[0], id: 31 });
    feed(
      book,
      i,
      cards,
      i === 1 && fault !== "no origin" ? [{ ...drop, kind: "discard" }] : [],
    );
  }
  return book;
}
test("a complete, aligned row turns over, even through uncertain zoning", () => {
  const b = turnover();
  assert.equal(b.replay(b.frames.get(5), false, "sc-v1").exits.length, 0);
  assert.equal(b.replay(b.current, false, "cs-v1").exits.length, 0);
  assert.equal(b.replay(b.current, false, "sc-v1").exits[0].from, "play-200");
  b.edit("play-200", { ignored: true });
  assert.ok(b.replay(b.current, false, "sc-v1").invalidOrder);
});
for (const problem of ["other", "scatter", "partial", "draw", "no origin"])
  test("no complete turnover evidence: " + problem, () => {
    assert.equal(turnover(problem).reveals.length, 0);
  });

function chow(omit, later = false) {
  const b = new Book();
  const source = tile(100, "T5", 1, "river", 0);
  const next = tile(111, "W5", 2, "river", 5);
  const move = {
    kind: "river_to_meld",
    id: 100,
    source: 1,
    seat: 2,
    code: "T5",
    frame: 1,
    ms: 200,
  };
  const discard = (t) => ({ ...t, kind: "discard" });
  feed(b, 0, [source], [discard(source)]);
  feed(b, 1, [], [], [], [move]);
  const members = [4, 5, 6].map((n, k) => ({
    ...tile([99, 100, 101][k], "T" + n, 2, "meld", 3),
    quad: [
      [k * 9, 0],
      [k * 9 + 8, 0],
      [k * 9 + 8, 12],
      [k * 9, 12],
    ],
  }));
  feed(b, 2, members.slice(0, 2));
  feed(b, 3, omit === "history" ? members.slice(0, 2) : members.slice(1));
  feed(
    b,
    4,
    omit === "history" ? members.slice(0, 2) : [members[0], members[2]],
  );
  feed(b, 5, [next], [discard(next)]);
  const group =
    omit === "fourth" ? [...members, tile(155, "T7", 2, "meld", 6)] : members;
  feed(b, 6, [next, ...group]);
  if (later) {
    const p = {
      pack: 8,
      seat: 2,
      kind: "chow",
      ids: [99, 100, 101],
      codes: ["T4", "T5", "T6"],
      frame: 7,
      ms: 1400,
    };
    feed(
      b,
      7,
      [next, ...members.map((x) => ({ ...x, pack: 8 }))],
      [],
      [p],
      [{ ...p, kind: "pack_confirmed" }],
    );
  }
  return b;
}
test("physical chow consumes only the observed source at the first complete row", () => {
  const b = chow();
  assert.ok(b.replay(b.frames.get(5)).pending);
  assert.equal(b.replay().melds[2].length, 1);
  assert.equal(b.replay().pending, 0);
  const later = chow(null, true);
  assert.deepEqual(later.replay(later.frames.get(6)), b.replay());
  assert.equal(later.replay().melds[2].length, 1);
  assert.equal(
    later.replay().items.find((x) => x.type === "set" && !x.resolved).frame,
    6,
  );
  assert.equal(
    later.replay().items.find((x) => x.frame === 7 && x.type === "set")
      .resolved,
    true,
  );
  assert.deepEqual(later.replay().rivers[1], []);
  assert.ok(chow("fourth").replay().pending);
  assert.ok(chow("history").replay().pending);
});

test("同一被取实体的迟到碰牌只入账一次，冲突或人工更正时不合并", () => {
  const book = new Book();
  const facts = [
    { key: "p", type: "play", seat: 1, id: 41, frame: 1, codes: ["T8"] },
    {
      key: "m",
      type: "move",
      seat: 3,
      from: "p",
      id: 41,
      frame: 3,
      basis: "river_to_meld",
    },
    {
      key: "early",
      type: "set",
      seat: 3,
      frame: 4,
      basis: "observed_triple",
      from: "p",
      ids: [41, 42, 43],
      codes: ["T8", "T8", "T8"],
      actionFrame: 3,
      actionMs: 600,
      proof: { from: "p" },
    },
    {
      key: "late",
      type: "set",
      seat: 3,
      frame: 9,
      basis: "pack_confirmed",
      pack: 1001,
      ids: [41, 71, 72],
      codes: ["T8", "T8", "T8"],
    },
  ];
  const run = (edit = [], patch = null, frame = 9, publicTiles = []) => {
    const items = structuredClone(facts);
    if (patch) patch(items);
    book.reconcilePickup(items, new Map(edit.map((key) => [key, {}])), {
      frame,
      publicTiles,
    });
    return items;
  };
  const result = run();
  assert.equal(result[2].resolved, true);
  assert.equal(result[3].proof.frame, 9);
  assert.equal(result[3].from, "p");
  assert.equal(result[3].actionFrame, 3);
  for (const key of ["p", "m", "early", "late"])
    assert.equal(run([key])[2].resolved, undefined);
  for (const items of [
    run([], null, 8),
    run([], null, 9, [{ zone: "river", id: 41 }]),
    run([], (x) => (x[3].ids[0] = 40)),
    run([], (x) => (x[1].seat = 2)),
    run([], (x) => (x[3].codes[0] = "T9")),
    run([], (x) => x.push({ ...x[1], key: "other" })),
    run([], (x) => x.push({ ...x[3], key: "again" })),
  ])
    assert.equal(items[2].resolved, undefined);
});

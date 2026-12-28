const test = require("node:test");
const assert = require("node:assert/strict");
const Book = require("../vision/tiles/web/turn_order.js");

const river = (id, seat, code = "B4") => ({ id, seat, code, zone: "river" });
const play = (t) => ({ ...t, kind: "discard" });
const hand = "W1 W2 W3 W4 W5 W6 W7 B1 B2 B3 B5 B6 B7 B8".split(" ");
function feed(book, through, events, seen = []) {
  for (let f = book.last ? book.last.frame + 1 : 0; f <= through; f++) {
    const {
      add = [],
      changes = [],
      items,
      faces = [],
      updates = [],
      ready = false,
      packs = [],
    } = events[f] ?? {};
    seen = items ?? seen.concat(add);
    const tiles = [
      ...seen,
      ...(ready
        ? hand.map((code, i) => ({ id: 100 + i, code, zone: "hand", seat: 0 }))
        : []),
    ].map((t) => ({ ...t, frame: f, ms: f * 200 }));
    book.ingest({
      frame: f,
      t_ms: f * 200,
      segment: 1,
      tiles: [...tiles, ...faces],
      changes: [...add.map(play), ...changes],
      memory: {
        updates,
        items: tiles,
        packs,
        turn: { state: ready ? "ready" : "observing" },
      },
    });
  }
}
const row = (seat, surface, count = 13) =>
  Array.from({ length: count }, (_, i) => ({
    zone: "hand",
    seat,
    surface,
    id: 200 + i,
    seat_score: 1,
    zone_score: 1,
  }));
function reveal(frame, seat, n = 13) {
  return Object.fromEntries(
    [-3, -2, 0, 1, 2].map((i) => [
      frame + i,
      { faces: row(seat, i < 0 ? "back" : "face", n) },
    ]),
  );
}
const sc = (b) => b.replay(b.current, false, "sc-v1");
function first(name, auto) {
  test(name, () => {
    const b = new Book();
    feed(b, 382, {
      316: { add: [river(1, 0, "W7")] },
      ...(auto ? reveal(320, 3) : {}),
      347: { add: [river(2, 1, "W7")] },
      364: { add: [river(3, 2, "W1")] },
      371: { ready: true },
      382: { add: [river(4, 0, "W4")] },
    });
    const d = () => b.decision("play-4", "sc-v1", "T");
    if (!auto) {
      assert.match(d().blocked, /间隔/);
      assert.deepEqual(
        d().record.gaps.map((x) => x.start),
        [316, 364],
      );
      b.confirmExit(322, 3, "hu", "play-1");
      assert.ok(d().view);
      b.undo();
      assert.ok(d().blocked);
      b.redo();
    }
    assert.equal(d().blocked, "");
    assert.deepEqual(d().record.activeSeats, [0, 1, 2]);
    assert.equal(d().record.exits[0].from, "play-1");
    assert.equal(d().record.exits[0].basis, auto ? "reveal" : "manual");
    assert.deepEqual(
      b.replay(b.frames.get(320), false, "sc-v1").activeSeats,
      [0, 1, 2, 3],
    );
    assert.ok(b.decision("play-4", "cs-v1", "").blocked);
    b.edit("play-1", { seat: 3 });
    assert.ok(d().blocked);
    b.undo();
    assert.ok(d().view);
    assert.equal(b.export().revision, "18.2");
  });
}
first("四川 1830933，左家亮牌后跳过左家，两个顺序疑点都要解释", true);
first("四川 1830933，没有亮牌证据时只接受一次可撤销的人工确认", false);
test("四川 1891740，右家和左家弃牌，下一轮从本人跳至对家", () => {
  const b = new Book();
  feed(b, 673, {
    526: { add: [river(1, 3, "W3")] },
    ...reveal(533, 1),
    555: { add: [river(2, 0, "B7")] },
    578: { add: [river(3, 2, "B8")] },
    595: { add: [river(4, 3, "B1")] },
    604: { ready: true },
    618: { add: [river(5, 0, "W4")] },
    634: { add: [river(6, 2, "T4")] },
    653: { add: [river(7, 3, "B8")] },
    661: { ready: true },
    673: { add: [river(8, 0, "W2")] },
  });
  for (const key of ["play-5", "play-8"])
    assert.ok(b.decision(key, "sc-v1", "T").view);
  assert.deepEqual(sc(b).activeSeats, [0, 2, 3]);
});

test("自摸从和牌者之后继续，任意座位和弃牌从放铳者之后继续", () => {
  for (const s of [1, 2, 3]) {
    const b = new Book();
    feed(b, 16, { 1: { add: [river(1, s - 1)] } });
    b.confirmExit(12, s, "self");
    const q = sc(b);
    assert.equal(q.expected, (s + 1) % 4);
    assert.ok(!q.activeSeats.includes(s));
    assert.equal(q.gaps.length, 0);
    assert.throws(() => b.confirmExit(13, s, "hu", "play-1"));
    b.undo();
    assert.deepEqual(sc(b).activeSeats, [0, 1, 2, 3]);
    b.confirmExit(7, s, "hu", "play-1");
    assert.equal(sc(b).rivers[s - 1].length, 1);
    assert.equal(sc(b).expected, (s + 1) % 4);
  }
});

test("一炮多响只计一张弃牌，两家继续，第三家离场后结束", () => {
  const b = new Book();
  feed(b, 21, {
    1: { add: [river(1, 0)] },
    12: { add: [river(2, 2, "B8")] },
    18: { add: [river(3, 0, "B5")] },
  });
  b.confirmExit(5, 1, "hu", "play-1");
  b.confirmExit(8, 3, "hu", "play-1");
  assert.deepEqual(sc(b).activeSeats, [0, 2]);
  assert.equal(sc(b).counts.B4, 1);
  assert.equal(sc(b).blocked, "");
  b.confirmExit(20, 2, "hu", "play-3");
  assert.equal(sc(b).invalidOrder, true);
  b.undo();
  b.edit("play-1", { codes: ["W8"] });
  assert.match(sc(b).gaps[0].reason, /已更正/);
  b.undo();
  assert.equal(sc(b).blocked, "");
  assert.throws(() => b.confirmExit(19, 2, "hu", "play-1"));
});

test("短暂露面、长间隔和跳座都不能单独确认离场，断流清空证明", () => {
  const b = new Book();
  feed(b, 40, {
    1: { add: [river(1, 0)] },
    2: { faces: row(1, "back") },
    3: { faces: row(1, "back") },
    6: { faces: row(1, "face") },
    7: { faces: row(1, "face") },
    32: { add: [river(2, 2)] },
  });
  assert.deepEqual(sc(b).activeSeats, [0, 1, 2, 3]);
  assert.equal(sc(b).gaps.length, 2);
  b.confirmExit(7, 1, "hu", "play-1");
  assert.equal(sc(b).blocked, "");
  b.ingest({
    reset: true,
    segment: 2,
    t_ms: 30000,
    frame: 0,
    changes: [],
    tiles: [],
    memory: { items: [], updates: [], packs: [] },
  });
  assert.equal(b.exits.length, 0);
  assert.deepEqual(sc(b).activeSeats, [0, 1, 2, 3]);
  assert.equal(sc(b).pending, 1);
  assert.equal(b.undoStack.length, 0);
});

test("离场确认仅消除本次跳座，保留原有缺口及已离场座位再次弃牌的冲突", () => {
  const b = new Book();
  feed(b, 39, {
    1: { add: [river(1, 2)] },
    6: { add: [river(2, 0)] },
    20: { add: [river(3, 2)] },
    32: { add: [river(4, 1)] },
  });
  b.confirmExit(10, 1, "hu", "play-2");
  assert.deepEqual(
    sc(b).gaps.map((g) => g.start),
    [1, 20],
  );
  assert.ok(sc(b).invalidOrder);
  assert.deepEqual(
    b.replay(b.frames.get(9), false, "sc-v1").activeSeats,
    [0, 1, 2, 3],
  );
});

test("四川 1871502，迟到的碰按取牌时序推进，确认前的前缀保持暂停", () => {
  const b = new Book(),
    origin = river(1, 2),
    other = river(6, 3, "T2");
  const set = [1, 2, 3].map((id) => ({
    id,
    code: "B4",
    seat: 3,
    zone: "meld",
    pack: 5,
  }));
  const update = {
    kind: "pack_confirmed",
    pack: 5,
    seat: 3,
    codes: ["B4", "B4", "B4"],
    ids: [1, 2, 3],
  };
  feed(b, 475, {
    440: { add: [origin] },
    450: {
      updates: [
        { kind: "river_to_meld", id: 1, seat: 3, source: 2, code: "B4" },
      ],
      items: [set[0]],
    },
    468: { add: [other] },
    473: { updates: [update], items: [...set, other] },
    475: { ready: true },
  });
  const before = b.replay(b.frames.get(472), false, "sc-v1");
  assert.equal(before.pending, 1);
  assert.deepEqual(before.rivers[2], ["B4"]);
  const q = sc(b);
  assert.equal(q.blocked, "");
  assert.deepEqual(q.rivers, [[], [], [], ["T2"]]);
  assert.deepEqual(
    q.order.map((e) => [e.actionFrame, e.frame]),
    [
      [440, 440],
      [450, 473],
      [468, 468],
    ],
  );
  assert.equal(q.expected, 0);
  b.edit("play-1", { seat: 3 });
  assert.ok(sc(b).blocked);
  b.undo();
  assert.equal(sc(b).blocked, "");
  assert.deepEqual(before, b.replay(b.frames.get(472), false, "sc-v1"));
});

test("相同牌种和座位不足以扣牌，另一张落在牌河的同名牌须保留", () => {
  const b = new Book(),
    a = river(1, 0),
    c = river(2, 1);
  const set = [3, 4, 5].map((id) => ({
    id,
    code: "B4",
    seat: 2,
    zone: "meld",
    pack: 7,
  }));
  const group = {
    kind: "pack_confirmed",
    pack: 7,
    seat: 2,
    codes: ["B4", "B4", "B4"],
    ids: [3, 4, 5],
  };
  feed(b, 16, {
    1: { add: [a] },
    4: { add: [c] },
    16: { items: [a, c, ...set], updates: [group] },
  });
  assert.equal(sc(b).counts.B4, 5);
  assert.ok(sc(b).pending);
  assert.equal(b.links.length, 0);
  b.edit("set-7-16", { from: "play-2" });
  assert.equal(sc(b).counts.B4, 4);
  assert.deepEqual(sc(b).rivers, [["B4"], [], [], []]);
  b.undo();
  assert.equal(sc(b).counts.B4, 5);
});

test("已复核的单手随离场证据变化失效，原始动作与其他玩法不变", () => {
  const b = new Book();
  feed(b, 16, {
    1: { add: [river(1, 2)] },
    10: { ready: true },
    15: { add: [river(2, 0, "W4")] },
  });
  b.rule = "sc-v1";
  const decide = () => b.decision("play-2", b.rule, "T");
  assert.ok(decide().confirmation);
  b.confirmRecord("play-2");
  assert.ok(decide().view);
  assert.ok(b.decision("play-2", "cs-v1", "").blocked);
  b.confirmExit(7, 3, "hu", "play-1");
  assert.ok(decide().view);
  const orig = JSON.stringify(b.entries);
  b.edit("play-1", { codes: ["T8"] });
  assert.ok(decide().blocked);
  assert.equal(JSON.stringify(b.entries), orig);
});

test("换号后的碰有连续接收证据才接回；另一家同名弃牌独立保留", () => {
  for (const interrupt of [false, true]) {
    const b = new Book(),
      a = river(1, 0),
      d = river(4, 3, "T3"),
      other = river(6, 0);
    const meld = (id) => ({
      id,
      code: "B4",
      seat: 3,
      zone: "meld",
      zone_score: 1,
      seat_score: 1,
    });
    const group = {
      kind: "pack_confirmed",
      seat: 3,
      pack: 1,
      codes: ["B4", "B4", "B4"],
      ids: [7, 8, 9],
    };
    const old = [meld(1), meld(3)];
    feed(b, 60, {
      1: { add: [a] },
      5: {
        items: [meld(1)],
        updates: [
          { kind: "river_to_meld", id: 1, seat: 3, source: 0, code: "B4" },
        ],
      },
      7: { items: old },
      18: { add: [d] },
      25: { items: interrupt ? [d] : [...old, d] },
      36: { add: [other] },
      53: { items: [meld(7), meld(8), d, other] },
      60: { items: [...group.ids.map(meld), d, other], updates: [group] },
    });
    assert.ok(b.replay(b.frames.get(59)).pending);
    if (interrupt) {
      assert.equal(b.links.length, 0);
      assert.ok(b.replay().blocked);
    } else {
      const q = b.replay();
      assert.equal(q.blocked, "");
      assert.equal(q.melds[3][0].from, "play-1");
      assert.deepEqual(q.rivers[0], ["B4"]);
      assert.equal(q.counts.B4, 4);
      assert.equal(q.order[1].actionFrame, 5);
      assert.equal(b.links[0].basis, "reacquired_group");
    }
  }
});

test("已确认副露内的临时弃牌只按实体编号排重，不能抹掉同名真牌", () => {
  const b = new Book(),
    a = river(1, 1, "T1"),
    extra = river(3, 2, "T1");
  const meld = (id) => ({ id, code: "T1", seat: 2, zone: "meld" });
  const group = {
    kind: "pack_confirmed",
    seat: 2,
    pack: 1,
    codes: ["T1", "T1", "T1"],
    ids: [1, 2, 3],
  };
  feed(b, 25, {
    1: { add: [a] },
    6: {
      items: [meld(1), meld(2)],
      updates: [
        { kind: "river_to_meld", id: 1, source: 1, code: "T1", seat: 2 },
      ],
    },
    12: { add: [extra] },
    17: { items: group.ids.map(meld), updates: [group] },
    25: { add: [river(4, 2, "T1")] },
  });
  assert.deepEqual(b.replay(b.frames.get(12)).rivers[2], ["T1"]);
  const q = b.replay();
  assert.equal(q.blocked, "");
  assert.deepEqual(q.rivers[2], ["T1"]);
  assert.equal(
    q.items.find((e) => e.key === "play-3").incorporated,
    "set-1-17",
  );
  assert.equal(q.items.find((e) => e.key === "play-4").current, true);
  b.edit("play-3", { seat: 0 });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().blocked, "");
});

test("本人两张移入副露且第三张可见时先暂停，不能据此猜来源", () => {
  const b = new Book();
  const faces = [1, 2, 3].map((id) => ({
    id,
    code: "T3",
    seat: 0,
    zone: "meld",
  }));
  const changes = [1, 2].map((id) => ({
    kind: "transfer",
    id,
    previous: "hand",
    seat: 0,
    zone: "meld",
    code: "T3",
  }));
  feed(b, 16, {
    3: { changes, faces },
    16: {
      items: faces,
      updates: [
        {
          kind: "pack_confirmed",
          pack: 1,
          seat: 0,
          codes: ["T3", "T3", "T3"],
          ids: [1, 2, 3],
        },
      ],
    },
  });
  const before = b.replay(b.frames.get(4));
  assert.equal(before.pending, 1);
  assert.ok(before.items.some((e) => e.basis === "forming" && e.pending));
  assert.deepEqual(before.melds[0], []);
  assert.equal(b.replay().pending, 1);
  assert.equal(b.replay().items.at(-1).pending, "来源弃牌未确认");
});

test("迟到的复读补记不可使用长时间未复核的手牌", () => {
  const b = new Book(),
    d = river(11, 0, "W4");
  feed(b, 16, { 1: { ready: true }, 15: { items: [d] } });
  const result = b.decision("play-11", "cs-v1", "");
  assert.equal(result.view, undefined);
  assert.match(result.blocked, /连续依据/);
  assert.equal(b.plays()[0].basis, "river_reads");
});

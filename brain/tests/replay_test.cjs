const assert = require("node:assert/strict");
const test = require("node:test");
const Book = require("../vision/tiles/web/replay.js");

const river = (id, seat, code) => ({ id, seat, code, zone: "river" });
const discard = (t) => ({ ...t, kind: "discard" });
function frame(f, visible = [], changes = [], updates = []) {
  const items = visible.map((t) => ({ frame: f, ms: f * 200, ...t }));
  return {
    frame: f,
    t_ms: f * 200,
    segment: 1,
    tiles: items,
    changes,
    memory: { items, updates, packs: [], turn: { state: "observing" } },
  };
}

test("河牌有两次依据才补记，延迟报出、重编号和同名牌分开核算", () => {
  const b = new Book(),
    one = river(4, 0, "W1"),
    two = river(9, 1, "W1");
  b.ingest(frame(0));
  b.ingest(frame(1, [one]));
  const { differences, blocked } = b.replay();
  assert.ok(blocked);
  assert.deepEqual(
    differences.map((d) => [d.zone, d.seat, d.code, d.ref.frame, d.delta]),
    [["river", 0, "W1", 1, 1]],
  );
  b.ingest(frame(2, [one]));
  assert.deepEqual(b.replay().rivers[0], ["W1"]);
  b.ingest(frame(3, [one, two], [discard(one), discard(two)]));
  b.ingest(frame(4, [{ ...one, id: 31 }, two]));
  b.ingest(frame(5, [{ ...one, id: 31 }, two]));
  assert.deepEqual(b.replay().rivers, [["W1"], ["W1"], [], []]);
  assert.equal(b.replay().differences.length, 0);
  assert.equal(b.replay().items.find((e) => e.key === "play-4").ref.frame, 1);
});

test("有清晰副露时保留已读牌面，未知来源不会编造弃牌或放行教学", () => {
  const b = new Book(),
    codes = ["T6", "T6", "T6"];
  const group = {
    kind: "pack_confirmed",
    codes,
    seat: 2,
    ids: [7, 8, 9],
    pack: 1,
  };
  const seen = group.ids.map((id) => ({
    zone: "meld",
    id,
    seat: 2,
    code: "T6",
    pack: 1,
  }));
  b.ingest(frame(0, seen, [], [group]));
  const q = b.replay();
  assert.equal(q.counts.T6, 3);
  assert.ok(q.blocked);
  assert.deepEqual(q.differences, []);
  assert.equal(q.items.length, 1);
  assert.equal(q.items[0].from, undefined);
});

test("取牌与副露编号变化，唯一接收证据能重算，错座使后续来源失效", () => {
  const b = new Book(),
    t = river(42, 0, "B2");
  b.ingest(frame(0, [t], [discard(t)]));
  b.ingest(
    frame(
      1,
      [],
      [],
      [{ kind: "river_to_meld", id: 42, seat: 3, code: "B2", source: 0 }],
    ),
  );
  const seen = [1, 2, 3].map((id) => ({
    zone: "meld",
    id,
    seat: 3,
    code: "B2",
    pack: 1,
  }));
  b.ingest(
    frame(
      2,
      seen,
      [],
      [
        {
          kind: "pack_confirmed",
          seat: 3,
          codes: ["B2", "B2", "B2"],
          ids: [1, 2, 3],
          pack: 1,
        },
      ],
    ),
  );
  assert.equal(b.replay().blocked, "");
  b.edit("play-42", { seat: 3 });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().blocked, "");
});

test("牌谱和画面同样缺失时，用动作顺序提醒跳座，不推断打了哪张牌", () => {
  const b = new Book(),
    a = river(9, 3, "W5"),
    c = river(13, 1, "B7");
  b.ingest(frame(0, [a], [discard(a)]));
  b.ingest(frame(1, [a]));
  b.ingest(frame(2, [a, c], [discard(c)]));
  assert.match(b.replay().blocked, /顺序/);
  assert.deepEqual(b.replay().rivers[0], []);
  const original = JSON.stringify(b.entries);
  b.supplement(1, 0, ["T4"]);
  assert.deepEqual(b.replay().rivers[0], ["T4"]);
  assert.match(b.replay().blocked, /不一致/);
  b.undo();
  assert.match(b.replay().blocked, /顺序/);
  b.redo();
  assert.equal(b.export().corrections, 1);
  assert.equal(JSON.stringify(b.entries), original);
  assert.throws(() => b.supplement(3, 1, ["B9"]));
});

const hand = "W1 W2 W3 W4 W5 W6 B1 B2 B3 T6 T7 T8 W5 T9".split(" ");
const full = (f, extra = []) => {
  const r = frame(f, [
    ...extra,
    ...hand.map((code, i) => ({ id: i + 1, zone: "hand", seat: 0, code })),
  ]);
  r.memory.turn = { state: "ready", frame: f };
  return r;
};
test("弃牌前快照不含本人选择和后来的摸打，后续更正不得泄漏", () => {
  const b = new Book(),
    t = river(28, 0, "T9"),
    next = river(29, 1, "W2");
  b.ingest(full(0));
  b.ingest(frame(1));
  b.ingest(frame(2, [t], [discard(t)]));
  const first = b.decision("play-28", "cs-v1", "");
  assert.equal(first.actual, "T9");
  assert.equal(first.at.frame, 0);
  assert.deepEqual(first.view, {
    rule: "cs-v1",
    missing: "",
    hand,
    rivers: [[], [], [], []],
    melds: [[], [], [], []],
  });
  b.ingest(frame(3, [t, next], [discard(next)]));
  b.edit("play-29", { seat: 3 });
  assert.deepEqual(b.decision("play-28", "cs-v1", "").view, first.view);
  assert.equal(b.decision("play-28", "sc-v1", "W").view, undefined);
  b.edit("play-28", { codes: ["B6"] });
  assert.match(b.decision("play-28", "cs-v1", "").blocked, /手牌/);
  b.undo();
  assert.equal(b.decision("play-28", "cs-v1", "").blocked, "");
  b.ingest({ ...frame(4), reset: true });
  assert.deepEqual(b.plays(), []);
  assert.equal(b.decision("play-28", "cs-v1", "").view, undefined);
});

test("人工复核可为漏读的手牌指定出牌前画面，撤销与重做不改变识别", () => {
  const b = new Book(),
    t = river(90, 0, "T9");
  b.ingest(frame(0));
  b.ingest(frame(1, [t], [discard(t)]));
  assert.match(b.decision("play-90", "cs-v2", "").blocked, /看清/);
  assert.throws(() => b.correctHand("play-90", 1, hand));
  b.correctHand("play-90", 0, hand);
  assert.deepEqual(b.decision("play-90", "cs-v2", "").view.hand, hand);
  b.undo();
  assert.ok(b.decision("play-90", "cs-v2", "").blocked);
  b.redo();
  assert.equal(b.decision("play-90", "cs-v2", "").blocked, "");
  assert.equal(b.export().corrections, 1);
});

test("人工核实仅作用于本次已更正的差异，修改后须重新核对", () => {
  const b = new Book(),
    a = river(10, 3, "B3"),
    t = river(90, 0, "T9");
  b.ingest(frame(0, [a], [discard(a)]));
  b.ingest(full(1, [a]));
  b.ingest(frame(2, [a, t], [discard(t)]));
  b.edit("play-10", { codes: ["B2"] });
  const get = () => b.decision("play-90", "cs-v1", "");
  assert.ok(get().blocked);
  b.confirmRecord("play-90");
  assert.deepEqual(get().view.rivers[3], ["B2"]);
  b.edit("play-10", { codes: ["B4"] });
  assert.ok(get().blocked);
  b.undo();
  assert.equal(get().blocked, "");
});

test("同家刚刚报出且中间没有新动作，额外同名读数仅提示差异", () => {
  const b = new Book(),
    a = river(31, 0, "B6"),
    extra = river(32, 0, "B6");
  b.ingest(frame(0, [a], [discard(a)]));
  b.ingest(frame(1, [a, extra]));
  b.ingest(frame(2, [a, extra]));
  assert.equal(b.plays().length, 1);
  assert.ok(b.replay().blocked);
  assert.equal(b.replay().differences[0].ref.id, 32);
});
test("跨座的旧河牌编号不能自动补为本人新出牌", () => {
  const b = new Book(),
    a = river(44, 2, "B3"),
    other = { ...a, seat: 0 };
  b.ingest(frame(0, [a]));
  b.ingest(frame(1, [other]));
  b.ingest(frame(2, [other]));
  assert.equal(b.plays().length, 0);
  assert.ok(b.replay().blocked);
});

test("导出区分实际更正操作、撤销重做与仍生效更正，换片清零", () => {
  const b = new Book(),
    a = river(31, 0, "B6");
  b.ingest(frame(0, [a], [discard(a)]));
  b.edit("play-31", { seat: 2 });
  b.undo();
  b.redo();
  b.undo();
  b.edit("play-31", { seat: 3 });
  assert.deepEqual(b.export().activity, {
    edits: 2,
    undo: 2,
    redo: 1,
    active: 1,
  });
  b.reset();
  assert.equal(b.export().activity.edits, 0);
});

test("看清手牌后尚有新的跨区争议时暂停，后续无关的画面不能消除歧义", () => {
  const b = new Book(),
    a = river(44, 3, "W7"),
    t = river(90, 0, "T9");
  b.ingest(frame(0, [a], [discard(a)]));
  b.ingest(full(1, [a]));
  b.ingest(
    frame(
      2,
      [a],
      [],
      [{ kind: "transfer_pending", id: 44, code: "W7", seat: 1 }],
    ),
  );
  b.ingest(frame(3, [a, t], [discard(t)]));
  assert.ok(b.decision("play-90", "cs-v1", "").blocked);
});

test("连续同一手牌被遮挡后重读，使用最先已经完整的决策画面", () => {
  const b = new Book(),
    t = river(90, 0, "T9");
  b.ingest(full(0));
  const obscured = full(1);
  obscured.memory.turn = { state: "pending", frame: 0 };
  b.ingest(obscured);
  b.ingest(full(2));
  b.ingest(frame(3, [t], [discard(t)]));
  const d = b.decision("play-90", "cs-v1", "");
  assert.equal(d.at.frame, 0);
  assert.equal(d.blocked, "");
});
test("牌河轮转正常但两次弃牌之间有长时间未确认的空档，恢复后仍须复核", () => {
  const b = new Book(),
    t = river(10, 2, "T2"),
    next = river(11, 3, "W4"),
    mine = river(12, 0, "T9");
  b.ingest(frame(0, [t], [discard(t)]));
  for (let i = 1; i < 30; i++) b.ingest(frame(i, [t]));
  b.ingest(frame(30, [t, next], [discard(next)]));
  b.ingest(full(31, [t, next]));
  assert.match(b.replay().blocked, /间隔/);
  b.ingest(frame(32, [t, next, mine], [discard(mine)]));
  assert.equal(b.decision("play-12", "cs-v1", "").view, undefined);
  b.confirmRecord("play-12");
  assert.equal(b.decision("play-12", "cs-v1", "").blocked, "");
});
test("出牌前牌谱已能提示上次弃牌座位与本人回合冲突", () => {
  const b = new Book(),
    t = river(44, 1, "T2");
  b.ingest(frame(0, [t], [discard(t)]));
  b.ingest(full(1, [t]));
  assert.match(b.replay().blocked, /顺序/);
  const obscured = full(2, [t]);
  obscured.memory.turn = { state: "pending", frame: 1 };
  b.ingest(obscured);
  assert.match(b.replay().blocked, /顺序/);
});

test("两个落点已连入碰牌，原弃牌及暂记的落点不会重复计算", () => {
  const b = new Book(),
    source = river(7, 2, "B7"),
    middle = river(8, 3, "B7"),
    second = river(9, 3, "B7");
  b.ingest(frame(0, [source], [discard(source)]));
  b.ingest(frame(1, [source, middle], [discard(middle)]));
  b.ingest(frame(2, [source, middle, second]));
  b.ingest(frame(3, [source, middle, second]));
  const pack = {
    kind: "pack_confirmed",
    seat: 3,
    ids: [8, 9, 10],
    codes: ["B7", "B7", "B7"],
    pack: 1,
  };
  const visible = pack.ids.map((id) => ({
    zone: "meld",
    code: "B7",
    seat: 3,
    id,
    pack: 1,
  }));
  b.ingest(
    frame(
      4,
      visible,
      [],
      [
        pack,
        {
          kind: "relinked_set",
          pack: 1,
          seat: 3,
          removed: source,
          crossings: [8, 9],
        },
      ],
    ),
  );
  assert.equal(b.replay().counts.B7, 3);
  assert.equal(b.replay().blocked, "");
  assert.equal(b.replay().melds[3][0].from, "play-7");
  b.edit("play-7", { seat: 3 });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().counts.B7, 3);
});

test("复核座位只修正生效帧之后的牌谱，手工更正仍可覆盖并撤销", () => {
  const b = new Book(),
    original = river(31, 1, "W8"),
    changed = { ...original, seat: 3 };
  b.ingest(frame(0, [original], [discard(original)]));
  b.ingest(full(1, [original]));
  const before = b.current;
  const evidence = {
    kind: "seat_rechecked",
    frame: 2,
    origin: original,
    observation: { ...changed, frame: 2, ms: 400 },
  };
  b.ingest(frame(2, [changed], [], [evidence]));
  assert.deepEqual(b.replay().rivers[3], ["W8"]);
  assert.deepEqual(b.replay(before).rivers[1], ["W8"]);
  b.edit("play-31", { seat: 2 });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.deepEqual(b.replay().rivers[3], ["W8"]);
  assert.equal(b.export().seatRechecks[0].frame, 2);
});

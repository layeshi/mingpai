"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const Book = require("../vision/tiles/web/continuity_recheck.js");

const face = (id, seat, code, zone = "river") => ({
  id,
  seat,
  zone,
  code,
  state: "clear",
  surface: "face",
  confidence: 0.99,
  seat_score: 0.99,
  zone_score: 0.99,
});
const hand = (id, code) => face(id, 0, code, "hand");
const move = (t) => ({ ...t, kind: "transfer", previous: "hand" });
const discard = (t) => ({ ...t, kind: "discard" });
function push(
  b,
  f,
  {
    tiles = [],
    items = [],
    updates = [],
    packs = [],
    changes = [],
    turn = "observing",
    ...extra
  } = {},
) {
  const row = {
    frame: f,
    t_ms: 200 * f,
    segment: 1,
    tiles,
    changes,
    memory: {
      items: items.map((t) => ({ frame: f, ms: f * 200, ...t })),
      updates,
      packs,
      turn: { state: turn },
    },
    ...extra,
  };
  const snapshot = structuredClone(row);
  b.ingest(row);
  assert.deepEqual(row, snapshot);
}
function pack(tiles, frame, number = 1) {
  return {
    seat: tiles[0].seat,
    pack: number,
    frame,
    ids: tiles.map((t) => t.id),
    codes: tiles.map((t) => t.code),
    kind: "pung",
  };
}
const confirm = (p) => ({ ...p, kind: "pack_confirmed" });
const sc = (b, f = b.current.frame) =>
  b.replay(b.frames.get(f), false, "sc-v1");

test("吃牌的两张贡献先暂停，第三张未入账，证据齐全后只影响后续", () => {
  const b = new Book(),
    src = face(1, 3, "W1"),
    before = [hand(2, "W2"), hand(3, "W3")];
  const pair = [face(2, 0, "W2", "meld"), face(4, 0, "W3", "meld")];
  push(b, 0, { changes: [discard(src)], items: [src, ...before] });
  for (const f of [1, 2]) push(b, f, { tiles: pair, items: [src, ...before] });
  assert.equal(b.replay().pending, 1);
  assert.deepEqual(b.replay().rivers[3], ["W1"]);
  assert.deepEqual(b.replay().melds[0], []);
  const all = [...pair, face(5, 0, "W1", "meld")],
    p = pack(all, 3);
  push(b, 3, {
    items: all,
    packs: [p],
    updates: [
      confirm(p),
      { kind: "river_taken", pack: 1, removed: src, seat: 0, arrival: all[2] },
    ],
  });
  assert.equal(b.replay().pending, 0);
  assert.equal(b.replay(b.frames.get(2)).pending, 1);
  assert.equal(b.replay().melds[0].length, 1);
  b.edit("move-1", { ignored: true });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().blocked, "");
});
test("上家不符、没有碰前手牌或只看见一帧不推断吃牌", () => {
  for (const [seat, prior, n] of [
    [2, true, 2],
    [3, false, 2],
    [3, true, 1],
  ]) {
    const b = new Book(),
      src = face(1, seat, "B3"),
      items = [src];
    if (prior) items.push(hand(2, "B1"), hand(3, "B2"));
    push(b, 0, { changes: [discard(src)], items });
    for (let i = 1; i <= n; i++)
      push(b, i, {
        tiles: [face(2, 0, "B1", "meld"), face(3, 0, "B2", "meld")],
        items,
      });
    assert.equal(b.replay().pending, 0);
  }
});

test("旧碰换号后须整组复认，撤销和更早前缀不丢失疑点", () => {
  const b = new Book(),
    src = face(1, 3, "W3");
  const old = [2, 3, 4].map((i) => face(i, 0, "W3", "meld")),
    p = pack(old, 1);
  push(b, 0, { changes: [discard(src)], items: [src] });
  push(b, 1, {
    items: old,
    packs: [p],
    updates: [
      confirm(p),
      { kind: "river_taken", pack: 1, seat: 0, removed: src, arrival: old[0] },
    ],
  });
  const fresh = [5, 6, 7].map((i) => face(i, 0, "W3", "meld"));
  push(b, 2, {
    tiles: fresh,
    items: old,
    packs: [p],
    changes: fresh.map(move),
  });
  assert.ok(b.replay().blocked);
  push(b, 3, {
    tiles: fresh,
    items: fresh,
    packs: [{ ...pack(fresh, 3), disputed: true }],
  });
  assert.ok(b.replay().blocked);
  push(b, 4, { tiles: fresh, items: fresh, packs: [pack(fresh, 4)] });
  assert.equal(b.replay().blocked, "");
  assert.ok(b.replay(b.frames.get(2)).blocked);
  assert.equal(b.replay().counts.W3, 3);
  b.edit("set-1-1", { ignored: true });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().blocked, "");
});

function chow(overlap) {
  const b = new Book(),
    twin = face(9, 1, "B2"),
    src = face(1, 2, "B2"),
    early = face(1, 3, "B2", "meld");
  const all = [1, 2, 3].map((i) => face(10 + i, 3, "B" + i, "meld"));
  push(b, 0, { changes: [discard(twin)], items: [twin] });
  push(b, 1, { changes: [discard(src)], items: [twin, src] });
  push(b, 2, {
    items: [twin, early],
    tiles: [early],
    updates: [{ kind: "river_to_meld", id: 1, seat: 3, source: 2, code: "B2" }],
  });
  push(b, 3, { items: [twin, early], tiles: [early] });
  push(b, 4, { items: [twin, ...all], tiles: overlap ? [early, ...all] : all });
  const p = pack(all, 5);
  push(b, 5, {
    items: [twin, ...all],
    tiles: all,
    packs: [p],
    updates: [confirm(p)],
  });
  return b;
}
test("跨区后换号的吃牌保留另一张同名弃牌，同时入镜不合并", () => {
  const b = chow(false);
  assert.equal(b.replay().blocked, "");
  assert.deepEqual(b.replay().rivers, [[], ["B2"], [], []]);
  assert.equal(b.links[0].basis, "chow_reacquired");
  assert.ok(b.replay(b.frames.get(4)).pending);
  assert.ok(chow(true).replay().blocked);
  b.edit("play-1", { seat: 1 });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().blocked, "");
});
function pung({ short = true, branch = false, conflict = false } = {}) {
  const b = new Book(),
    first = face(10, 0, "T1"),
    drop = face(11, 1, "B9");
  const group = [11, 12, 13].map((i) => face(i, 2, "B9", "meld"));
  push(b, 0, { items: [first], changes: [discard(first)] });
  push(b, 1, { items: [first], tiles: [drop] });
  push(b, 2, {
    items: [first],
    tiles: short ? [{ ...drop, seat: branch ? 3 : 1 }] : [],
  });
  push(b, 3, { items: [first], tiles: group });
  const p = pack(group, 4);
  push(b, 4, {
    items: [first, ...group, ...(conflict ? [drop] : [])],
    tiles: group,
    packs: [p],
    updates: [confirm(p)],
  });
  return b;
}
test("同号短落点到成组才入账，不回填较早帧，不自动恢复本人弃牌", () => {
  const b = pung();
  assert.equal(b.replay().blocked, "");
  assert.equal(b.replay().counts.B9, 3);
  assert.equal(b.entries.find((e) => e.key === "play-11").actionFrame, 2);
  assert.ok(!b.replay(b.frames.get(3)).items.some((e) => e.key === "play-11"));
  assert.equal(b.plays().length, 1);
  for (const options of [
    { short: false },
    { branch: true },
    { conflict: true },
  ])
    assert.ok(pung(options).replay().blocked);
});

function afterPung(mismatch = false) {
  const b = new Book(),
    prev = face(10, 0, "T1"),
    src = face(11, 1, "B9");
  const group = [21, 12, 13].map((i) => face(i, 0, "B9", "meld"));
  const rest = "W1 W2 W3 W4 W5 W6 W7 W8 W9 T3 T4"
    .split(" ")
    .map((c, i) => hand(40 + i, c));
  const before = [...rest, hand(12, "B9"), hand(13, "B9")];
  push(b, 0, { items: [prev, ...before], changes: [discard(prev)] });
  push(b, 1, {
    items: [prev, ...before],
    tiles: [{ ...src, id: 15, border: true }],
  });
  push(b, 2, { items: [prev, ...before], tiles: [src] });
  push(b, 3, { items: [prev, ...before], tiles: [group[0]] });
  push(b, 4, {
    items: [prev, ...before],
    tiles: group,
    changes: group.slice(1).map(move),
  });
  const p = pack(group, 5);
  const kept = mismatch ? [hand(90, "W1"), ...rest.slice(1)] : rest;
  const items = [prev, ...kept, ...group];
  push(b, 5, {
    tiles: group,
    items,
    packs: [p],
    turn: "stale",
    updates: [confirm(p)],
  });
  const own = face(40, 0, "W1");
  push(b, 6, {
    items: [prev, own, ...rest.slice(1), ...group],
    packs: [p],
    changes: [discard(own)],
  });
  return b;
}
test("碰后用原整手减去两个实体，余牌换号不能重用旧读数", () => {
  const b = afterPung();
  assert.equal(b.links[0].basis, "paired_landing");
  const d = b.decision("play-40", "cs-v1", "");
  assert.equal(d.at.frame, 5);
  assert.equal(d.view.hand.length, 11);
  assert.ok(!d.view.hand.includes("B9"));
  assert.equal(b.export().revision, "18.3");
  assert.equal(b.restored.length, 1);
  assert.ok(afterPung(true).decision("play-40", "cs-v1", "").blocked);
});

function retire(seat = 1) {
  const b = new Book(),
    src = face(55, 3, "B5");
  const row = (n, surface) =>
    Array.from({ length: n }, (_, i) => ({
      id: i + 60,
      seat,
      zone: "hand",
      surface,
      zone_score: 1,
      seat_score: 1,
    }));
  push(b, 0, { changes: [discard(src)], items: [src], tiles: row(12, "back") });
  push(b, 1, { items: [src], tiles: row(11, "back") });
  for (let f = 2; f <= 5; f++)
    push(b, f, { items: [src], tiles: row(8, "face") });
  return b;
}
test("四川缺牌背时四次亮牌与紧邻弃牌共同定位，长沙不离场", () => {
  const b = retire();
  assert.deepEqual(sc(b, 4).activeSeats, [0, 1, 2, 3]);
  assert.deepEqual(sc(b).activeSeats, [0, 2, 3]);
  assert.equal(sc(b).exits[0].from, "play-55");
  assert.deepEqual(
    b.replay(b.current, false, "cs-v1").activeSeats,
    [0, 1, 2, 3],
  );
  b.edit("play-55", { codes: ["W3"] });
  assert.ok(sc(b).invalidOrder);
  b.undo();
  assert.equal(sc(b).blocked, "");
  b.edit(b.reveals[0].key, { ignored: true });
  b.confirmExit(5, 1, "hu", "play-55");
  assert.equal(sc(b).exits[0].basis, "manual");
  b.undo();
  assert.equal(sc(b).exits.length, 0);
  b.redo();
  assert.equal(sc(b).exits.length, 1);
});
test("可能自摸时只给亮牌线索，断流后清除所有旧线索", () => {
  const b = new Book(),
    src = face(55, 1, "B5");
  const row = (n, surface) =>
    Array.from({ length: n }, (_, i) => ({
      id: 60 + i,
      seat: 2,
      zone: "hand",
      surface,
      zone_score: 1,
      seat_score: 1,
    }));
  push(b, 0, { changes: [discard(src)], items: [src], tiles: row(12, "back") });
  push(b, 1, { items: [src], tiles: row(11, "back") });
  for (let f = 2; f <= 5; f++)
    push(b, f, { items: [src], tiles: row(8, "face") });
  assert.equal(b.previews.length, 1);
  assert.equal(sc(b).exits.length, 0);
  push(b, 8, { reset: true, segment: 2 });
  assert.equal(b.previews.length, 0);
  assert.equal(b.reads.length, 0);
  assert.equal(b.reappearances.size, 0);
  assert.ok(sc(b).blocked);
});

test("更正副露使原来的两张贡献失效，撤销后恢复", () => {
  const b = afterPung();
  b.edit("set-1-5", { codes: ["B7", "B8", "B9"], seat: 0 });
  b.edit("play-11", { seat: 3 });
  assert.ok(!b.decision("play-40", "cs-v1", "").view);
  b.undo();
  b.undo();
  assert.ok(b.decision("play-40", "cs-v1", "").view);
});

test("补杠要求第四张的移动路径、四个不同编号和三帧同时出现", () => {
  function upgrade(withTransfer = true, overlap = false) {
    const b = new Book(),
      src = face(1, 0, "W7");
    push(b, 0, { items: [src], changes: [discard(src)] });
    const group = [1, 2, 3].map((i) => ({
        ...face(i, 1, "W7", "meld"),
        pack: 1,
      })),
      p = pack(group, 1);
    push(b, 1, {
      items: group,
      packs: [p],
      updates: [
        confirm(p),
        {
          kind: "river_taken",
          pack: 1,
          seat: 1,
          removed: src,
          arrival: group[0],
        },
      ],
    });
    const drop = face(9, 1, "T2");
    push(b, 2, {
      items: [drop, ...group],
      packs: [p],
      changes: [discard(drop)],
    });
    let items = [drop, ...group];
    for (const f of [3, 4, 5]) {
      const other = face(10 + f, (f - 1) % 4, "B3");
      items = [...items, other];
      push(b, f, { items, packs: [p], changes: [discard(other)] });
    }
    push(b, 6, { items, packs: [p], tiles: [{ id: 4, zone: "moving" }] });
    const extra = face(4, 1, "W7", "meld");
    for (let f = 7; f <= 9; f++) {
      const tiles = [...group, extra];
      const arrivals = tiles.map((t) => ({ ...t, frame: f, ms: f * 200 }));
      if (overlap) arrivals[2] = arrivals[1];
      push(b, f, {
        items,
        packs: [p],
        tiles,
        updates: [{ kind: "kong_pending", pack: 1, arrivals }],
        changes: f === 7 && withTransfer ? [move(extra)] : [],
      });
    }
    return b;
  }
  const b = upgrade();
  assert.equal(sc(b, 8).pending, 1);
  assert.equal(sc(b).blocked, "");
  assert.equal(sc(b).counts.W7, 4);
  assert.equal(sc(b).melds[1][0].kind, "杠");
  assert.ok(sc(upgrade(false)).blocked);
  assert.ok(sc(upgrade(true, true)).blocked);
});

test("转头时须同时跟住新落点和同席已记弃牌，单张漂移不能补记", () => {
  const tile = (id, seat, code, x, y) => ({
    ...face(id, seat, code),
    quad: [
      [x, y],
      [x + 40, y],
      [x + 40, y + 20],
      [x, y + 20],
    ],
  });
  function pan(drift) {
    const b = new Book(),
      known = tile(1, 3, "B1", 150, 220),
      fresh = { ...tile(6, 3, "B4", 150, 245), status: "new", seen: 1 };
    const river = [];
    for (const [i, t] of [
      known,
      face(2, 0, "T1"),
      face(3, 1, "B2"),
      face(4, 2, "T3"),
    ].entries()) {
      river.push({ ...t, frame: i });
      push(b, i, { items: river, changes: [discard(t)] });
    }
    push(b, 4, { items: river, tiles: [known, fresh] });
    for (let i = 5; i <= 7; i++)
      push(b, i, {
        items: river.slice(1),
        tiles: [known, fresh].map((t) => ({
          ...t,
          zone: "unknown",
          seat: null,
          event_uncertain: true,
          quad: t.quad.map(([x, y]) => [
            x - 10 * i + (drift && t === fresh ? 40 : 0),
            y - i,
          ]),
        })),
      });
    return b;
  }
  const b = pan(false);
  assert.deepEqual(b.replay().rivers[3], ["B1", "B4"]);
  assert.equal(b.replay().blocked, "");
  assert.ok(b.replay(b.frames.get(6)).blocked);
  assert.ok(pan(true).replay().blocked);
  b.edit("play-6", { ignored: true });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().blocked, "");
});

test("同帧三张、取牌路径、后续复读及接收方出牌都齐全才接回碰牌", () => {
  const b = new Book(),
    src = face(3, 1, "T8"),
    group = [3, 4, 5].map((i) => face(i, 3, "T8", "meld"));
  push(b, 0, { items: [src], changes: [discard(src)] });
  push(b, 1, {
    items: [group[0]],
    tiles: [group[0]],
    updates: [{ kind: "river_to_meld", id: 3, seat: 3, source: 1, code: "T8" }],
  });
  push(b, 2, { items: group, tiles: group, changes: [move(group[1])] });
  for (const f of [3, 4]) push(b, f, { items: group, tiles: [group[f - 3]] });
  const next = face(8, 3, "B9");
  push(b, 5, { items: [...group, next], changes: [discard(next)] });
  assert.ok(b.replay(b.frames.get(4)).pending);
  assert.equal(b.replay().blocked, "");
  assert.equal(b.replay().counts.T8, 3);
  const p = pack(group, 6);
  push(b, 6, {
    items: [...group, next],
    tiles: group,
    packs: [p],
    updates: [confirm(p)],
  });
  assert.equal(b.replay().counts.T8, 3);
  assert.equal(b.replay().melds[3].length, 1);
  assert.equal(b.replay().blocked, "");
  assert.equal(b.replay(b.frames.get(5)).melds[3][0].from, "play-3");
});

test("下家吃牌可在三次完整余牌后追认来源，不为漏拍弃牌提供比较", () => {
  function chowProof(mismatch) {
    const b = new Book(),
      src = face(3, 3, "B7");
    const full = "W2 T1 T2 T3 T4 T5 T6 T7 B1 B2 B3 B4 B5 B6"
      .split(" ")
      .map((c, i) => hand(10 + i, c));
    const group = [1, 2, 3].map((i) => face(30 + i, 1, "W" + i, "meld"));
    push(b, 0, { items: [src], changes: [discard(src)] });
    push(b, 1, { items: [src, ...full], turn: "ready" });
    push(b, 2, { items: [src, ...full], tiles: [group[1]] });
    const p = pack(group, 3);
    push(b, 3, {
      items: [src, ...full, ...group],
      tiles: group,
      packs: [p],
      updates: [confirm(p)],
      changes: [move(group[0]), move(group[2])],
    });
    const rest = full.slice(1);
    if (mismatch) rest[0] = hand(11, "W3");
    for (let f = 4; f <= 6; f++)
      push(b, f, { tiles: rest, items: [src, ...rest, ...group], packs: [p] });
    return b;
  }
  const b = chowProof(false);
  assert.ok(b.replay(b.frames.get(5)).blocked);
  assert.equal(b.replay().blocked, "");
  assert.equal(b.replay().melds[1][0].from, "chow-source-1");
  assert.ok(!b.decision("chow-source-1", "cs-v1", "").view);
  assert.ok(chowProof(true).replay().blocked);
  b.edit("chow-source-1", { ignored: true });
  assert.ok(b.replay().blocked);
  b.undo();
  assert.equal(b.replay().blocked, "");
});

test("短暂落入牌河的编号须重新回到原碰才消除复读", () => {
  const b = new Book(),
    src = face(9, 0, "W4"),
    group = [1, 2, 3].map((i) => face(i, 2, "W4", "meld")),
    p = pack(group, 1);
  push(b, 0, { items: [src], changes: [discard(src)] });
  push(b, 1, {
    items: group,
    packs: [p],
    updates: [
      confirm(p),
      {
        kind: "river_taken",
        pack: 1,
        seat: 2,
        removed: src,
        arrival: group[0],
      },
    ],
  });
  const next = face(8, 2, "T1"),
    drop = face(11, 2, "W4");
  push(b, 2, { items: [...group, next], packs: [p], changes: [discard(next)] });
  for (const f of [3, 4])
    push(b, f, { tiles: [drop], items: [...group, next, drop], packs: [p] });
  const ret = { ...drop, zone: "meld" };
  push(b, 5, {
    tiles: [ret],
    items: [...group, next],
    packs: [p],
    changes: [{ ...ret, kind: "transfer", previous: "river" }],
  });
  assert.ok(b.replay().blocked);
  const fresh = [group[0], group[1], ret];
  push(b, 6, {
    tiles: fresh,
    items: [...fresh, next],
    packs: [pack(fresh, 6)],
  });
  assert.equal(b.replay().blocked, "");
  assert.equal(b.replay().counts.W4, 3);
  assert.ok(b.replay(b.frames.get(5)).blocked);
});

test("本人吃牌的来源已入组，另一张分区不明时先暂停且不额外计数", () => {
  const b = new Book(),
    src = face(9, 3, "W3"),
    original = [hand(1, "W1"), hand(2, "W2")];
  const items = [src, ...original];
  push(b, 0, { items, changes: [discard(src)] });
  const split = [
    { ...src, zone: "meld", seat: 0 },
    { ...original[0], zone: "meld" },
    { ...original[1], zone: "unknown", seat: null },
  ];
  for (const f of [1, 2]) push(b, f, { tiles: split, items });
  assert.equal(b.replay().pending, 1);
  assert.deepEqual(b.replay().rivers[3], ["W3"]);
  assert.equal(b.replay().melds[0].length, 0);
  const group = split.map((t) => ({ ...t, zone: "meld", seat: 0 })),
    p = pack(group, 3);
  push(b, 3, {
    tiles: group,
    items: group,
    packs: [p],
    updates: [
      confirm(p),
      {
        kind: "river_taken",
        pack: 1,
        seat: 0,
        removed: src,
        arrival: group[0],
      },
    ],
  });
  assert.equal(b.replay().pending, 0);
  assert.equal(b.replay(b.frames.get(2)).pending, 1);
});

test("碰后两次整手读数冲突或刚出现遮挡时撤回比较，既有遮挡不误拦", () => {
  function trial(mode) {
    const b = new Book(),
      src = face(99, 3, "T8");
    const group = [10, 11, 99].map((i) => face(i, 0, "T8", "meld")),
      p = pack(group, 4);
    const handRow = "T1 T2 T3 T4 T5 T6 W1 W2 W3 W4 W5"
      .split(" ")
      .map((c, i) => ({ ...hand(i + 20, c), frame: 0, ms: 0 }));
    push(b, 0, { items: [src], changes: [discard(src)] });
    push(b, 1, { items: [src], tiles: [{ ...handRow[0], zone: "moving" }] });
    push(b, 2, { items: [src], tiles: handRow });
    push(b, 3, { items: [src], tiles: mode === "ongoing" ? [] : handRow });
    const hidden = { ...handRow[0], code: null, state: "occluded" };
    push(b, 4, {
      tiles: mode === "conflict" ? handRow : [hidden],
      items: [...group, ...handRow],
      packs: [p],
      turn: "ready",
      updates: [
        confirm(p),
        {
          kind: "river_taken",
          pack: 1,
          seat: 0,
          removed: src,
          arrival: group[2],
        },
      ],
    });
    const later =
      mode === "conflict" ? [...handRow.slice(0, -1), hand(55, "B7")] : handRow;
    push(b, 5, {
      tiles: later,
      items: [...group, ...later],
      packs: [p],
      turn: mode === "conflict" ? "ready" : "pending",
    });
    const own = face(20, 0, "T1");
    push(b, 6, {
      items: [...group, ...later.slice(1), own],
      packs: [p],
      changes: [discard(own)],
    });
    return b.decision("play-20", "cs-v1", "");
  }
  assert.match(trial("conflict").blocked, /整手读数不一致/);
  assert.match(trial("new").blocked, /牌面不清/);
  assert.ok(trial("ongoing").view);
});

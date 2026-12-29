"use strict";
// Stream observations only. Resolve all four rule/lack branches before scoring.
const readline = require("node:readline");
const PublicBook = require("./web/public_actions.js");
const ResumeBook = require("./web/resume.js");

function snapshot(book, play) {
  const candidates = {};
  for (const missing of ["", "W", "B", "T"]) {
    const d = book.decision(play.key, missing ? "sc-v1" : "cs-v1", missing);
    const q = d.record;
    candidates[missing] = {
      frame: d.at?.frame,
      blocked: d.blocked,
      view: d.view,
      raw: d.at
        ? { hand: d.hand, rivers: d.rivers, melds: d.melds }
        : undefined,
      pending: q?.items
        .filter((x) => x.pending)
        .map((x) => [x.key, x.frame, x.pending]),
      differences: q?.differences?.length,
      active: q?.activeSeats,
      gaps: q?.gaps,
      changes: q?.items
        .filter((e) => e.proof?.basis && e.from)
        .map((e) => e.key),
    };
  }
  return {
    key: play.key,
    segment: book.last.segment,
    frame: play.frame,
    code: play.codes[0],
    ms: play.ref?.ms ?? play.ms,
    basis: play.basis,
    candidates,
  };
}

function recordsAt(book, frame, raw = true) {
  const record = { frame: frame.frame, segment: frame.segment };
  for (const rule of ["cs", "sc"]) {
    const q = book.replay(frame, raw, rule + "-v1");
    record[rule] = {
      blocked: q.blocked,
      rivers: q.rivers,
      melds: q.melds.map((g) => g.map((x) => x.codes)),
    };
  }
  return record;
}

async function run(source, variants = ["source"]) {
  const runs = variants.map((name) => {
    if (!["control", "source"].includes(name)) throw Error("未知牌谱");
    return {
      name,
      book: name === "control" ? new ResumeBook() : new PublicBook(),
      first: new Map(),
      records: [],
      proofs: [],
      turnovers: [],
    };
  });
  const input = readline.createInterface({ input: source });
  let previous;
  for await (const line of input) {
    const row = JSON.parse(line);
    if (
      previous &&
      (row.frame !== previous.frame + 1 || row.t_ms <= previous.t_ms)
    )
      throw Error("非连续输入");
    previous = row;
    for (const { book, first, records, proofs, turnovers } of runs) {
      book.ingest(row);
      for (const p of book.plays()) {
        const key = book.last.segment + "/" + p.key;
        if (!first.has(key)) first.set(key, snapshot(book, p));
      }
      records.push(recordsAt(book, book.current));
      for (const e of book.reveals)
        if (e.frame === row.frame && e.basis === "row_turnover")
          turnovers.push({
            seat: e.seat,
            source: e.origin.seat,
            code: e.origin.codes[0],
            start: e.start,
            frame: e.frame,
          });
      if (book.receipts)
        for (const p of book.receipts.values())
          if (p.frame === row.frame) proofs.push(p);
    }
  }
  const output = {};
  for (const { name, book, first, records, proofs, turnovers } of runs) {
    const plays = book.plays().map((p) => snapshot(book, p));
    const changed = plays
      .filter((p) => {
        const before = first.get(p.segment + "/" + p.key);
        return Object.entries(p.candidates).some(([k, x]) => {
          const old = before?.candidates[k];
          return (
            (old?.view || x.view) &&
            (old?.frame !== x.frame ||
              JSON.stringify(old?.view) !== JSON.stringify(x.view))
          );
        });
      })
      .map((p) => p.frame);
    if (book.activity.edits) throw Error("人工修改进入自动评测");
    output[name] = {
      plays,
      changed,
      records,
      proofs,
      turnovers,
      origins: book.origins,
      landings: [...book.landed],
    };
  }
  return output;
}
if (require.main === module)
  run(process.stdin, process.argv[2]?.split(",")).then((answer) =>
    console.log(JSON.stringify(answer)),
  );
module.exports = { snapshot, recordsAt, run };

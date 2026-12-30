"use strict";
// Preserve public_stream's wire format. A separate frame callback observes
// the first publication of each snapshot, including already closed segments.
const readline = require("node:readline");
const EventBook = require("./web/event_book.js");
const ResumeBook = require("./web/resume.js");
const { snapshot, recordsAt } = require("./public_stream.cjs");

async function run(source, variants = ["source"], onFrame) {
  const runs = variants.map((name) => {
    if (!["control", "source"].includes(name)) throw Error("未知牌谱");
    return {
      name,
      book: name === "source" ? new EventBook() : new ResumeBook(),
      first: new Map(),
      records: [],
      proofs: [],
      turnovers: [],
    };
  });
  let previous;
  for await (const line of readline.createInterface({ input: source })) {
    const row = JSON.parse(line);
    if (previous && (row.frame !== previous.frame + 1 || row.t_ms <= previous.t_ms))
      throw Error("非连续输入");
    previous = row;
    for (const { name, book, first, records, proofs, turnovers } of runs) {
      book.ingest(row);
      const issued = [];
      for (const p of book.plays()) {
        const key = book.last.segment + "/" + p.key;
        if (first.has(key) || p.revision_id) continue;
        const play = snapshot(book, p);
        first.set(key, play);
        issued.push(play);
      }
      const record = recordsAt(book, book.current);
      records.push(record);
      for (const e of book.reveals)
        if (e.frame === row.frame && e.basis === "row_turnover")
          turnovers.push({
            seat: e.seat,
            source: e.origin.seat,
            code: e.origin.codes[0],
            start: e.start,
            frame: e.frame,
          });
      for (const p of book.receipts?.values() ?? []) if (p.frame === row.frame) proofs.push(p);
      if (name === "source") onFrame?.(book, record, issued);
    }
  }
  const result = {};
  for (const { name, book, first, records, proofs, turnovers } of runs) {
    if (book.activity.edits) throw Error("人工修改进入自动评测");
    // Keep the original publication even if a later seat correction
    // removes a reported discard from the current player's river.
    const plays = [...first.values()];
    const changed = book
      .plays()
      .map((p) => snapshot(book, p))
      .filter((p) => {
        const before = first.get(p.segment + "/" + p.key);
        return Object.entries(p.candidates).some(([k, x]) => {
          const old = before?.candidates[k];
          return (
            (old?.view || x.view) &&
            (old?.frame !== x.frame || JSON.stringify(old?.view) !== JSON.stringify(x.view))
          );
        });
      })
      .map((p) => p.frame);
    result[name] = {
      plays,
      changed,
      records,
      proofs,
      turnovers,
      origins: book.origins,
      landings: [...book.landed],
    };
  }
  return result;
}

// Extra telemetry is opt-in. The normal public_stream wire format is unchanged.
async function trace(source, base) {
  const states = [];
  let previous;
  const result = await run(source, ["source"], (book, record, issued) => {
    const f = record.frame;
    const alt = book.candidate(f);
    const at = alt ?? book.current;
    const gates = {};
    for (const rule of ["cs-v1", "sc-v1"]) {
      const q = book.replay(at, false, rule);
      for (const m of rule === "cs-v1" ? [""] : ["W", "B", "T"])
        gates[m] = book.gates(at, rule, m, q);
      if (!base || rule !== "sc-v1") continue;
      const actions = q.items
        .filter(e => !e.ignored && !e.resolved && ["play","set","change"].includes(e.type))
        .map(({type,key,frame,id,seat,codes,pack,ids,from,pending,taken}) =>
          ({type,key,frame,id,seat,codes,pack,ids,from,pending,taken}));
      const exits = book.departures(at, book.edits)
        .map(({seat,key,frame,start,kind,from}) => ({seat,key,frame,start,kind,from}));
      const state = {actions, active:q.activeSeats, exits, clean:!q.blocked,
        holes:q.items.filter(e => e.type === "gap" && e.pending).map(e => e.key)};
      const value = JSON.stringify(state);
      if (value !== previous) states.push([f,state]);
      previous = value;
    }
    const receipts = [...book.revisions.values()].filter(r =>
      r.kind !== "hand_candidate" && (r.applied_frame === f || r.invalidated_frame === f)).map(r => structuredClone(r));
    Object.assign(record, {issued, gates, receipts, hand:at.hand.map(t=>t.code), candidate:!!alt});
  });
  return {...result.source, states};
}

if (require.main === module) {
  const mode = process.argv[2];
  const task = ["--base","--trial"].includes(mode)
    ? trace(process.stdin, mode === "--base") : run(process.stdin, mode?.split(","));
  task.then(answer => console.log(JSON.stringify(answer)));
}
module.exports = { run, snapshot, recordsAt, trace };

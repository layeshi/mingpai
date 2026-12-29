"use strict";
const Baseline = require("./web/continuity_recheck.js");
const Candidate = require("./web/resume.js");
const lineReader = require("node:readline");
function decision(b, p) {
  const candidates = {};
  for (const missing of ["", "W", "B", "T"]) {
    const d = b.decision(p.key, missing ? "sc-v1" : "cs-v1", missing),
      q = d.record;
    candidates[missing] = {
      frame: d.at?.frame,
      blocked: d.blocked,
      view: d.view,
      raw: d.at
        ? { hand: d.hand, rivers: d.rivers, melds: d.melds }
        : undefined,
      gaps: q?.gaps,
      pending: q?.items
        .filter((e) => e.pending)
        .map((e) => [e.key, e.frame, e.pending]),
      changes: q?.items.filter((e) => e.sourceOnly).map((e) => e.key),
      differences: q?.differences?.length,
      active: q?.activeSeats,
    };
  }
  return {
    key: p.key,
    segment: b.last.segment,
    frame: p.frame,
    code: p.codes[0],
    ms: p.ref?.ms ?? p.ms,
    basis: p.basis,
    candidates,
  };
}
function run(source, variants = ["baseline", "resume"]) {
  const books = {},
    first = {};
  const answers = {};
  for (const v of variants) {
    if (!["baseline", "resume", "order", "origin"].includes(v)) throw Error(v);
    books[v] =
      v === "baseline"
        ? new Baseline()
        : new Candidate({ origin: v !== "order", order: v !== "origin" });
    answers[v] = { records: [] };
    first[v] = new Map();
  }
  const lines = lineReader.createInterface({ input: source });
  let previous;
  lines.on("line", (line) => {
    const row = JSON.parse(line);
    if (
      previous &&
      (row.frame !== previous.frame + 1 || row.t_ms <= previous.t_ms)
    )
      throw Error("时序不连续");
    previous = row;
    for (const [v, b] of Object.entries(books)) {
      b.ingest(row);
      for (const play of b.plays()) {
        if (!first[v].has(play.key)) first[v].set(play.key, decision(b, play));
      }
      const record = { frame: row.frame, segment: row.segment };
      for (const rule of ["cs", "sc"]) {
        const q = b.replay(b.current, true, rule + "-v1");
        record[rule] = {
          blocked: q.blocked,
          rivers: q.rivers,
          melds: q.melds.map((g) => g.map((t) => t.codes)),
        };
      }
      answers[v].records.push(record);
    }
  });
  lines.on("close", () => {
    for (const [v, b] of Object.entries(books)) {
      const plays = b.plays().map((p) => decision(b, p));
      const changed = plays
        .filter(
          (p) =>
            p.candidates &&
            Object.keys(p.candidates).some((k) => {
              const before = first[v].get(p.key)?.candidates[k];
              const now = p.candidates[k];
              return (
                now.view &&
                (before?.frame !== now.frame ||
                  JSON.stringify(before.view) !== JSON.stringify(now.view))
              );
            }),
        )
        .map((p) => p.frame);
      answers[v].changed = changed;
      if (b.activity.edits) throw Error("自动组有人工干预");
      Object.assign(answers[v], {
        plays,
        origins: b.origins,
        landings: b.landed ? [...b.landed] : [],
      });
    }
    console.log(JSON.stringify(answers));
  });
}
if (require.main === module) run(process.stdin, process.argv[2]?.split(","));
module.exports = run;

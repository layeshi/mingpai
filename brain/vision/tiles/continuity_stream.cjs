"use strict";
const Baseline = require("./web/turn_order.js");
const Candidate = require("./web/continuity_recheck.js");
const input = require("node:readline").createInterface({
  input: process.stdin,
});
const books = { v182: new Baseline(), v183: new Candidate() };
function snapshot(book, rule) {
  const { rivers, melds, blocked } = book.replay(book.current, false, rule);
  return {
    rivers,
    melds: melds.map((groups) => groups.map((g) => g.codes)),
    blocked,
  };
}
function decisions(book) {
  return book.plays().map((p) => {
    const candidates = {};
    for (const missing of ["", "W", "B", "T"]) {
      const d = book.decision(p.key, missing ? "sc-v1" : "cs-v1", missing);
      candidates[missing] = {
        frame: d.at?.frame,
        blocked: d.blocked,
        view: d.view,
        pending: d.record?.items.filter((e) => e.pending).map((e) => e.key),
        gaps: d.record?.gaps,
        restored: d.at?.turn?.proof,
        active: d.record?.activeSeats,
        exits: d.record?.exits.map((e) => e.frame),
        links: d.record?.items.filter((e) => e.proof).map((e) => e.proof.frame),
      };
    }
    return {
      frame: p.frame,
      ms: p.ref?.ms ?? p.ms,
      code: p.codes[0],
      basis: p.basis,
      candidates,
    };
  });
}
input.on("line", (line) => {
  const row = JSON.parse(line);
  const out = { frame: row.frame };
  for (const [name, b] of Object.entries(books)) {
    b.ingest(row);
    out[name] = { cs: snapshot(b, "cs-v1"), sc: snapshot(b, "sc-v1") };
  }
  console.log(JSON.stringify(out));
});
input.on("close", () => {
  const { v182, v183 } = books;
  const out = {
    v182: decisions(v182),
    v183: decisions(v183),
    edits: v182.activity.edits + v183.activity.edits,
    exits: v183.reveals,
    previews: v183.previews,
    links: v183.links,
    restored: v183.restored,
    fourths: v183.entries.filter((e) => e.simultaneous),
    reappeared: [...v183.reappearances],
    recovered: {
      riverPairs: v183.riverPairs,
      packReturns: [...v183.packReturns],
      chowOrigins: v183.chowOrigins,
      directKongs: [...v183.kongs],
    },
    partial: v183.entries.filter((e) => e.basis === "chow_forming"),
    checks: [],
  };
  // Separate counterfactual: withhold one exit, then confirm it in the UI.
  for (const e of v183.reveals) {
    if (e.kind === "unknown") continue;
    v183.edit(e.key, { ignored: true });
    const disabled = decisions(v183);
    try {
      v183.confirmExit(e.frame, e.seat, e.kind, e.from);
      out.checks.push({ frame: e.frame, disabled, confirmed: decisions(v183) });
      v183.undo();
    } catch (error) {
      out.checks.push({ frame: e.frame, error: error.message });
    }
    v183.undo();
  }
  console.log(JSON.stringify(out));
});

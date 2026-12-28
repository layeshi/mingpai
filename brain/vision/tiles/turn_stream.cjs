// Both rule branches are sealed before the scorer knows the game or declared lack.
const Baseline = require("./web/replay.js");
const Candidate = require("./web/turn_order.js");
const old = new Baseline(),
  book = new Candidate();
const input = require("node:readline").createInterface({
  input: process.stdin,
});
function snapshot(q) {
  const { rivers, melds, blocked } = q;
  return {
    rivers,
    melds: melds.map((groups) => groups.map((g) => g.codes)),
    blocked,
  };
}
function decisions(b) {
  return b.plays().map((p) => {
    const candidates = {};
    for (const missing of ["", "W", "B", "T"]) {
      const d = b.decision(p.key, missing ? "sc-v1" : "cs-v1", missing);
      const q = d.record;
      candidates[missing] = {
        frame: d.at?.frame,
        blocked: d.blocked,
        view: d.view,
        gaps: q?.gaps,
        pending: q?.items.filter((e) => e.pending).map((e) => e.key),
        exits: q?.exits?.map((e) => e.frame),
        active: q?.activeSeats,
        links: q?.items.filter((e) => e.proof).map((e) => e.proof.frame),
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
  const { base, changes, memory } = JSON.parse(line);
  old.ingest(base);
  book.ingest({ ...base, changes, memory });
  console.log(
    JSON.stringify({
      frame: base.frame,
      v181: snapshot(old.replay()),
      sc: snapshot(book.replay(book.current, false, "sc-v1")),
      cs: snapshot(book.replay()),
    }),
  );
});
input.on("close", () => {
  const automatic = decisions(book);
  const manualEdits = book.activity.edits;
  // A separate paired control. Withhold one visible transition, then enter
  // the exact same observation through the reviewer's undoable UI operation.
  const checks = [];
  for (const e of book.reveals) {
    if (e.kind === "unknown") continue;
    book.edit(e.key, { ignored: true });
    const disabled = decisions(book);
    try {
      book.confirmExit(e.frame, e.seat, e.kind, e.from);
      checks.push({
        frame: e.frame,
        seat: e.seat,
        kind: e.kind,
        disabled,
        confirmed: decisions(book),
      });
      book.undo();
    } catch (error) {
      checks.push({
        frame: e.frame,
        seat: e.seat,
        kind: e.kind,
        error: error.message,
      });
    }
    book.undo();
  }
  console.log(
    JSON.stringify({
      v181: decisions(old),
      v182: automatic,
      manualEdits,
      checks,
      links: book.links,
      reveals: book.reveals,
      actions: book.entries,
    }),
  );
});

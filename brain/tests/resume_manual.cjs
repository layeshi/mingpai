"use strict";
// Already opened recordings only. Exercise the same manual actions as the UI.
const Book = require("../vision/tiles/web/resume.js");
const assert = require("node:assert/strict");
const input = require("node:readline").createInterface({
  input: process.stdin,
});
const report = {},
  book = new Book(),
  records = [];
input.on("line", (line) => {
  const r = JSON.parse(line);
  book.ingest(r);
  const entry = { frame: r.frame, segment: r.segment };
  for (const rule of ["cs", "sc"]) {
    const q = book.replay(book.current, true, rule + "-v1");
    entry[rule] = {
      blocked: q.blocked,
      rivers: q.rivers,
      melds: q.melds.map((g) => g.map((t) => t.codes)),
    };
  }
  records.push(entry);
});
function plays() {
  return book.plays().map((p) => {
    const candidates = {};
    for (const m of ["", "W", "B", "T"]) {
      const d = book.decision(p.key, m ? "sc-v1" : "cs-v1", m);
      candidates[m] = {
        frame: d.at?.frame,
        blocked: d.blocked,
        view: d.view,
        raw: d.at
          ? { hand: d.hand, rivers: d.rivers, melds: d.melds }
          : undefined,
        gaps: d.record?.gaps,
      };
    }
    return {
      frame: p.frame,
      segment: book.last.segment,
      code: p.codes[0],
      ms: p.ref?.ms ?? p.ms,
      basis: p.basis,
      candidates,
    };
  });
}
function keep(k) {
  report[k] = { plays: plays(), records, edits: book.edits.size };
}
function interval(which, rule, missing) {
  const play = book.plays()[which],
    q = book.decision(play.key, rule, missing).record;
  const gap = q.gaps.find((g) => g.reason.startsWith("弃牌间隔较长"));
  book.confirmInterval(play.key, rule, missing, gap.start, gap.frame);
  assert.equal(
    book.decision(play.key, rule, missing).record.reviewedGaps.length,
    1,
  );
}
input.on("close", () => {
  keep("auto");
  switch (process.argv[2]) {
    case "2770338": {
      const rule = "sc-v1",
        missing = process.argv[3];
      assert.equal(book.frames.keys().next().value, 129);
      interval(1, rule, missing);
      keep("intervalOnly");
      book.undo();
      assert.deepEqual(plays(), report.auto.plays);
      book.edit("gap", { checked: true });
      keep("openingOnly");
      interval(1, rule, missing);
      keep("both");
      const changes = book.entries.filter(
        (x) => x.frame < 296 && x.type === "play",
      );
      assert.ok(changes.length);
      book.edit(changes.at(-1).key, { ignored: true });
      assert.equal(
        book.decision(book.plays().at(-1).key, rule, missing).record
          .reviewedGaps.length,
        0,
      );
      book.undo();
      break;
    }
    case "2820014":
      book.edit("question-103", {
        seat: 3,
        codes: ["W2"],
        accepted: true,
        ignored: false,
      });
      book.edit("set-3-282", {
        seat: 0,
        codes: ["W2", "W3", "W4"],
        from: "play-103",
        ignored: false,
      });
      keep("correctSource");
      break;
    case "1740862":
    case "1640169":
      // This is a deliberate reviewer mistake. It must be counted separately.
      interval(book.plays().length - 1, "cs-v1", "");
      keep("intentionalWrongConfirmation");
      break;
    default:
      throw Error("unknown reviewed clip");
  }
  const after = plays(),
    applied = book.undoStack.length;
  while (book.undoStack.length) book.undo();
  assert.deepEqual(plays(), report.auto.plays);
  for (let i = 0; i < applied; i++) book.redo();
  assert.deepEqual(plays(), after);
  console.log(JSON.stringify(report));
});

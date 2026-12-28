// Post-score reviewer actions on two opened virtual recordings.
// They do not enter either automatic study.
const Book = require("../vision/tiles/web/continuity_recheck.js");
const assert = require("node:assert/strict");
const book = new Book();
const seq = require("node:readline").createInterface({ input: process.stdin });
seq.on("line", (line) => book.ingest(JSON.parse(line)));
const decisions = () =>
  book.plays().map((p) => {
    const candidates = {};
    for (const missing of ["", "W", "B", "T"]) {
      const d = book.decision(p.key, missing ? "sc-v1" : "cs-v1", missing);
      candidates[missing] = {
        frame: d.at?.frame,
        blocked: d.blocked,
        view: d.view,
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
seq.on("close", () => {
  const before = decisions();
  if (process.argv[2] === "2770338") {
    // Recording starts with an uninterrupted deal. The tracking segment
    // changed during the exchange, before any discard.
    assert.equal(book.frames.keys().next().value, 129);
    book.edit("gap", { checked: true });
  } else if (process.argv[2] === "2820014") {
    // Seat confirmed from the discard at 261 and chow at 282.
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
  } else throw Error("unknown reviewed recording");
  const after = decisions(),
    edits = Object.fromEntries(book.edits);
  while (book.undoStack.length) book.undo();
  assert.deepEqual(decisions(), before);
  while (book.redoStack.length) book.redo();
  assert.deepEqual(decisions(), after);
  console.log(JSON.stringify({ before, after, edits }));
});

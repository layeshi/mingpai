"use strict";
// Post-score fixture playback only. No answer key is passed to the ranker.
// Skip any question without a pre-recorded, explicit reviewer action.
const Book = require("./web/desktop_resume.js");
const { rankReviews } = require("./web/review_priority.js");
const { snapshot, recordsAt } = require("./public_stream.cjs");
const assert = require("node:assert/strict");
function apply(book, target, rule, lack, fixtures) {
  const op =
    fixtures[target.key] ??
    fixtures["interval/" + target.start + "/" + target.frame];
  if (!op) return false;
  const q = book.decision(target.play, rule, lack).record;
  const item = q.items.find((x) => x.key === target.key && x.pending);
  if (op.opening != null) {
    assert.equal(target.type, "gap");
    assert.equal(op.opening, target.frame);
    book.confirmOpening(target.frame, book.last.segment);
  } else if (op.interval) {
    assert.equal(target.type, "interval");
    book.confirmInterval(target.play, rule, lack, target.start, target.frame);
  } else if (op.seat != null) {
    assert.equal(item.basis, "seat_pending");
    assert.deepEqual(item.codes, [op.code]);
    book.edit(item.key, {
      seat: op.seat,
      codes: item.codes,
      accepted: true,
      ignored: false,
    });
  } else {
    assert.equal(item.type, "set");
    assert.deepEqual(item.codes, op.codes);
    if (
      !q.items.some(
        (x) =>
          x.type === "play" &&
          x.key === op.from &&
          !x.taken &&
          !x.pending &&
          !x.ignored &&
          !x.resolved,
      )
    )
      return false;
    book.edit(item.key, {
      seat: item.seat,
      codes: item.codes,
      from: op.from,
      ignored: false,
    });
  }
  return true;
}

async function run() {
  const book = new Book(),
    records = [];
  const [rule, lack, config] = process.argv.slice(2);
  const input = require("node:readline").createInterface({
    input: process.stdin,
  });
  for await (const line of input) {
    book.ingest(JSON.parse(line));
    records.push(recordsAt(book, book.current));
  }
  book.rule = rule;
  const plays = () => book.plays().map((p) => snapshot(book, p));
  const output = { auto: { plays: plays(), records } },
    fixtures = JSON.parse(config);
  for (const mode of ["time", "impact"]) {
    const attempts = [],
      skip = new Set();
    for (let i = 1; i <= 2; i++) {
      const target = rankReviews(book, rule, lack, mode).find(
        (x) => !skip.has(x.key),
      );
      if (target) {
        const accepted = apply(book, target, rule, lack, fixtures);
        attempts.push({
          key: target.key,
          affected: target.keys.length,
          accepted,
        });
        skip.add(target.key);
      }
      output[mode + i] = {
        plays: plays(),
        attempts: attempts.slice(),
        edits: book.edits.size,
        records: book.edits.size
          ? records.map((r) =>
              book.frames.has(r.frame)
                ? recordsAt(book, book.frames.get(r.frame), false)
                : r,
            )
          : records,
      };
    }
    while (book.undoStack.length) book.undo();
    assert.deepEqual(plays(), output.auto.plays);
  }
  process.stdout.write(JSON.stringify(output));
}
run().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

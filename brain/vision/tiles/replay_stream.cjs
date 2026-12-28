// Pipe observations only. No access to a recording path or a table record.
const Practice = require("./web/practice.js");
const Replay = require("./web/replay.js");
const input = require("node:readline").createInterface({
  input: process.stdin,
});
const old = new Practice(),
  book = new Replay();

function snapshot(b) {
  const { rivers, melds, blocked } = b.replay();
  return {
    rivers,
    melds: melds.map((groups) => groups.map((g) => g.codes)),
    blocked,
  };
}
input.on("line", (line) => {
  const { previous, current } = JSON.parse(line);
  old.ingest(previous);
  book.ingest(current);
  console.log(
    JSON.stringify({
      frame: current.frame,
      v17: snapshot(old),
      v18: snapshot(book),
    }),
  );
});
input.on("close", () => {
  const results = book.plays().map((p) => {
    const candidates = {};
    // The scorer later selects the rule and the already declared lack.
    for (const missing of ["", "W", "B", "T"]) {
      const d = book.decision(p.key, missing ? "sc-v1" : "cs-v1", missing);
      candidates[missing] = {
        blocked: d.blocked,
        frame: d.at?.frame,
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
  console.log(JSON.stringify(results));
});

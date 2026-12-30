"use strict";
const readline = require("node:readline");
const Book = require("./web/v23_book.js");
const {snapshot, recordsAt} = require("./public_stream.cjs");

// Publish once per (segment, key). Retain all four decisions, even after a reset.
async function run(source, trace = false) {
  const book = new Book(), first = new Map(), records = [], proofs = [], turnovers = [];
  let previous;
  for await (const line of readline.createInterface({input: source})) {
    const row = JSON.parse(line), f = row.frame;
    if (previous && (f !== previous.frame+1 || row.t_ms <= previous.t_ms)) throw Error("非连续输入");
    previous = row;
    book.ingest(row);
    const issued = [];
    for (const p of book.plays()) {
      const k = book.last.segment + "/" + p.key;
      if (first.has(k) || p.revision_id) continue;
      const play = snapshot(book,p);
      first.set(k,play);
      issued.push(play);
    }
    const rec = recordsAt(book,book.current);
    records.push(rec);
    for (const e of book.reveals)
      if (e.frame === f && e.basis === "row_turnover")
        turnovers.push({seat:e.seat,source:e.origin.seat,code:e.origin.codes[0],start:e.start,frame:f});
    for (const p of book.receipts.values()) if (p.frame === f) proofs.push(p);
    if (!trace) continue;
    const alt = book.candidate(f), at = alt ?? book.current, gates = {};
    for (const rule of ["cs-v1","sc-v1"]) {
      const q = book.replay(at,false,rule);
      for (const m of rule === "cs-v1" ? [""] : ["W","B","T"])
        gates[m] = book.gates(at,rule,m,q);
    }
    const receipts = [...book.revisions.values()].filter(r => r.kind !== "hand_candidate" &&
      (r.applied_frame === f || r.invalidated_frame === f)).map(r => structuredClone(r));
    Object.assign(rec,{issued,gates,receipts,hand:at.hand.map(t=>t.code),candidate:!!alt});
  }
  if (book.activity.edits) throw Error("人工修改进入自动评测");
  const changed = book.plays().map(p=>snapshot(book,p)).filter(p=>
    Object.entries(p.candidates).some(([m,c])=>{
      const old = first.get(p.segment+"/"+p.key)?.candidates[m];
      return (old?.view || c.view) && (old?.frame !== c.frame || JSON.stringify(old?.view) !== JSON.stringify(c.view));
    })).map(p=>p.frame);
  return {plays:[...first.values()],changed,records,proofs,turnovers,origins:book.origins,landings:[...book.landed]};
}
if (require.main === module) run(process.stdin,process.argv[2]==="--trial").then(r=>console.log(JSON.stringify(r)));
module.exports = {run};

// Development regression only. All three entry points receive identical bytes.
async function zero(sealed) {
  const assert = require("node:assert/strict");
  const fs = require("node:fs"), path = require("node:path");
  const {Readable} = require("node:stream"), {gunzipSync} = require("node:zlib");
  const clips = fs.readdirSync(sealed).filter(k=>/^[a-f0-9]{16}$/.test(k)).sort();
  assert.equal(clips.length,20);
  const result = {};
  for (const variant of ["candidate","control","secondary"]) {
    let frames = 0;
    for (const clip of clips) {
      const input = gunzipSync(fs.readFileSync(path.join(sealed,clip,variant+".tracks.gz")));
      const stream = () => Readable.from([input]);
      const core = await run(stream());
      for (const entry of ["./public_stream.cjs","./event_stream.cjs"])
        assert.deepEqual(core,(await require(entry).run(stream())).source,variant+"/"+clip);
      frames += core.records.length;
    }
    assert.equal(frames,12034);
    result[variant] = {clips:clips.length,frames};
  }
  return {...result,streams:3*clips.length,mismatches:0};
}
module.exports.zero = zero;

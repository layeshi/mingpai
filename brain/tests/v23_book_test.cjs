"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {Readable} = require("node:stream");
const Book = require("../vision/tiles/web/v23_book.js");
const core = require("../vision/tiles/v23_stream.cjs");
const frozen = require("../vision/tiles/event_stream.cjs");

function row(frame, play, revisions = []) {
  return {frame, segment:1, t_ms:frame*200, changes:play?[{kind:"discard",...play}]:[],
    memory:{turn:{state:"observing"},items:[],packs:[],updates:[]}, tiles:[], revisions};
}
const drop = (id,seat,code) => ({id,seat,code});
const end = (t,frame) => ({seat:t.seat,code:t.code,key:"play-"+t.id,frame});
const rev = (kind,e,f,payload) => ({revision_id:kind+"/"+f,kind,segment:1,target_key:e.key,
  occurred_frame:e.frame,evidence_frame:f,payload,basis:{verified:true},invalidated_by:[]});
const a = drop(21,2,"W3"), b = drop(38,3,"W4");
const query = (book,f=book.last.frame,rule="sc-v1") => book.replay(book.frames.get(f),false,rule);

test("只关闭第一张落牌对应的段首缺口，未到证、错键、未核实、编辑与切段均拒绝",()=>{
  const first = end(a,2), msg = rev("opening_verified",first,4,{first,segment_start:1});
  for (const variant of ["good","unverified","wrong","segment","not_first"]) {
    const book = new Book(), proof = structuredClone(msg);
    if (variant==="unverified") proof.basis.verified = 1;
    if (variant==="wrong") proof.payload.first.code = "T8";
    if (variant==="segment") proof.segment = 2;
    book.ingest(row(1,variant==="not_first"?b:null));
    book.ingest(row(2,a,[proof]));
    book.ingest(row(3));
    book.ingest(row(4,null,[proof]));
    assert.equal(query(book,3).pending,1);
    assert.equal(query(book).pending,variant==="good"?0:1);
    if (variant!=="good") continue;
    assert.ok(query(book).differences.length);
    book.ingest(row(5,drop(77,1,"W8")));
    assert.ok(query(book).gaps.some(g=>g.reason.includes("顺序")));
    book.edit(first.key,{ignored:true});
    book.undo();
    assert.equal(query(book).pending,1);
    assert.equal(query(book,4).pending,0);
    book.ingest({...row(6),segment:2,reset:true});
    assert.equal(book.revisions.size,0);
    assert.equal(query(book).pending,1);
  }
});

test("区间出证后另一长间隔、同端点顺序缺口和独立疑点仍在",()=>{
  const book = new Book(), other = drop(77,1,"W9");
  const proof = rev("gap_continuity_resolved",end(other,27),57,
    {start:0,end:27,play_a:end(a,0),play_b:end(other,27)});
  for (let f=0;f<=57;f++) {
    const r = row(f,({0:a,27:other,54:b})[f],f===57?[proof]:[]);
    if (f===5) r.memory.updates.push({kind:"face_dispute",pack:5});
    book.ingest(r);
  }
  const long = q=>q.gaps.filter(g=>g.reason.includes("间隔较长")).map(g=>g.frame);
  assert.deepEqual(long(query(book,56)),[27,54]);
  assert.deepEqual(long(query(book)),[54]);
  assert.ok(query(book).gaps.some(g=>g.frame===27 && g.reason.includes("顺序")));
  assert.equal(query(book).pending,1);
  book.ingest(row(58,null,[rev("revoke",end(a,0),58,{})]));
  assert.deepEqual(long(query(book)),[27,54]);
});

function upgrade(origin, verified=true) {
  const book = new Book(), src = {...end(a,0),id:a.id};
  const pack = {pack:2,seat:1,codes:Array(3).fill(a.code),ids:[10,11,12]};
  book.ingest(row(0,a));
  book.ingest(row(1));
  const first = {key:"set-2-2",frame:2};
  const claim = rev("claim_origin_resolved",first,2,{...pack,source:src,action:1});
  claim.invalidated_by = [src.key];
  const set = row(2,null,[claim]);
  set.memory.packs.push(pack);
  set.memory.updates.push({...pack,kind:"pack_confirmed"});
  book.ingest(set);
  book.ingest(row(3,drop(52,1,"B4")));
  const pending = row(4);
  pending.memory.updates.push({kind:"kong_pending",pack:2,seat:1},{kind:"kong_pending",pack:9,seat:3});
  book.ingest(pending);
  const up = {key:"set-2-5",frame:5};
  const msg = rev("upgrade_origin_inherited",up,5,
    {pack:2,seat:1,code:a.code,prior:first.key,origin,action:4});
  msg.basis.verified = verified;
  const last = row(5,null,[msg,structuredClone(msg)]);
  last.memory.updates.push({...pack,codes:Array(4).fill(a.code),ids:[31,32,33,34],kind:"pack_upgraded"});
  book.ingest(last);
  return book;
}

test("补杠换号仍只有一条来源，撤回原碰不继承，其他杠待确认保留",()=>{
  const book = upgrade("play-21");
  const q = query(book);
  assert.equal(query(book,4).counts.W3,3);
  assert.equal(q.counts.W3,4);
  assert.equal(q.items.find(x=>x.type==="change").inheritedFrom,"set-2-2");
  assert.deepEqual(q.rivers[2],[]);
  assert.equal(q.melds[1].length,1);
  assert.equal(q.melds[1][0].from,"play-21");
  assert.deepEqual(q.items.filter(x=>x.pending).map(x=>x.key),["kong_pending-9-"]);
  book.ingest(row(6,null,[rev("revoke",{key:"set-2-2",frame:2},6,{})]));
  assert.deepEqual(query(book).rivers[2],["W3"]);
  assert.ok(query(book).pending);
  assert.equal(query(book,5).counts.W3,4);
  for (const bad of [upgrade("play-52"),upgrade("play-21",false)])
    assert.equal(query(bad).items.find(x=>x.type==="change").inheritedFrom,undefined);
});

test("四川自摸到下一张落牌生效，保留原河牌、长沙分支及无关待核对",()=>{
  const book = new Book(), next = drop(44,0,"T2");
  book.ingest(row(0,a));
  book.ingest(row(1));
  const at = row(2);
  at.memory.updates.push({kind:"face_dispute",pack:6});
  book.ingest(at);
  const reveal = {key:"exit-3-2",seat:3,frame:2,start:1,ms:400,kind:"unknown"};
  book.reveals.push(reveal);
  const msg = rev("self_hu_exit_resolved",reveal,4,
    {rule:"sc-v1",seat:3,prior:"play-21",following:"play-44"});
  book.ingest(row(3));
  book.ingest(row(4,next,[msg]));
  assert.equal(query(book,3).invalidOrder,true);
  assert.deepEqual(query(book).activeSeats,[0,1,2]);
  assert.deepEqual(query(book,4,"cs-v1").activeSeats,[0,1,2,3]);
  assert.deepEqual(query(book).gaps,[]);
  assert.deepEqual(query(book).rivers[2],["W3"]);
  assert.equal(query(book).pending,1);
  book.ingest(row(5,null,[rev("conflict",reveal,5,{})]));
  assert.deepEqual(query(book).activeSeats,[0,1,2,3]);
  assert.deepEqual(query(book,4).activeSeats,[0,1,2]);
});

test("无修订流保持原始字段与首次发布",async()=>{
  const stream = ()=>Readable.from([row(0,a),row(1,b),row(2,drop(99,0,"B4"))]
    .map(t=>JSON.stringify(t)+"\n"));
  assert.deepEqual(await core.run(stream()),(await frozen.run(stream())).source);
});

test("离场整排复核仅作用于本帧的同号疑点，拒绝清除其他未决座位",()=>{
  const book = new Book();
  book.ingest(row(0,a));
  book.ingest(row(1));
  book.ingest(row(2));
  book.reveals.push({key:"exit",kind:"hu",from:"play-21",frame:2,start:1,ms:400,seat:3});
  const pending = row(3);
  pending.tiles = [23,29].map(id=>({id,seat_pending:true,code:"W8",zone:"river",seat:null}));
  book.ingest(pending);
  const now = row(4);
  now.visual_confirmation = {verified:true,segment:1,frame:4,
    exposed:[{key:"question-23",id:23,frame:3,seat:3,exit:"exit",rechecked:4}]};
  book.ingest(now);
  book.ingest(row(5));
  const keys = (f,rule)=>query(book,f,rule).items.filter(e=>e.pending).map(e=>e.key);
  assert.deepEqual(keys(3),["question-23","question-29"]);
  assert.deepEqual(keys(4),["question-29"]);
  assert.deepEqual(keys(4,"cs-v1"),keys(3));
  assert.deepEqual(keys(5),keys(3));
});

test("过期记忆的原位保留仅复核指定轨迹，不增加牌谱数量或改写原始画面",()=>{
  const book = new Book();
  book.ingest(row(0,a));
  for (let i=1;i<5;i++) {
    const r = row(i);
    r.visual_confirmation = {verified:i!==2,frame:i,segment:1,
      retained:{...end(a,0),id:i===3?99:a.id}};
    book.ingest(r);
  }
  assert.deepEqual([0,1,2,3,4].map(i=>query(book,i).differences.length),[1,0,1,1,0]);
  for (const f of book.frames.values()) {
    assert.deepEqual(f.publicTiles,[]);
    assert.deepEqual(query(book,f.frame).rivers[2],["W3"]);
  }
});

test("整排补组只从证据帧起使用一次明确来源，失去同名余牌观测时撤销",()=>{
  for (const n of [3,4]) {
    const book = new Book(), key = "strip-play-21";
    book.ingest(row(0,a));
    book.ingest(row(1));
    book.ingest(row(2));
    const r = rev("claim_origin_resolved",{key,frame:2},3,
      {source:{...end(a,0),id:21,short:false},seat:3,codes:Array(n).fill("W3"),
       action:1,pack:key,supplement:[21,22,23,24].slice(0,n),rules:["cs-v1","sc-v1"]});
    Object.assign(r.basis,{model:"strip_v23",layout:n===3?"triple_3":"quad_4"});
    r.invalidated_by = ["play-21"];
    book.ingest(row(3,null,[r,r]));
    assert.deepEqual(query(book,2).rivers[2],["W3"]);
    assert.deepEqual(query(book).rivers[2],[]);
    assert.equal(query(book).melds[3].length,1);
    assert.equal(query(book).melds[3][0].codes.length,n);
    book.ingest(row(4,null,[rev("revoke",{key,frame:2},4,{revision_id:r.revision_id})]));
    assert.deepEqual(query(book).rivers[2],["W3"]);
    assert.deepEqual(query(book,3).rivers[2],[]);
  }
});

test("已有原生组、重复槽位、残排与错来源均不能补组",()=>{
  for (const mode of ["native","repeat","partial","source"]) {
    const book = new Book(), key = "strip-play-21";
    book.ingest(row(0,a));
    book.ingest(row(1));
    const at = row(2);
    if (mode==="native") {
      const pack = {pack:1,seat:3,codes:["B1","B1","B1"],ids:[11,12,13]};
      at.memory.packs.push(pack);
      at.memory.updates.push({...pack,kind:"pack_confirmed"});
    }
    book.ingest(at);
    const r = rev("claim_origin_resolved",{key,frame:2},3,
      {source:{...end(a,0),id:mode==="source"?10:21},seat:3,codes:["W3","W3","W3"],
       action:1,pack:key,supplement:mode==="repeat"?[21,21,23]:[21,22,23]});
    Object.assign(r.basis,{model:"strip_v23",layout:mode==="partial"?"partial_1_2":"triple_3"});
    book.ingest(row(3,null,[r]));
    assert.equal(book.revisions.get(r.revision_id).applied_frame,undefined);
    assert.deepEqual(query(book).rivers[2],["W3"]);
  }
});

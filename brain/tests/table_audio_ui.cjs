// Run against a disposable arena --store. Observe actual Web Audio playback,
// including the offsets in each locally decoded voice pack.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const root = process.argv[2] || "http://127.0.0.1:8768";

async function run(browser) {
  const p = await browser.newPage({ reducedMotion: "reduce" });
  const errors = [],
    requests = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("request", (req) => {
    const url = new URL(req.url());
    if (url.origin !== new URL(root).origin) errors.push(url.origin);
    if (url.pathname.startsWith("/voices/")) requests.push(url.pathname);
  });
  await p.addInitScript(() => {
    window.spoken = [];
    const proto = AudioBufferSourceNode.prototype;
    const start = proto.start,
      stop = proto.stop;
    proto.start = function (when, offset, duration) {
      const item = {
        slot: Math.floor(offset),
        duration,
        rate: this.playbackRate.value,
        stopped: false,
      };
      this.call = item;
      window.spoken.push(item);
      return start.call(this, when, offset, duration);
    };
    proto.stop = function (...args) {
      if (this.call) this.call.stopped = true;
      return stop.apply(this, args);
    };
  });
  p.setDefaultTimeout(6000);
  await p.goto(root);
  await p.waitForSelector("#plane .hand .tile");
  const read = () => p.evaluate(() => window.spoken);
  const waitForCalls = (n) => p.waitForFunction((n) => window.spoken.length >= n, n);
  const voice = (v) => p.selectOption("#voice", v);
  assert.equal(await p.inputValue("#voice"), "");
  assert.deepEqual(requests, []);
  const slots = await p.evaluate(async () => {
    const { voiceSlot } = await import("/table-audio.js");
    const slot = (a, seat = 0, info) => voiceSlot([[seat, a, "private", 42]], info);
    const tiles = [..."WBT"].flatMap((s) => Array.from({ length: 9 }, (_, i) => "PLAY " + s + (i + 1)));
    const actions = [...tiles, "PENG T2", "GANG W3", "HU W1", "SELF"];
    return [
      ...actions.map((a) => slot(a)),
      ...actions.map((a) => slot(a, 1)),
      ...[
        "DEAL",
        "SWAP T1 T2 T3",
        "LACK W",
        "SHOW",
        "CHI W5",
        "BU B2",
        "END",
        "DRAW W2",
        "DRAW",
        "OFFER B2",
        "PASS",
        "BIRD T1 T7",
        "PLAY X1",
      ].map((a) => slot(a)),
      slot("OPEN T4"),
      slot("UPGRADE W1"),
      voiceSlot([
        [-1, "BIRD W1 B1"],
        [1, "HU W7"],
      ]),
      voiceSlot([
        [2, "HU T2"],
        [3, "HU T2"],
      ]),
      slot("GANG T2", 0, { rule: "sc", claimed: 0 }),
      slot("GANG T2", 1, { rule: "sc", claimed: -1 }),
      slot("UPGRADE W3", 2, { rule: "sc" }),
      slot("PLAY W1", 0, { order: [1, 2, 3, 0] }),
      slot("PLAY W1", 0, { voices: "ffff" }),
      slot("PLAY W1", 1, { voices: "mmmm" }),
    ];
  });
  const spoken = [...Array(27).keys(), 34, 35, 36, 37];
  assert.deepEqual(slots, [
    ...spoken,
    ...spoken.map((i) => i + 40),
    ...Array(13).fill(-1),
    35,
    35,
    76,
    36,
    38,
    79,
    38,
    40,
    40,
    0,
  ]);
  const cast = (v) => p.selectOption("#voiceCast", v);
  const samples = async (fn, expected) => {
    const count = (await read()).length;
    await fn();
    await waitForCalls(count + 1);
    const sample = (await read()).at(-1);
    assert.equal(sample.slot, expected);
    assert.equal(sample.rate, 1);
    assert.ok(sample.duration > 0.25 && sample.duration < 1);
  };
  assert.equal(await p.isVisible("#voiceCast"), false);
  for (const lang of ["zh", "cs", "sc"]) {
    await samples(() => voice(lang), 2);
    assert.equal(await p.locator("#players .speaker:visible").count(), 4);
    await samples(() => cast("f"), 42);
    assert.equal(await p.locator("#players .speaker:visible").count(), 0);
    await samples(() => cast("m"), 2);
    await samples(() => cast("seats"), 2);
  }
  assert.deepEqual(requests, ["/voices/zh.mp3", "/voices/cs.mp3", "/voices/sc.mp3"]);
  await p.click("#sound");
  assert.ok((await read()).at(-1).stopped);
  assert.equal(await p.inputValue("#voice"), "");
  await samples(() => p.click("#sound"), 2);
  assert.equal(await p.inputValue("#voice"), "sc");
  const beforeFx = (await read()).length;
  await voice("fx");
  assert.equal((await read()).length, beforeFx);
  assert.equal(await p.isVisible("#voiceCast"), false);
  await samples(() => voice("cs"), 2);
  await samples(() => p.selectOption('[aria-label="东家报牌声音"]', "f"), 42);
  assert.equal(requests.length, 3);
  const previews = (await read()).length;
  await p.click("#more summary");
  await p.fill("#seed", "42");
  await p.click("#start");
  await p.waitForSelector("#gameTitle");
  await p.click("#play");
  assert.equal((await read()).length, previews, "开局缺录音时不读其他语音");
  const step = async () => {
    const before = await p.innerText("#position");
    await p.click("#step");
    await p.waitForFunction((t) => document.getElementById("position").innerText !== t, before);
  };
  await p.selectOption("#view", "1");
  await step();
  assert.equal((await read()).length, previews, "摸牌不报牌名");
  await step();
  const tile = Number(await p.locator(".river .latest").getAttribute("data-t"));
  assert.ok(tile >= 0 && tile < 27);
  assert.equal((await read()).at(-1).slot, 40 + tile);
  await p.click("#prev");
  assert.ok((await read()).at(-1).stopped);
  assert.equal((await read()).length, previews + 1);
  await step();
  assert.equal((await read()).length, previews + 2);
  assert.equal((await read()).at(-1).slot, 40 + tile);
  await p.click("#prev");
  await voice("");
  await step();
  assert.equal((await read()).length, previews + 2, "静音回看");
  await p.reload();
  await p.waitForSelector("#gameTitle");
  assert.equal(await p.inputValue("#voice"), "");
  await p.click("#sound");
  assert.equal(await p.inputValue("#voice"), "cs");
  assert.deepEqual(await read(), []);
  await p.click("#new");
  assert.equal(await p.inputValue('[aria-label="东家报牌声音"]'), "f");
  await p.route("**/voices/sc.mp3", (route) => route.fulfill({ status: 404 }));
  await voice("sc");
  await p.waitForSelector("#error");
  assert.equal(await p.inputValue("#voice"), "fx");
  assert.equal(await p.isVisible("#voiceCast"), false);
  await p.unroute("**/voices/sc.mp3");
  await samples(() => voice("sc"), 42);
  await p.waitForFunction(() => localStorage.getItem("mingju.table.voice") === "sc");
  assert.deepEqual(errors, []);
  console.log("六套本地语音、41 类事件、分席与轮座、暗牌、音效、静音、单步、回看和加载失败恢复通过");
}
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    await run(browser);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

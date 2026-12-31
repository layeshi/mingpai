// Real loopback service, Chrome, 5 Hz playback and optionally V24 from pixels.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const root = process.argv[2] || "http://127.0.0.1:8826/";
const dir = process.argv[3];
async function run(browser) {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  page.setDefaultTimeout(5500);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("response", (r) => {
    if (r.status() >= 400) errors.push([r.status(), r.url()]);
  });
  const snap = async (key) => {
    if (dir) await page.screenshot({ path: path.join(dir, key + ".png"), fullPage: true });
  };
  const waitFrame = (i) =>
    page.waitForFunction((i) => document.querySelector("#frame").innerText === "第 " + i + " 帧", i);
  const click = (id) => page.locator("#" + id).click();
  const len = (sel) => page.locator(sel).count();
  const frame = () => page.innerText("#frame");
  await page.goto(root);
  if (process.env.LIVE_TEST === "showcase") {
    page.setDefaultTimeout(15000);
    await waitFrame(551);
    const library = await (await page.request.get(root + "api/library")).json();
    assert.equal(library.app, "mingju-companion-v1.3");
    assert.deepEqual(library.clips.map(c => c.key), ["concealed","claimed","upgrade","repeat","natural"]);
    assert.ok(library.clips.every(c => c.live && c.replay));
    assert.match(await page.innerText("#hud"), /可补张.*四条/);
    await snap("supplement");
    await click("help");
    assert.match(await page.innerText("#guide"), /补记/);
    await click("close");
    for (const [key, initial, cue] of [
      ["claimed", 1182, /杠.*七万/],
      ["upgrade", 652, /低头看牌/],
      ["repeat", 296, /低头看牌/],
      ["natural", 132, /打.*二万/],
    ]) {
      await page.selectOption("#clip", key);
      await waitFrame(initial);
      assert.match(await page.innerText("#hud"), cue);
      await snap(key);
    }
    await click("live");
    await page.waitForFunction(() => document.querySelector("#modeTag").innerText === "实时识别");
    await page.waitForFunction(() => Number(document.querySelector("#progress").value) >= 3);
    await click("play");
    await click("replay");
    await waitFrame(132);
    assert.deepEqual(errors, []);
    console.log("v1.3 replays and live switch passed");
    return;
  }
  await waitFrame(214);
  if (process.env.LIVE_TEST === "timings") {
    const clip = process.env.CLIP || "table";
    const library = await (await page.request.get(root + "api/library")).json();
    const item = library.clips.find((entry) => entry.key === clip);
    assert.ok(item?.live, "requested live clip unavailable");
    if (item.replay) {
      await page.selectOption("#clip", clip);
      await page.waitForSelector("#picture:not([hidden])");
    } else {
      // New development recordings are never exposed as cached replays.
      await click("live");
      await page.waitForSelector("#picture:not([hidden])");
      await click("play");
    }
    const frames = [];
    await page.exposeFunction("recordFrame", (f) => frames.push(f));
    await page.evaluate(() => {
      const frame = document.querySelector("#frame");
      new MutationObserver(() => {
        if (!frame.innerText) return;
        window.recordFrame({
          i: Number(document.querySelector("#progress").value),
          at: Math.round(performance.timeOrigin + performance.now()),
          ms: parseInt(document.querySelector("#latency").innerText.match(/\d+/)[0]),
          lens: !document.querySelector("#hud").hidden,
        });
      }).observe(frame, { childList: true });
    });
    if (item.replay) await click("live");
    else await page.selectOption("#clip", clip);
    await page.waitForSelector("#picture:not([hidden])");
    const count = Number(await page.getAttribute("#progress", "max")) + 1;
    await page.waitForFunction(() => document.querySelector("#modeTag").innerText === "识别结束", null,
      { timeout: count * 600 });
    const download = page.waitForEvent("download");
    await click("timings");
    const file = await (await download).path();
    const data = JSON.parse(await require("node:fs/promises").readFile(file, "utf8"));
    assert.deepEqual(errors, []);
    assert.equal(data.clip, clip);
    assert.equal(data.backend, library.backend);
    assert.equal(data.app, library.app);
    assert.deepEqual(frames.map((f) => f.i), Array.from({ length: count }, (_, i) => i));
    assert.equal(data.cues.length, await len("#log .key"));
    for (const cue of data.cues) {
      assert.ok(Number.isFinite(cue.generatedAt));
      assert.equal(frames[cue.start].lens, !!cue.displayedAt);
      assert.ok(cue.droppedAt || (cue.displayedAt && cue.withdrawnAt));
    }
    const repairs = await page.locator("#log .correct").filter({ hasText: "补记" }).allInnerTexts();
    if (repairs.length) {
      await click("only");
      assert.equal(await len("#log .correct"), 0);
      assert.equal(await len("#log .key"), data.cues.length);
    }
    console.log(JSON.stringify({ ...data, frames, repairs }));
    return;
  }
  assert.equal(await len("#hand .tile"), 11);
  assert.equal(await page.getAttribute("#hand .chosen", "aria-label"), "九筒");
  assert.equal(await len("#seats .seat"), 4);
  assert.equal(await len(".seat .pack"), 1);
  await snap("open");
  await click("lens");
  assert.equal(await page.isVisible("#hud"), false);
  await click("lens");
  await click("prev");
  await waitFrame(198);
  assert.match(await page.innerText("#hud"), /可吃/);
  await click("next");
  await waitFrame(214);
  await click("step");
  await waitFrame(215);
  await click("only");
  assert.equal(await len("#log button"), 3);
  await page.locator("#log button").last().click();
  await waitFrame(134);
  await page.selectOption("#speed", "2");
  await click("hold");
  await click("play");
  await page.waitForSelector("#hud[hidden]", { state: "attached" });
  await page.waitForFunction(() => document.querySelector("#frame").innerText === "第 198 帧", null, {
    timeout: 12000,
  });
  assert.equal(await page.getAttribute("#play", "aria-label"), "播放");
  await click("next");
  await waitFrame(214);
  await click("next");
  await waitFrame(247);
  assert.match(await page.innerText("#hud"), /可碰/);
  await click("only");
  await click("help");
  assert.ok(await page.isVisible("#guide"));
  await click("close");
  await page.selectOption("#clip", "cover");
  await waitFrame(174);
  assert.match(await page.innerText("#hud"), /请低头看牌/);
  await snap("cover");
  await click("next");
  await waitFrame(263);
  assert.match(await page.innerText("#log"), /修正/);
  await page.selectOption("#clip", "response");
  await waitFrame(176);
  await page.locator("#progress").evaluate((el) => {
    el.value = 384;
    el.dispatchEvent(new Event("input"));
  });
  await waitFrame(385);
  assert.match(await page.innerText("#hud"), /胡/);
  await snap("multiple");
  await page.selectOption("#clip", "motion");
  await waitFrame(134);
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(
    await page.evaluate(
      () =>
        document.body.scrollWidth <= innerWidth &&
        document.querySelector("#hand").scrollWidth <= document.querySelector("#hand").clientWidth + 1,
    ),
  );
  await snap("mobile");
  if (process.env.LIVE_TEST) {
    await page.setViewportSize({ width: 1366, height: 768 });
    await page.selectOption("#clip", "table");
    await waitFrame(214);
    await click("live");
    await page.waitForFunction(
      () =>
        +document.querySelector("#progress").value >= 4 &&
        document.querySelector("#modeTag").innerText === "实时识别",
    );
    await click("play");
    const paused = await frame();
    await page.waitForTimeout(650);
    assert.equal(await frame(), paused);
    await click("step");
    await page.waitForFunction((last) => document.querySelector("#frame").innerText !== last, paused);
    await click("play");
    await page.waitForFunction(
      () =>
        document.querySelector("#hud").innerText.includes("九万") && !document.querySelector("#hud").hidden,
      null,
      { timeout: 55000 },
    );
    await waitFrame(134);
    await snap("live");
    assert.equal(await page.getAttribute("#play", "aria-label"), "播放");
    await click("hold");
    await click("play");
    await page.waitForFunction(() => +document.querySelector("#progress").value >= 142);
    assert.ok(!(await page.isVisible("#hud")));
    if (process.env.LIVE_TEST === "full") {
      await page.waitForFunction(() => document.querySelector("#modeTag").innerText === "识别结束", null, {
        timeout: 115000,
      });
      await waitFrame(409);
      await click("only");
      assert.equal(await len("#log .key"), 7);
      await snap("finished");
      await click("prev");
      await waitFrame(371);
      assert.match(await page.innerText("#hud"), /胡/);
    }
    await click("replay");
    await waitFrame(214);
  }
  assert.deepEqual(errors, []);
  console.log("viewer checks passed");
}
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    await run(browser);
  } finally {
    await browser.close();
  }
})();

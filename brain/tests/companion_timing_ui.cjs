// Inject transport delays only. The original replay images and viewer run in Chrome.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");

async function run(browser, url) {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url);
  await page.waitForSelector("#hud");
  const rows = (await (await page.request.get(url + "api/replay/table")).json()).rows;
  const play = rows.find((r) => r.tip?.kind === "play");
  const call = rows.find((r) => r.tip?.kind === "call");
  const jpg = (await (await page.request.get(url + "api/replay/table/0.jpg")).body()).toString("base64");
  const sequence = [play, rows[0], call, rows[0]];
  let unblock;
  const stalled = new Promise((resolve) => { unblock = resolve; });
  await page.route("**/api/start/table", (route) =>
    route.fulfill({ json: { session: "test", count: sequence.length } }),
  );
  await page.route("**/api/live/test/*", async (route) => {
    const i = Number(route.request().url().split("/").pop());
    const row = { ...sequence[i], i, generatedAt: Date.now() };
    if (row.tip) row.tip = { ...row.tip, start: i };
    if (i === 1) await stalled;
    if (i === 2) await new Promise((resolve) => setTimeout(resolve, 600));
    await route.fulfill({ json: { row, jpg } });
  });
  await page.click("#live");
  await page.waitForFunction(() => document.querySelector("#frame").innerText === "第 1 帧");
  assert.ok(await page.isVisible("#hand .chosen"));
  await page.waitForSelector("#hud", { state: "hidden", timeout: 2500 });
  assert.equal(await page.locator("#hand .chosen").count(), 0);
  await page.click("#lens");
  await page.click("#lens");
  assert.equal(await page.isVisible("#hud"), false);
  await page.click("#hold");
  unblock();
  await page.waitForFunction(() => document.querySelector("#modeTag").innerText === "识别结束", null,
    { timeout: 3000 });
  const download = page.waitForEvent("download");
  await page.click("#timings");
  const data = JSON.parse(await fs.readFile(await (await download).path(), "utf8"));
  assert.equal(data.cues.length, 2);
  const [shown, late] = data.cues;
  assert.ok(shown.displayedAt >= shown.receivedAt);
  assert.equal(shown.reason, "expired");
  assert.ok(shown.withdrawnAt - shown.requestedAt >= 980);
  assert.ok(late.droppedAt >= late.receivedAt && !late.displayedAt);
  await page.click("#prev");
  await page.waitForSelector("#hud");
  assert.match(await page.innerText("#hud"), /可吃/);
  assert.deepEqual(errors, []);
  console.log(JSON.stringify(data, null, 2));
}

(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    await run(browser, process.argv[2]);
  } finally {
    await browser.close();
  }
})();

// Exercise live inference on a short clip. Supply archived observations only for
// testing the two opening states independently of playback speed.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
(async () => {
  const [base, video, swapVideo, swapTracks] = process.argv.slice(2);
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1220, height: 960 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    const ready = () =>
      page.locator("#status").filter({ hasText: "本机推理" }).waitFor();
    async function readLog() {
      const [d] = await Promise.all([
        page.waitForEvent("download"),
        page.click("#export"),
      ]);
      return fs
        .readFileSync(await d.path(), "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
    }
    const screenshot = async (name) => {
      if (process.env.REVIEW)
        await page.screenshot({
          path: path.join(process.env.REVIEW, name + ".jpg"),
          fullPage: true,
        });
    };
    await page.goto(base);
    await ready();
    assert.match(await page.textContent("#version"), /V09|V10|V11|V12|V13|V14|V15|V16|V17/);
    await page.setInputFiles("#file", video);
    await ready();
    await page.click("#play");
    const button = page.getByRole("button", { name: "对照画面" }).first();
    await button.waitFor({ timeout: 90000 });
    await page.click("#play");
    await page.waitForTimeout(650);
    const frames = await readLog();
    const u = frames
      .flatMap((f) => f.memory.updates)
      .find((e) => e.kind === "river_to_meld");
    assert(u);
    assert(
      frames
        .find((r) => r.frame === u.origin_frame)
        .tiles.some(
          (t) => t.id === u.id && t.zone === "river" && t.code === u.code,
        ),
    );
    const current = () => page.locator("#video").evaluate((v) => v.currentTime);
    const before = await current();
    await button.click();
    for (const id of ["sourceCrop", "arrivalCrop"]) {
      const c = page.locator("#" + id);
      await c.waitFor();
      assert(
        await c.evaluate((el) =>
          el
            .getContext("2d")
            .getImageData(0, 0, el.width, el.height)
            .data.some((x) => x > 0),
        ),
      );
    }
    assert.match(await page.textContent("#source"), /牌河.*→.*副露/);
    assert.equal(await current(), before);
    assert.deepEqual(await readLog(), frames);
    await screenshot("transfer");
    await page.setViewportSize({ width: 390, height: 844 });
    assert(
      await page.evaluate(() => document.documentElement.scrollWidth <= 390),
    );
    await page.click("#clear");
    assert(!(await page.isVisible("#updates")));
    assert(!(await page.isVisible("#arrivalCrop")));
    const swap = fs
      .readFileSync(swapTracks, "utf8")
      .trim()
      .split("\n")
      .map(JSON.parse);
    const states = ["hand_unsettled", "hand_replaced"].map((k) =>
      swap.find((f) => f.memory.updates.some((u) => u.kind === k)),
    );
    assert(states.every(Boolean));
    let i = 0;
    await page.route("**/read", (r) =>
      r.fulfill({
        json: { ...states[Math.min(i++, 1)], ms: 0, profile: "v09" },
      }),
    );
    await page.setInputFiles("#file", swapVideo);
    await page.locator("#handPending").waitFor();
    await page.click("#play");
    await page.locator("#updateList").filter({ hasText: "手牌变化" }).waitFor();
    await page.click("#play");
    assert(!(await page.isVisible("#handPending")));
    const text = await page.textContent("#updateList");
    assert.match(text, /少了.*多了/);
    assert(
      await page.evaluate(() => document.documentElement.scrollWidth <= 390),
    );
    await page.click("#clear");
    assert.equal(await page.textContent("#updateList"), "");
    if (process.argv[6] && process.argv[7]) {
      await page.unroute("**/read");
      const rows = fs
        .readFileSync(process.argv[7], "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
      const conflict = rows.find((r) => r.memory.conflict);
      assert(conflict);
      await page.route("**/read", (r) =>
        r.fulfill({ json: { ...conflict, ms: 0, profile: "v09" } }),
      );
      await page.setInputFiles("#file", process.argv[6]);
      await page.locator("#memoryWarning").waitFor();
      const labels = await page.textContent("#memoryWarning");
      assert.match(labels, /共 [5-9] 张/);
      assert.match(labels, /副露/);
      assert.match(labels, /牌河/);
      const marked = page.locator("#memoryRows button.conflict");
      assert((await marked.count()) >= 5);
      await page
        .locator("#memoryRows button.conflict:not(.past)")
        .first()
        .click();
      await page.locator("#sourceCrop").waitFor();
      assert(
        await page.evaluate(() => document.documentElement.scrollWidth <= 390),
      );
      await screenshot("conflict");
      await page.click("#clear");
      assert.equal(await marked.count(), 0);
      assert.equal(await page.textContent("#memoryWarning"), "");
      console.log("归档冲突标记、来源和清空通过", labels);
    }
    assert.deepEqual(errors, []);
    console.log("实测转移前后画面、导出和暂停通过", u, "归档换牌界面通过");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

// Real local page, archived V19 observations, no labels in the browser.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  path = require("node:path"),
  zlib = require("node:zlib");
const [url, archive, out] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 860 },
    });
    const errors = [];
    page.setDefaultTimeout(10000);
    page.on("pageerror", (e) => {
      errors.push(e.message);
      console.error(e);
    });
    await page.goto(url);
    assert.equal(await page.getAttribute("body", "data-profile"), "v21");
    async function load(batch, clip) {
      const data = zlib
        .gunzipSync(
          fs.readFileSync(path.join(archive, "sealed", clip, "v19.tracks.gz")),
        )
        .toString()
        .trim()
        .split("\n")
        .map(JSON.parse);
      await page.setInputFiles(
        "#file",
        path.join(archive, batch, clip, "video.mp4"),
      );
      await page
        .locator("#continuity")
        .filter({ hasText: "已跟踪 1 帧" })
        .waitFor();
      await page.evaluate(() => resetPractice());
      for (let i = 0; i < data.length; i += 45)
        await page.evaluate(
          (rows) => rows.forEach((r) => practice.ingest(r)),
          data.slice(i, i + 45),
        );
      await page.evaluate(() => renderPractice());
    }
    const panel = page.locator("#priorityReview");
    const click = (label) =>
      page.getByRole("button", { name: label, exact: true }).click();
    await load("rounds", "2b5b250d46d04840");
    await page.selectOption("#rule", "sc-v1");
    await page.selectOption("#lack", "W");
    assert.match(await panel.innerText(), /关联 4 手/);
    assert.match(await page.innerText("#comparisonStrategy"), /B10.*B15/);
    await page.selectOption("#reviewOrder", "time");
    await page.selectOption("#reviewOrder", "impact");
    await click("看不清，保留暂停");
    assert.match(await panel.innerText(), /已暂时跳过/);
    assert.equal(await page.evaluate(() => practice.edits.size), 0);
    await click("重新查看");
    await page
      .locator("#teaching")
      .screenshot({ path: path.join(out, "review.png") });
    assert.equal(
      await page.getByRole("button", { name: "确认开局至此无人出牌" }).count(),
      0,
    );
    await click("从开局回看");
    await page.locator("#beforeVideo").waitFor();
    await click("确认开局至此无人出牌");
    assert.match(await panel.innerText(), /新增可比较 4 手/);
    await page.check("#ordinary");
    await page.click("#compare");
    await page.locator("#lessonResult table").waitFor();
    await click("撤销这次更正");
    assert.match(await panel.innerText(), /新暂停 4 手/);
    assert.equal(await page.innerText("#lessonResult"), "");
    await page.click("#practiceRedo");
    await page.selectOption("#rule", "cs-v1");
    assert.equal(
      await page.evaluate(() => practice.replay().pending > 0),
      true,
    );
    await load("rounds", "4efb95b8103e46f3");
    await page.selectOption("#rule", "cs-v1");
    assert.match(await panel.innerText(), /关联 3 手/);
    assert.doesNotMatch(await panel.innerText(), /新增可比较 4 手/);
    await page
      .locator("#beforeTable")
      .filter({ hasText: "已计入" })
      .waitFor({ state: "attached" });
    await click("定位并更正");
    assert.ok(await page.locator("#practiceEditor").isVisible());
    await page.selectOption('#practiceEditor select[aria-label="座位"]', "2");
    await click("确认弃牌并重算");
    assert.match(await panel.innerText(), /新增可比较 0 手/);
    await click("定位并更正");
    await page.selectOption(
      '#practiceEditor select[aria-label="来源弃牌"]',
      "play-199",
    );
    await click("保存并重算");
    assert.match(await panel.innerText(), /新增可比较 3 手/);
    await page.check("#ordinary");
    await page.click("#compare");
    await page.locator("#lessonResult table").waitFor();
    await click("撤销这次更正");
    assert.match(await panel.innerText(), /新暂停 3 手/);
    assert.equal(await page.innerText("#lessonResult"), "");
    await load("repeat", "7f887608135f4741");
    await page.selectOption("#rule", "sc-v1");
    await page.selectOption("#lack", "W");
    assert.match(await page.innerText("#landingReview"), /落点不明/);
    const beforeReview = await page.evaluate(() => [
      practice.plays().length,
      practice.activity.edits,
    ]);
    await click("核对落点");
    assert.equal(await page.inputValue("#adjustTiles"), "");
    assert.deepEqual(
      await page.evaluate(() => [
        practice.plays().length,
        practice.activity.edits,
      ]),
      beforeReview,
    );
    await page.evaluate(() => resetPractice());
    assert.ok(await panel.isHidden());
    assert.deepEqual(errors, []);
    console.log(
      "OK: V21 skip, preview, 4 restored, B10, undo, rule and clip isolation, source review",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

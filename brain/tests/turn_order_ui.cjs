// Run with the development clip 1830933, never with an unopened test answer.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const zlib = require("node:zlib");
const [url, video, tracks, prefix] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 930 },
    });
    page.setDefaultTimeout(15000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(url);
    await page.setInputFiles("#file", video);
    await page
      .locator("#continuity")
      .filter({ hasText: "已跟踪 1 帧" })
      .waitFor();
    const rows = zlib
      .gunzipSync(fs.readFileSync(tracks))
      .toString()
      .trim()
      .split("\n")
      .map(JSON.parse);
    const load = async () => {
      await page.evaluate(() => resetPractice());
      for (let i = 0; i < rows.length; i += 50)
        await page.evaluate(
          (part) => {
            for (const row of part) practice.ingest(row);
          },
          rows.slice(i, i + 50),
        );
      await page.evaluate(() => renderPractice());
      await page.selectOption("#rule", "sc-v1");
      await page.selectOption("#lack", "T");
      await page.selectOption("#turn", "play-474");
    };
    const review = async () => {
      await page.check("#ordinary");
      await page.click("#compare");
      await page.locator("#lessonResult table").waitFor();
    };
    const gone = async () => {
      assert.equal(await page.innerText("#lessonResult"), "");
      assert.ok(await page.isDisabled("#compare"));
    };
    const count = () =>
      page.evaluate(
        () =>
          Array.from(document.querySelectorAll("#turn option")).filter((o) =>
            o.text.includes("可比较"),
          ).length,
      );
    await load();
    assert.match(await page.innerText("#version"), /18\.2/);
    assert.match(await page.innerText("#lessonAt"), /第 371 帧/);
    const automatic = await count();
    assert.equal(automatic, 5);
    await page.click("#seatSummary");
    await page
      .locator("#exitHistory")
      .filter({ hasText: "连续亮牌" })
      .waitFor();
    await review();
    await page
      .locator("#exitHistory div")
      .first()
      .getByText("排除记录")
      .click();
    await gone();
    const absent = await count();
    assert.equal(absent, 1);
    await page.fill("#exitFrame", "322");
    await page.selectOption("#winner", "3");
    await page.click("#watchExit");
    await page.waitForFunction(
      () => document.getElementById("beforeVideo").readyState >= 2,
    );
    await page.selectOption("#winFrom", "play-336");
    await page.click("#exitForm button.primary");
    await gone();
    const confirmed = await count();
    assert.equal(confirmed, automatic);
    assert.match(await page.innerText("#lessonAt"), /含人工离场确认/);
    await review();
    const download = page.waitForEvent("download");
    await page.click("#practiceSave");
    const data = JSON.parse(fs.readFileSync(await (await download).path()));
    assert.equal(data.revision, "18.2");
    assert.equal(data.activity.edits, 2);
    assert.equal(data.confirmedExits[0].frame, 322);
    assert.equal(data.confirmedExits[0].from, "play-336");
    assert.equal(data.decisions.find((d) => d.key === "play-474").frame, 371);
    await page.locator("#teaching").screenshot({ path: prefix + ".png" });
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= 390),
    );
    await page
      .locator("#teaching")
      .screenshot({ path: prefix + "-mobile.png" });
    await page.click("#practiceUndo");
    await gone();
    assert.equal(await count(), absent);
    await page.click("#practiceRedo");
    await gone();
    assert.equal(await count(), confirmed);
    await review();
    await page.selectOption("#rule", "cs-v1");
    await gone();
    assert.ok(await page.isHidden("#retirements"));
    await page.selectOption("#rule", "sc-v1");
    await review();
    await page.locator("#time").evaluate((e) => {
      e.value = "4";
      e.dispatchEvent(new Event("input"));
    });
    await gone();
    assert.ok(await page.isDisabled("#practiceUndo"));
    await page.waitForFunction(() => !task && practice.last?.ms === 4000);
    await load();
    await review();
    await page.setInputFiles("#file", video);
    await gone();
    assert.ok(await page.isDisabled("#turn"));
    assert.deepEqual(errors, []);
    const result = {
      through: data.through.frame,
      automatic,
      absent,
      confirmed,
      restored: confirmed - absent,
      activity: data.activity,
      stale: 0,
    };
    fs.writeFileSync(prefix + ".json", JSON.stringify(result, null, 2) + "\n");
    console.log(result);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

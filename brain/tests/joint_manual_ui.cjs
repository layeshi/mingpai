"use strict";
// Run only after automatic scoring. Use a real browser for the single manual edit.
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  path = require("node:path"),
  zlib = require("node:zlib");
const { chromium } = require("playwright");
const [url, folder, target] = process.argv.slice(2);
const clip = "2b5b250d46d04840";
const rows = zlib
  .gunzipSync(
    fs.readFileSync(path.join(folder, "sealed", clip, "v19.tracks.gz")),
  )
  .toString()
  .trim()
  .split("\n")
  .map(JSON.parse);

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(url);
    assert.equal(await page.getAttribute("body", "data-profile"), "v19");
    await page.setInputFiles(
      "#file",
      path.join(folder, "rounds", clip, "video.mp4"),
    );
    await page
      .locator("#continuity")
      .filter({ hasText: "已跟踪 1 帧" })
      .waitFor();
    await page.evaluate(() => resetPractice());
    for (let i = 0; i < rows.length; i += 32) {
      await page.evaluate(
        (batch) => batch.forEach((r) => practice.ingest(r)),
        rows.slice(i, i + 32),
      );
    }
    await page.evaluate(() => renderPractice());
    await page.selectOption("#rule", "sc-v1");
    await page.selectOption("#lack", "W");
    await page.selectOption("#turn", { index: 0 });
    const inspect = () =>
      page.evaluate(() =>
        practice.plays().map((p) => {
          const d = practice.decision(p.key, "sc-v1", "W");
          return {
            frame: p.frame,
            ms: p.ref?.ms ?? p.ms,
            code: p.codes[0],
            basis: p.basis,
            candidates: {
              W: { frame: d.at?.frame, view: d.view, blocked: d.blocked },
            },
          };
        }),
      );
    const before = await inspect();
    assert.equal(before.length, 4);
    assert.ok(before.every((p) => p.candidates.W.blocked));
    assert.match(await page.innerText("#resumePanel"), /第 134 帧.*影响 4 手/);
    await page.getByRole("button", { name: "确认开局至此无人出牌" }).click();
    const after = await inspect();
    assert.equal(await page.evaluate(() => practice.edits.size), 1);
    assert.match(await page.innerText("#lessonAt"), /含人工开局确认/);
    await page.check("#ordinary");
    await page.click("#compare");
    await page.locator("#lessonResult table").waitFor();
    await page.click("#practiceUndo");
    assert.deepEqual(await inspect(), before);
    assert.equal(await page.innerText("#lessonResult"), "");
    await page.click("#practiceRedo");
    assert.deepEqual(await inspect(), after);
    assert.deepEqual(errors, []);
    fs.writeFileSync(target, JSON.stringify({ clip, before, after }));
    console.log(
      "OK",
      after.filter((p) => p.candidates.W.view).length,
      "manual comparisons",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

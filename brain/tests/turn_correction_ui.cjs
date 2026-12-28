// Post-score control: a tracked reappearance of the already exposed pung in 2191260.
// Feed the page only its own observation stream, never a plan or an answer.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const zlib = require("node:zlib");
const [base, video, tracks, out] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(10000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(base);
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
    await page.evaluate(() => resetPractice());
    for (let i = 0; i < rows.length; i += 40)
      await page.evaluate(
        (part) => {
          for (const row of part) practice.ingest(row);
        },
        rows.slice(i, i + 40),
      );
    await page.evaluate(() => renderPractice());
    await page.selectOption("#rule", "sc-v1");
    await page.selectOption("#lack", "T");
    await page.selectOption("#turn", "play-663");
    const available = () =>
      page.locator("#turn option").filter({ hasText: "可比较" }).count();
    const before = await available();
    await page.check("#ordinary");
    assert.ok(await page.isDisabled("#compare"));
    await page.locator("#practice details > summary").first().click();
    const warning = page
      .locator("#practiceList li")
      .filter({ hasText: "本人手牌移入副露" });
    await warning.getByRole("button", { name: "核对", exact: true }).click();
    await page.getByRole("button", { name: "已核对，保留原记录" }).click();
    const after = await available();
    assert.equal(after, before + 2);
    const review = async () => {
      await page.check("#ordinary");
      const request = page.waitForRequest((r) => r.url().endsWith("/lesson"));
      await page.click("#compare");
      const input = (await request).postDataJSON();
      await page.locator("#lessonResult table").waitFor();
      assert.deepEqual(input.melds[0], [["W3", "W3", "W3"]]);
      return input;
    };
    const first = await review();
    await page.selectOption("#turn", "play-765");
    const second = await review();
    const download = page.waitForEvent("download");
    await page.click("#practiceSave");
    const data = JSON.parse(fs.readFileSync(await (await download).path()));
    const pick = data.decisions.find((d) => d.key === "play-663");
    assert.equal(pick.frame, 595);
    assert.equal(data.activity.edits, 1);
    await page.click("#practiceUndo");
    assert.equal(await page.innerText("#lessonResult"), "");
    assert.equal(await available(), before);
    assert.deepEqual(errors, []);
    const report = {
      seed: 2191260,
      before,
      after,
      activity: data.activity,
      decisions: [
        { reported: 608, source: pick.frame, input: first },
        {
          reported: 677,
          source: data.decisions.find((d) => d.key === "play-765").frame,
          input: second,
        },
      ],
    };
    fs.writeFileSync(out, JSON.stringify(report, null, 2) + "\n");
    console.log("One manual review", before, after, "source", pick.frame);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

"use strict";
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs"),
  path = require("node:path"),
  zlib = require("node:zlib");
const [url, folder, out] = process.argv.slice(2);
const root = path.join(
  __dirname,
  "../evidence/vision-continuity/revision/holdout",
);
const games = JSON.parse(fs.readFileSync(path.join(root, "games.json")));
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 880 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.setDefaultTimeout(12000);
    async function load(seed, at) {
      const g = games.find((g) => g.seed === seed),
        t = g.turns.find((t) => t.frame === at);
      await page.goto(url);
      await page.setInputFiles(
        "#file",
        path.join(folder, g.group, g.clip, "video.mp4"),
      );
      await page
        .locator("#continuity")
        .filter({ hasText: "已跟踪 1 帧" })
        .waitFor();
      const rows = zlib
        .gunzipSync(
          fs.readFileSync(
            path.join(folder, "sealed/v182", g.clip, "tracks.jsonl.gz"),
          ),
        )
        .toString()
        .trim()
        .split("\n")
        .map(JSON.parse);
      await page.evaluate(() => resetPractice());
      for (let i = 0; i < rows.length; i += 40)
        await page.evaluate(
          (steps) => steps.forEach((row) => practice.ingest(row)),
          rows.slice(i, i + 40),
        );
      await page.evaluate(() => renderPractice());
      await page.selectOption("#rule", g.rule + "-v1");
      if (g.rule === "sc")
        await page.selectOption(
          "#lack",
          JSON.parse(
            fs.readFileSync(path.join(folder, g.group, g.clip, "events.json")),
          ).events.find((e) => e.action === "LACK" && e.seat === g.viewer).code,
        );
      await page.selectOption(
        "#turn",
        await page.evaluate(
          (frame) => practice.plays().find((p) => p.frame === frame).key,
          t.reported,
        ),
      );
      assert.equal(await page.evaluate(() => practice.export().edition), 4);
    }
    await load(2661158, 252);
    assert.equal(await page.evaluate(() => practice.plays().length), 2);
    assert.match(await page.textContent("#beforeTable"), /短暂出现/);
    await page.check("#ordinary");
    await page.click("#compare");
    await page.locator("#lessonResult table").waitFor();
    await page.selectOption("#turn", { index: 1 });
    assert.equal(await page.innerText("#lessonResult"), "");
    await page.locator("#lessonPublic summary").click();
    await page.locator("#lessonBody").scrollIntoViewIfNeeded();
    await page.screenshot({ path: out + "/resume.png" });
    await load(2740612, 256);
    assert.equal(await page.evaluate(() => practice.plays().length), 1);
    assert.match(await page.textContent("#beforeTable"), /追认来源/);
    await load(2671282, 538);
    assert.equal(await page.evaluate(() => teaching.position().blocked), "");
    await load(2770338, 337);
    const confirm = page.getByRole("button", { name: "确认这段没有漏记" });
    await page.getByRole("button", { name: "回放这段", exact: true }).click();
    await page.waitForFunction(
      () => !$("beforeVideo").paused && $("beforeVideo").currentTime >= 58.8,
    );
    await page.getByRole("button", { name: "看起点", exact: true }).click();
    await page.getByRole("button", { name: "看终点", exact: true }).click();
    await confirm.click();
    assert.equal(
      await page.evaluate(() => teaching.position().record.reviewedGaps.length),
      1,
    );
    assert.ok(await page.evaluate(() => teaching.position().blocked));
    await page.evaluate(() => {
      practice.undo();
      renderPractice();
    });
    assert.equal(await confirm.count(), 1);
    await page.evaluate(() => {
      practice.redo();
      renderPractice();
    });
    assert.equal(await confirm.count(), 0);
    await page.selectOption("#rule", "cs-v1");
    assert.equal(
      await page.evaluate(() => teaching.position().record.reviewedGaps.length),
      0,
    );
    assert.equal(await confirm.count(), 0);
    assert.match(await page.innerText("#resumePanel"), /长沙请逐手核对/);
    await page.selectOption("#rule", "sc-v1");
    await page.getByRole("button", { name: "从头回放到这里" }).click();
    await page.waitForFunction(
      () => !$("beforeVideo").paused && $("beforeVideo").currentTime < 3,
    );
    await page.getByRole("button", { name: "确认开局至此无人出牌" }).click();
    assert.equal(
      await page.evaluate(
        () =>
          practice
            .plays()
            .filter(
              (p) =>
                !practice.decision(p.key, practice.rule, $("lack").value)
                  .blocked,
            ).length,
      ),
      1,
    );
    await confirm.click();
    assert.equal(
      await page.evaluate(
        () =>
          practice
            .plays()
            .filter(
              (p) =>
                !practice.decision(p.key, practice.rule, $("lack").value)
                  .blocked,
            ).length,
      ),
      3,
    );
    await page.selectOption("#rule", "cs-v1");
    assert.equal(
      await page.evaluate(() =>
        teaching
          .position()
          .record.items.some((e) => e.type === "gap" && e.checked),
      ),
      false,
    );
    await page.setViewportSize({ width: 390, height: 820 });
    assert.ok(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth + 2,
      ),
    );
    await page.click("#clear");
    assert.equal(
      await page.evaluate(() => practice.origins.length + practice.edits.size),
      0,
    );
    assert.deepEqual(errors, []);
    console.log(
      "OK 4 recordings, origin/landing/confirmation/undo/redo/rules/narrow/clear",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

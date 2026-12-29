"use strict";
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const [v19, v20, clip, out] = process.argv.slice(2);

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    for (const [url, profile, fps, total] of [
      [v19, "v19", 15, 35],
      [v20, "v20", 30, 69],
    ]) {
      const page = await browser.newPage({
        viewport: { width: 1200, height: 920 },
      });
      const errors = [],
        reads = [];
      page.on("pageerror", (e) => errors.push(e.message));
      page.on("response", (r) => {
        if (r.url().endsWith("/read") && r.request().headers()["x-session"])
          reads.push([r.status(), +r.request().headers()["x-time"]]);
      });
      page.setDefaultTimeout(90000);
      await page.goto(url);
      await page.setInputFiles("#file", clip);
      await page
        .locator("#continuity")
        .filter({ hasText: "已跟踪 1 帧" })
        .waitFor();
      assert.equal(await page.getAttribute("body", "data-profile"), profile);
      assert.equal(await page.inputValue("#sampling"), "200");
      await page.selectOption("#sampling", { label: "约 " + fps + " 帧/秒" });
      await page.click("#play");
      await page.waitForFunction(
        () => !running && !task && video.currentTime > 2,
      );
      assert.equal(reads.length, total);
      for (const [n, [status, t]] of reads.entries()) {
        assert.equal(status, 200);
        assert.ok(Math.abs(t - (n * 1000) / fps) < 1.1, "时间不符 " + t);
      }
      const after = page.locator("#afterReview");
      if (profile === "v20") {
        await after.locator("summary").click();
        assert.match(await after.innerText(), /候选 1.*权重/);
        const before = await page.evaluate(() =>
          JSON.stringify(practice.export()),
        );
        await page.getByRole("button", { name: /查看事后还原/ }).click();
        await after.getByText(/仅供事后回看/).waitFor();
        assert.equal(
          before,
          await page.evaluate(() => JSON.stringify(practice.export())),
        );
        await after.scrollIntoViewIfNeeded();
        await page.screenshot({ path: out + "/after.png" });
        await page.setViewportSize({ width: 390, height: 820 });
        assert.ok(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= window.innerWidth + 2,
          ),
        );
        await page.selectOption("#rule", "sc-v1");
        assert.doesNotMatch(await after.innerText(), /仅供事后回看/);
      } else assert.equal(await after.count(), 0);
      await page.click("#clear");
      assert.equal(await page.evaluate(() => practice.frames.size), 0);
      assert.deepEqual(errors, []);
      console.log("OK", profile, fps, reads.length);
      await page.close();
    }
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

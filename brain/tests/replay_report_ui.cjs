const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1360, height: 950 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => {
      if (!r.url().startsWith("file:")) errors.push(r.url());
    });
    await page.goto(pathToFileURL(process.argv[2]).href);
    const base = path.resolve(__dirname, "../evidence/vision-replay");
    const hasStudy = fs.existsSync(
      path.join(base, "revision/independent/results.json"),
    );
    assert.equal(
      await page.inputValue("#study"),
      hasStudy ? "independent" : "first",
    );
    for (const [id, folder, sample = "regular"] of [
      ["first", "blind"],
      ["known", "revision/known"],
      ["regular", "history"],
      ["stress", "history", "stress"],
      ["fixed", "revision/history"],
      ["challenge", "revision/history", "stress"],
      ...(hasStudy ? [["independent", "revision/independent"]] : []),
    ]) {
      const sums = JSON.parse(
        fs.readFileSync(path.join(base, folder, "results.json")),
      )[sample];
      await page.selectOption("#study", id);
      for (const area of ["cs", "sc", "all"]) {
        await page.selectOption("#area", area);
        const m = sums[area].v18;
        const ratio = (a, b) => (b ? a + " / " + b : "无样本");
        const extra = await page.locator("#extras p").count();
        const added = (
          await page.locator("#extras p").allTextContents()
        ).filter((t) => t.endsWith("产生不合格比较。")).length;
        assert.equal(extra, m.unmatched);
        assert.equal(await page.locator("#turns button").count(), m.plays);
        assert.deepEqual(await page.locator("#metrics b").allTextContents(), [
          ratio(m.exact_pre, m.plays),
          ratio(m.hand_record, m.plays),
          ratio(m.located, m.plays),
          ratio(m.comparisons - added, m.plays),
          ratio(m.wrong, m.comparisons),
        ]);
        assert.ok(
          (await page.innerText("#coverage")).includes(
            `未暂停 ${m.unpaused} 次，其中公开牌错误 ${m.unsafe} 次`,
          ),
        );
      }
    }
    const count = () => page.locator("#turns button").count();
    if (hasStudy) {
      await page.selectOption("#study", "independent");
      await page.selectOption("#filter", "currentLost");
      assert.equal(await count(), 1);
      assert.match(await page.innerText("#choice"), /1841101.*223/);
      await page.click("#source");
      await page.waitForFunction(() => {
        const v = document.getElementById("clip");
        return v.readyState >= 2 && Math.abs(v.currentTime - 43.6) < 0.01;
      });
      await page
        .locator("#extras button")
        .filter({ hasText: "1851564" })
        .click();
      assert.equal(await page.isDisabled("#before"), true);
      assert.equal(await page.isDisabled("#source"), true);
      assert.match(await page.innerText("#choice"), /多报.*7万/);
      await page.waitForFunction(() => {
        const v = document.getElementById("clip");
        return v.readyState >= 2 && Math.abs(v.currentTime - 116.2) < 0.01;
      });
      await page.selectOption("#filter", "all");
      await page.waitForFunction(
        () => document.getElementById("clip").readyState >= 2,
      );
      if (process.argv[3])
        await page.screenshot({ path: process.argv[3] + "-independent.png" });
    }
    await page.selectOption("#study", "first");
    assert.equal(await count(), 41);
    await page.selectOption("#area", "cs");
    assert.equal(await count(), 12);
    await page.selectOption("#filter", "wrong");
    assert.equal(await count(), 2);
    await page.locator("#turns button").filter({ hasText: "1720679" }).click();
    assert.match(await page.innerText("#status"), /过晚/);
    await page.click("#source");
    await page.waitForFunction(
      () => Math.abs(document.getElementById("clip").currentTime - 46.4) < 0.01,
    );
    await page.click("#before");
    await page.waitForFunction(
      () => Math.abs(document.getElementById("clip").currentTime - 46.2) < 0.01,
    );
    await page.selectOption("#study", "known");
    await page.selectOption("#filter", "wrong");
    assert.equal(await count(), 0);
    await page.selectOption("#study", "regular");
    await page.selectOption("#area", "all");
    await page.selectOption("#filter", "lost");
    assert.equal(await count(), 14);
    assert.match(await page.innerText("#metrics"), /65\s*\/\s*76/);
    if (process.argv[3])
      await page.screenshot({ path: process.argv[3] + ".png" });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForFunction(
      () => document.documentElement.scrollWidth <= 390,
    );
    await page.selectOption("#study", "stress");
    await page.selectOption("#filter", "all");
    assert.equal(await count(), 30);
    if (process.argv[3])
      await page.screenshot({
        path: process.argv[3] + "-mobile.png",
        fullPage: true,
      });
    assert.deepEqual(errors, []);
    console.log(
      "Replay cohorts, regional denominators, 14 losses, late source, seek and mobile OK.",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

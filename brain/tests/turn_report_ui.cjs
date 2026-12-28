const { chromium } = require("playwright");
const { pathToFileURL } = require("node:url");
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1380, height: 1000 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("request", (r) => {
      if (!r.url().startsWith("file:")) errors.push(r.url());
    });
    await page.goto(pathToFileURL(process.argv[2]).href);
    const study = path.join(__dirname, "../evidence/vision-turn-order");
    for (const [name, batch, key = "regular"] of [
      ["independent", "revision/independent"],
      ["first", "revision/known"],
      ["regular", "revision/history"],
      ["stress", "revision/history", "stress"],
      ["fixed", "revision/first"],
      ["challenge", "revision/first", "stress"],
      ["new", "new"],
      ["targeted", "new", "stress"],
      ...(fs.existsSync(path.join(study, "revision/new/results.json"))
        ? [
            ["check", "revision/new"],
            ["special", "revision/new", "stress"],
          ]
        : []),
    ]) {
      await page.selectOption("#study", name);
      const totals = JSON.parse(
        fs.readFileSync(path.join(study, batch, "results.json")),
      )[key];
      for (const area of ["cs", "sc", "all"]) {
        await page.selectOption("#area", area);
        const { v181: old, v182: m } = totals[area];
        const ratio = (a, b) => (b ? a + " / " + b : "无样本");
        assert.equal(await page.locator("#turns button").count(), m.plays);
        assert.equal(await page.locator("#extras button").count(), m.unmatched);
        assert.deepEqual(await page.locator("#metrics b").allTextContents(), [
          ratio(m.exact_pre, m.plays),
          ratio(m.hand_record, m.plays),
          ratio(m.located, m.plays),
          ratio(m.valid, m.plays),
          ratio(m.wrong, m.comparisons),
        ]);
        assert.ok(
          (await page.innerText("#coverage")).includes(
            "V18.1 " +
              old.valid +
              "/" +
              m.plays +
              " → V18.2 " +
              m.valid +
              "/" +
              m.plays,
          ),
        );
      }
    }
    await page.selectOption("#study", "independent");
    await page.selectOption("#filter", "gain");
    assert.equal(await page.locator("#turns button").count(), 11);
    await page
      .locator("#turns button")
      .filter({ hasText: "1871502" })
      .first()
      .click();
    assert.match(await page.innerText("#choice"), /478/);
    for (const [text, f] of [
      ["取牌 450 帧", 450],
      ["证据齐全 473 帧", 473],
    ]) {
      await page.getByRole("button", { name: text }).click();
      await page.waitForFunction((f) => {
        const v = document.getElementById("clip");
        return v.readyState >= 2 && Math.abs(v.currentTime - f / 5) < 0.01;
      }, f);
    }
    if (process.argv[3])
      await page.screenshot({ path: process.argv[3] + ".png" });
    await page.selectOption("#filter", "confirmed");
    assert.equal(await page.locator("#turns button").count(), 8);
    await page.selectOption("#filter", "late");
    assert.equal(await page.locator("#turns button").count(), 16);
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= 390),
    );
    await page.selectOption("#filter", "loss");
    assert.equal(await page.locator("#turns button").count(), 0);
    assert.ok(await page.isHidden("#clip"));
    assert.deepEqual(errors, []);
    console.log("OK");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

const { chromium } = require("playwright");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 920 },
    });
    const errors = [];
    page.on("pageerror", (err) => errors.push(err.message));
    page.setDefaultTimeout(5000);
    await page.goto(process.argv[2]);
    await page.getByRole("link", { name: /长沙与四川/ }).click();
    await page.waitForSelector("#result:visible");
    for (const rule of ["cs", "sc"]) {
      await page.selectOption("#rule", rule);
      await page.waitForFunction(
        (r) =>
          document.querySelector("#sample").textContent.includes(r + "-v1") &&
          !document.querySelector("#result").hidden,
        rule,
      );
      assert.match(await page.innerText("#origin"), /800 盘/);
      assert.match(await page.innerText("#summary"), /95%/);
      assert.ok((await page.locator("#hand .tile").count()) <= 14);
      await page.click("#first");
      assert.notEqual(
        await page.innerText("#actual"),
        await page.innerText("#choice"),
      );
      await page.click("#fork");
      assert.match(await page.innerText("#branch"), /B11/);
      await page.click("#reset");
      assert.equal(await page.innerText("#branch"), "");
      if (await page.isEnabled("#next")) {
        await page.click("#next");
        await page.click("#prev");
      }
      for (const seat of [0, 1, 2, 3])
        await page.selectOption("#seat", String(seat));
      await page.selectOption("#game", "0");
      await page.selectOption("#report", "内置 · " + rule + "-4");
      await page.waitForFunction(() =>
        document.querySelector("#origin").innerText.includes("32 盘"),
      );
    }
    await page.selectOption("#report", "内置 · sc-100");
    await page.waitForFunction(() =>
      document.querySelector("#origin").innerText.includes("800 盘"),
    );
    if (process.argv[3])
      await page.screenshot({
        path: process.argv[3] + "/desktop.png",
        fullPage: true,
      });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.click("#first");
    await page.click("#fork");
    assert.ok(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    if (process.argv[3])
      await page.screenshot({
        path: process.argv[3] + "/phone.png",
        fullPage: true,
      });
    for (const rule of ["cs", "sc"]) {
      await page.selectOption("#rule", rule);
      const path = await page.locator("#example").getAttribute("href");
      const record = await (
        await page.request.get(new URL(path, page.url()).href)
      ).json();
      async function upload(obj) {
        await page.setInputFiles("#file", {
          name: "game.json",
          mimeType: "application/json",
          buffer: Buffer.from(JSON.stringify(obj)),
        });
        await page.click("#read");
      }
      await upload(record);
      await page.waitForFunction(() =>
        document.querySelector("#summary").innerText.includes("原局盲测"),
      );
      assert.match(await page.innerText("#sample"), /模拟对局/);
      await upload({ ...record, wall: [] });
      await page.waitForFunction(() =>
        document.querySelector("#invalid").innerText.includes("108"),
      );
      assert.equal(await page.isVisible("#result"), false);
    }
    assert.deepEqual(errors, []);
    console.log("regional UI passed");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

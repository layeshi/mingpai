const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1280, height: 950 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (req) => {
      if (!req.url().startsWith("file:")) errors.push(req.url());
    });
    const settled = async () => {
      await p.waitForFunction(
        () => {
          const v = document.querySelector("video"),
            f = +document.querySelector("#scrub").value,
            data = JSON.parse(document.querySelector("#data").textContent);
          const g = data.games[+document.querySelector("#game").value];
          return (
            v.readyState >= 2 &&
            !v.seeking &&
            v.paused &&
            Math.floor(v.currentTime * g.format[2]) === f &&
            g.format[0] === v.videoWidth
          );
        },
        undefined,
        { timeout: 5000 },
      );
    };
    await p.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    await settled();
    const options = await p.locator("#game option").count();
    const grab = async (name) => {
      if (process.env.REVIEW)
        await p.screenshot({
          path: path.join(process.env.REVIEW, name + ".jpg"),
          quality: 80,
          fullPage: true,
        });
    };
    await grab("overview");
    const getFrame = async () => +(await p.locator("#scrub").inputValue());
    for (let i = 0; i < options; i++) {
      await p.selectOption("#game", String(i));
      await settled();
      const original = await getFrame();
      assert.ok(original > 0);
      await p.click("#back");
      await settled();
      assert.equal(await getFrame(), original - 1);
      await p.click("#home");
      await settled();
      assert.equal(await getFrame(), original);
      await p.click("#play");
      await p.waitForFunction(
        (n) => +document.querySelector("#scrub").value > n,
        original,
      );
      await p.click("#play");
      await p.click("#home");
      await settled();
      await p.click("#items .item");
      if (await p.isVisible("#jump")) {
        const prev = await getFrame();
        await p.click("#jump");
        await settled();
        assert.notEqual(await getFrame(), prev);
      }
      for (let j = 1; j < 4; j++) {
        await p.locator("#groups button").nth(j).click();
        await settled();
        if ((await p.locator("#kind option").count()) > 1) {
          await p.selectOption("#kind", { index: 1 });
          await settled();
          assert.ok(await p.isVisible("#detail"));
          if (j === 3 && i === 0) await grab("overlay");
          await p.selectOption("#kind", { index: 0 });
          await settled();
          if (await p.isEnabled("#nextPage")) {
            await p.click("#nextPage");
            await settled();
            assert.ok((await p.textContent("#page")).startsWith("2 /"));
            await p.click("#prevPage");
          }
        }
      }
      await p.selectOption("#kind", "unmatched");
      assert.ok((await p.locator("#marks polygon").count()) >= 1);
      await p.click("#next");
      await settled();
      assert.equal(await p.locator("#marks polygon").count(), 0);
    }
    await p.setViewportSize({ width: 390, height: 844 });
    await p.locator("#groups button").first().click();
    await settled();
    await grab("narrow");
    assert.ok(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    assert.equal(await p.isVisible("#warning"), false);
    assert.deepEqual(errors, []);
    console.log("离线回看通过", options, "段录像");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

// Preview only. Exercise the real server and approved local fixture without starting a render.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    let interrupted = false;
    await page.route(/\/(faces|ocean)\/T1\.png$/, async (route) => {
      if (interrupted) return route.continue();
      interrupted = true;
      await route.abort("connectionreset");
    });
    page.setDefaultTimeout(20000);
    async function preview(change, version, policy) {
      const [response] = await Promise.all([page.waitForResponse((r) => r.url().endsWith("/plan")), change()]);
      const plan = await response.json();
      assert.ifError(plan.error);
      await page.waitForSelector("#waiting", { state: "hidden" });
      assert.equal(await page.isVisible("#error"), false, await page.innerText("#error"));
      assert.equal(plan.config.version, version);
      assert.equal(plan.config.policy, policy);
      assert.equal(await page.inputValue("#policy"), policy);
      assert.ok((await page.innerText("#caption")).includes(version));
      assert.equal(plan.tracks.length, 108);
      assert.equal(plan.events.filter((e) => e.action === "DEAL").flatMap((e) => e.tiles).length,
        version === "cs-v2" ? 53 : 52);
      return plan;
    }
    const first = await preview(() => page.goto(process.argv[2] || "http://127.0.0.1:8778/"), "cs-v2", "CS2");
    assert.equal(interrupted, true);
    if (process.argv[3]) await page.screenshot({ path: process.argv[3] });
    const mixed = await preview(() => page.selectOption("#policy", "mixed"), "cs-v2", "mixed");
    assert.deepEqual(mixed.wall, first.wall);
    await page.click("aside details summary");
    const recam = await preview(() => page.click("#recam"), "cs-v2", "mixed");
    assert.deepEqual(recam.tracks, mixed.tracks);
    await preview(() => page.selectOption("#rule", "sc"), "sc-v1", "B11");
    assert.equal(await page.isDisabled("#policy"), true);
    await preview(() => page.selectOption("#rule", "cs"), "cs-v2", "CS2");
    await preview(() => page.selectOption("#rule", "cs-v1"), "cs-v1", "B11");
    const old = await preview(() => page.setInputFiles("#file", path.join(__dirname, "../fixtures/regional/cs.json")), "cs-v1", "replay");
    const reshot = await preview(() => page.click("#reshot"), "cs-v1", "replay");
    assert.deepEqual(reshot.wall, old.wall);
    await preview(() => page.click("#random"), "cs-v1", "B11");
    await preview(() => page.selectOption("#rule", "cs"), "cs-v2", "CS2");
    assert.deepEqual(errors, []);
    console.log("Studio passed: CS2, mixed, new camera, Sichuan, v1, import, reshoot, new round");
  } finally {
    await browser.close();
  }
})().catch((e) => { console.error(e); process.exitCode = 1; });

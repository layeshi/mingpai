// Feed an archived observation to the view without re-running or modifying the observer.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
(async () => {
  const [base, video, tracks] = process.argv.slice(2);
  const rows = fs
    .readFileSync(tracks, "utf8")
    .trim()
    .split("\n")
    .map(JSON.parse);
  const index = rows.findIndex((row, i) =>
    row.tiles.some(
      (t) =>
        t.link_reason === "wall_gap" &&
        rows[i + 1]?.tiles.some((v) => v.id === t.id),
    ),
  );
  assert.ok(index > 0, "本次测试需要可连续回看的摸牌接续记录");
  const tile = rows[index].tiles.find((t) => t.link_reason === "wall_gap");
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(7000);
    await page.goto(base);
    const ready = () =>
      page.locator("#status").filter({ hasText: "本机推理" }).waitFor();
    await ready();
    let step = index;
    await page.route("**/read", (route) =>
      route.fulfill({ json: { ...rows[step++], ms: 0, profile: "v08" } }),
    );
    await page.setInputFiles("#file", video);
    await page.check("#backs");
    const flagged = page.locator(
      '#results button[title$="#' + tile.id + '？"]',
    );
    await flagged.waitFor();
    assert.match(await page.textContent("#reviewNotice"), /无法确认牌墙来源/);
    await flagged.click();
    assert.match(await page.textContent("#detail"), /牌墙来源未核实/);
    await page.click("#play");
    await page.waitForFunction(() =>
      document.querySelector("#continuity").textContent.includes("已跟踪 2 帧"),
    );
    await page.click("#play");
    await ready();
    assert.match(await page.textContent("#detail"), /牌墙来源未核实/);
    await page.click("#clear");
    assert.equal(await page.textContent("#reviewNotice"), "");
    console.log("牌墙接续存疑标记与清空通过", index, tile.id);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

// Exercise the real browser, HTTP routes and C++ judge, including actual waiting.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const root = process.argv[2] || "http://127.0.0.1:8768";
const output = process.argv[3];
async function checkRivers(page) {
  const { width, clear } = await page.evaluate(() => {
    const tiles = [...document.querySelectorAll(".river .tile")];
    const rects = tiles.map((t) => t.getBoundingClientRect());
    const bounds = [
      ...document.querySelectorAll(".center,.badge,.wall .tile:not(.empty),.hand .tile"),
    ].map((el) => el.getBoundingClientRect());
    return {
      width: Math.min(...rects.map((r) => Math.min(r.width, r.height))),
      clear: rects.every((a, i) =>
        [...bounds, ...rects.slice(0, i)].every(
          (b) => a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top,
        ),
      ),
    };
  });
  assert.ok(clear, "弃牌与其他牌或桌面信息重叠");
  return width;
}
async function run(browser, rule, seat) {
  const p = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  let snapshot;
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (e) => {
    if (e.type() === "error") errors.push(e.text());
  });
  p.on("response", async (res) => {
    if (res.url().endsWith("/api/table")) {
      try {
        const data = await res.json();
        if (data.at !== undefined) snapshot = data;
        if (data.error) errors.push(data.error);
      } catch {}
    }
  });
  const snap = async (tag) => {
    if (output) await p.screenshot({ path: path.join(output, rule + seat + tag + ".png") });
  };
  const wait = async () => {
    await p.waitForFunction(
      () =>
        document.querySelector("#status").textContent !== "牌桌预览" &&
        document.querySelector("#gameTitle").offsetHeight > 0,
    );
  };
  try {
    p.setDefaultTimeout(5500);
    await p.goto(root);
    await p.waitForSelector("#plane .hand .tile");
    assert.equal(await p.inputValue("#rule"), "cs-v2");
    if (rule === "cs-v2" && seat === -1) {
      await p.selectOption("#rule", "sc");
      await p.click("#reset");
      assert.equal(await p.inputValue("#rule"), "cs-v2");
    }
    assert.deepEqual(
      await p.locator("#players select:not(.speaker)").evaluateAll((els) => els.map((el) => el.value)),
      ["CS2", "B10", "base", "B11"],
    );
    assert.ok((await checkRivers(p)) >= 38, "1440 × 900 下的预览牌河过小");
    await p.selectOption("#rule", rule);
    const v2 = rule === "cs-v2";
    if (seat !== -1) {
      await p.click("#join");
      await p.selectOption("#seat", String(seat));
    }
    assert.equal(await p.inputValue("#players select"), v2 ? "CS2" : "B11");
    if (!v2) {
      assert.equal(await p.locator('#players option[value="CS2"]').count(), 0);
      await p.selectOption("#players select", "B12");
      await p.selectOption("#players select", "B13");
      await p.selectOption("#players select", "B14");
    }
    await p.click("#more summary");
    await p.fill("#seed", rule === "sc" ? "20261278" : "42");
    await p.selectOption("#speed", "4");
    await p.click("#start");
    await wait();
    if (seat === -1) {
      await p.click("#play");
      const position = () => p.innerText("#position");
      const initial = await position();
      await p.waitForTimeout(700);
      assert.equal(await position(), initial);
      await p.selectOption("#speed", ".25");
      await p.click("#step");
      await p.waitForFunction((t) => document.querySelector("#position").innerText !== t, initial);
      const at = await position();
      await p.click("#prev");
      await p.click("#edge");
      assert.equal(await position(), at);
      await p.reload();
      await wait();
      assert.equal(await position(), at);
      await p.selectOption("#view", "0");
      assert.equal(await p.locator("#side1 .hand .tile:not(.back):not(.revealed)").count(), 0);
      await p.selectOption("#view", "-1");
      await p.selectOption("#speed", "4");
      await p.click("#sound");
      await p.click("#play");
      await p.waitForTimeout(3600);
      await snap("live");
    }
    let actions = 0;
    for (let n = 0; n < 150; n++) {
      if (errors.length) throw Error(errors.join("\n"));
      await p.waitForFunction(
        () =>
          !document.querySelector("#choices").hidden ||
          document.getElementById("again") ||
          !document.querySelector("#error").hidden,
        null,
        { timeout: 48000 },
      );
      if (await p.isVisible("#again")) break;
      assert.equal(await p.isVisible("#error"), false);
      assert.equal(await p.isEnabled("#view"), false);
      const at = await p.textContent("#position");
      await p.click("#hint");
      await p.waitForSelector("#choices small");
      assert.equal(await p.textContent("#position"), at);
      assert.match(await p.textContent("#meta"), /辅助练习/);
      if (actions === 1 || actions === 6) await snap("turn" + actions);
      const advice = await p.textContent("#choices small");
      assert.ok(advice.startsWith(v2 ? "CS2 建议" : "B11 建议"));
      if (advice.includes("建议 · 换三张")) {
        const cards = advice.split("换三张 ")[1].split("　")[0].split(" ");
        for (const c of cards)
          await p
            .locator('.selectable:not(.selected)[aria-label="' + c + '"]')
            .first()
            .click();
        await p.click("#choices .action");
      } else if (advice.includes("建议 · 打 ")) {
        const c = advice.split("打 ")[1].split("　")[0];
        const target = p.locator('.selectable[aria-label="' + c + '"]').first();
        await target.click();
        if (actions % 2) await target.click();
        else await p.click("#choices .action");
      } else {
        const a = advice.split("建议 · ")[1].split("　")[0];
        await p.locator("#choices").getByRole("button", { name: a, exact: true }).click();
      }
      actions++;
      await p.waitForFunction((t) => document.querySelector("#position").textContent !== t, at);
    }
    await p.waitForSelector("#again");
    assert.ok(seat < 0 || actions > 0);
    assert.ok(await p.isEnabled("#view"));
    await p.waitForTimeout(200);
    await checkRivers(p);
    await snap("done");
    assert.equal(snapshot.config.players[0], v2 ? "CS2" : "B14");
    assert.equal(snapshot.config.version, v2 ? "cs-v2" : rule + "-v1");
    assert.equal(snapshot.frames.at(-1).done, true);
    assert.equal(
      snapshot.results[0].scores.reduce((a, b) => a + b, 0),
      0,
    );
    await p.click("#again");
    await p.click("#play");
    assert.equal((await p.textContent("#position")).split(" /")[0], "1");
    await p.click("#history");
    await p.waitForSelector("#records .record");
    assert.deepEqual(errors, []);
    console.log(
      rule,
      seat,
      "browser passed",
      actions,
      "user actions",
      snapshot.at + 1,
      "frames",
      snapshot.results[0].scores,
    );
  } catch (e) {
    await snap("error");
    console.error(rule, seat, await p.locator("#error").textContent(), errors, snapshot?.at);
    throw e;
  } finally {
    await p.close();
  }
}
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    const results = await Promise.allSettled([
      run(b, "cs-v2", -1), run(b, "cs-v2", 1), run(b, "cs", -1), run(b, "cs", 1), run(b, "sc", 2),
    ]);
    for (const r of results)
      if (r.status === "rejected") {
        console.error(r.reason);
        process.exitCode = 1;
      }
  } finally {
    await b.close();
  }
})();

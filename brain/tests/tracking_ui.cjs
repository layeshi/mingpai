const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    const p = await b.newPage({ viewport: { width: 1360, height: 1100 } });
    const base = process.argv[2] || "http://127.0.0.1:8779";
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    const loaded = () =>
      p.locator("#status").filter({ hasText: "本机推理" }).waitFor();
    const download = async (id) => {
      const [d] = await Promise.all([p.waitForEvent("download"), p.click(id)]);
      return fs
        .readFileSync(await d.path(), "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l));
    };
    await p.goto(base);
    await loaded();
    const own = p.getByRole("button", { name: /本人手牌/ });
    await own.click();
    const n = Number(await own.textContent());
    assert(n > 0);
    assert.equal(await p.locator("#results button").count(), n);
    await p.locator("#results button").first().click();
    assert((await p.locator("#detail").textContent()).includes("本人手牌"));
    await p.check("#ids");
    await p.click("#all");
    await p.setInputFiles("#file", process.argv[3]);
    await p.locator("#play").waitFor();
    await loaded();
    // Keep the final response in flight when pause is pressed.
    let resume;
    const gate = new Promise((resolve) => {
      resume = resolve;
    });
    await p.route("**/read", async (route) => {
      if (Number(route.request().headers()["x-time"]) > 4200) await gate;
      await route.continue();
    });
    const pending = p.waitForRequest(
      (r) => r.url().endsWith("/read") && Number(r.headers()["x-time"]) > 4200,
      { timeout: 90000 },
    );
    await p.click("#play");
    const requested = Number((await pending).headers()["x-time"]);
    await p.click("#play");
    assert(await p.isDisabled("#export"));
    resume();
    await loaded();
    const frames = await download("#export");
    assert.equal(frames.at(-1).t_ms, requested);
    assert(
      frames.every((f, i) => i === 0 || f.t_ms - frames[i - 1].t_ms <= 101),
    );
    assert(frames.length >= 5);
    if (
      [
        "v08",
        "v09",
        "v10",
        "v11",
        "v12",
        "v13",
        "v14",
        "v15",
        "v15b",
        "v15c",
        "v16",
        "v17",
      ].includes(frames[0].profile)
    ) {
      for (const r of frames) {
        assert(
          r.memory.items.every(
            (t) => t.ms <= r.t_ms && (t.zone !== "hand" || t.seat === 0),
          ),
        );
        assert(
          r.changes.every(
            (e) => e.kind !== "discard" || e.reported_ms === r.t_ms,
          ),
        );
      }
      assert(await p.isVisible("#inventory"));
      const buttons = p.locator("#memoryRows button");
      assert((await buttons.count()) > 0);
      const before = await p.locator("#video").evaluate((v) => v.currentTime);
      await p.locator("#memoryRows button.past").first().click();
      await p.locator("#sourceCrop").waitFor();
      assert.equal(
        await p.locator("#video").evaluate((v) => v.currentTime),
        before,
      );
      assert.deepEqual(await download("#export"), frames);
      assert(
        await p.locator("#sourceCrop").evaluate((c) =>
          c
            .getContext("2d")
            .getImageData(0, 0, c.width, c.height)
            .data.some((v) => v > 0),
        ),
      );
      assert.match(await p.textContent("#source"), /记录于/);
      await p.setViewportSize({ width: 390, height: 844 });
      assert(
        await p.evaluate(() => document.documentElement.scrollWidth <= 390),
      );
      await p.setViewportSize({ width: 1360, height: 1100 });
    }
    assert(frames.at(-1).tiles.some((t) => t.seen >= 4));
    for (const f of frames) {
      const ids = f.tiles.map((t) => t.id);
      assert.equal(new Set(ids).size, ids.length);
      assert.deepEqual(f.groups.flatMap((g) => g.ids).sort(), ids.sort());
      assert(f.tiles.every((t) => t.surface !== "back" || !t.code));
    }
    console.log(
      frames.length,
      "observations",
      frames.flatMap((x) => x.changes).filter((x) => x.kind === "discard"),
    );
    await p.uncheck("#ids");
    await p.locator("#results button").first().click();
    if (process.env.REVIEW)
      await p.screenshot({
        path: path.join(process.env.REVIEW, "tracking.jpg"),
        fullPage: true,
      });
    await p.fill("#time", "1.5");
    await p.waitForFunction(() =>
      document.querySelector("#clock").textContent.startsWith("1.50"),
    );
    await loaded();
    const reset = await download("#export");
    assert.equal(reset.length, 1);
    assert.equal(reset[0].changes.length, 0);
    if (
      [
        "v08",
        "v09",
        "v10",
        "v11",
        "v12",
        "v13",
        "v14",
        "v15",
        "v15b",
        "v15c",
        "v16",
        "v17",
      ].includes(reset[0].profile)
    ) {
      assert.deepEqual(reset[0].memory.items, []);
      assert.equal(await p.locator("#memoryRows button").count(), 0);
      assert.equal(await p.textContent("#source"), "");
      assert.equal(await p.isVisible("#sourceCrop"), false);
      await p.selectOption("#sampling", "200");
      await p.click("#play");
      await p.waitForFunction(
        () => document.querySelector("#video").currentTime > 2.1,
      );
      await p.click("#play");
      await loaded();
      const sampled = await download("#export");
      assert(
        sampled.length >= 3 &&
          sampled.every((f, i) => !i || f.t_ms - sampled[i - 1].t_ms === 200),
      );
    }
    assert(reset[0].tiles.every((t) => t.seen === 1));
    await p.click("#clear");
    assert(await p.isDisabled("#export"));
    assert.equal(await p.isVisible("#inventory"), false);
    assert.equal(await p.locator("#zones button").count(), 0);
    assert.equal(await p.locator("#events li").count(), 0);
    await p.click("#demo");
    await loaded();
    await p.setViewportSize({ width: 390, height: 844 });
    assert(await p.evaluate(() => document.documentElement.scrollWidth <= 390));
    assert.deepEqual(errors, []);
    console.log("Tracking UI passed");
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

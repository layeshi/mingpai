// Replay a short sequence of saved observations in the review UI with its actual MP4.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");

(async () => {
  const [base, video, tracks] = process.argv.slice(2);
  const source = fs
    .readFileSync(tracks, "utf8")
    .trim()
    .split("\n")
    .map(JSON.parse);
  const renamed = source.find((r) =>
    r.tiles.some((t) => t.link_reason === "slot_swap"),
  );
  const tile = renamed.tiles.find((t) => t.link_reason === "slot_swap");
  const update = source
    .flatMap((r) => r.memory.updates)
    .find((u) => u.kind === "river_to_meld" && u.id === tile.id);
  const event = source
    .flatMap((r) => r.changes)
    .find((e) => e.support_frame != null && e.reported_ms < renamed.t_ms);
  const report = source.find((r) => r.t_ms === event.reported_ms);
  const indices = [
    ...new Set([
      event.support_frame,
      report.frame,
      update.origin_frame,
      renamed.frame,
      update.frame,
    ]),
  ].sort((a, b) => a - b);
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 390, height: 844 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    await p.goto(base);
    await p
      .locator("#version")
      .filter({ hasText: /V10|V11|V12|V13|V14|V15|V16|V17/ })
      .waitFor();
    let i = 0;
    await p.route("**/read", (r) =>
      r.fulfill({
        json: {
          ...source[indices[Math.min(i, indices.length - 1)]],
          duplicate: i++ >= indices.length,
          ms: 0,
          profile: "v10",
        },
      }),
    );
    await p.setInputFiles("#file", video);
    await p.locator("#continuity").filter({ hasText: "已跟踪 1 帧" }).waitFor();
    await p.click("#play");
    const li = p.locator("#updateList li").filter({ hasText: "换号接续" });
    await li.waitFor();
    await p.click("#play");
    assert.match(
      await li.textContent(),
      new RegExp("#" + tile.old_id + " → #" + tile.id),
    );
    const crops = async () => {
      for (const name of ["sourceCrop", "arrivalCrop"]) {
        const c = p.locator("#" + name);
        await c.waitFor();
        assert(
          await c.evaluate((el) =>
            el
              .getContext("2d")
              .getImageData(0, 0, el.width, el.height)
              .data.some((v, i) => i % 4 !== 3 && v > 0),
          ),
        );
      }
      assert(
        await p.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
    };
    await li.locator("button").click();
    await crops();
    assert.match(await p.textContent("#source"), /换号接续.*待核对/);
    await p.getByRole("button", { name: "核对两帧" }).first().click();
    await crops();
    await p.locator("#sourcePanel").evaluate((el) => {
      const rect = el.getBoundingClientRect();
      if (rect.bottom > innerHeight + 1 || rect.top < -1)
        throw Error("小屏看不到核对画面");
    });
    assert.match(await p.textContent("#source"), /读到牌面.*报出/);
    assert(!/undefined/.test(await p.textContent("body")));
    if (process.env.REVIEW)
      await p.screenshot({
        path: path.join(process.env.REVIEW, "identity.jpg"),
        fullPage: true,
      });
    const [d] = await Promise.all([
      p.waitForEvent("download"),
      p.click("#export"),
    ]);
    const records = fs
      .readFileSync(await d.path(), "utf8")
      .trim()
      .split("\n")
      .map(JSON.parse);
    assert.deepEqual(
      records.map((r) => r.frame),
      indices,
    );
    assert.deepEqual(
      records.map((r) => r.changes),
      indices.map((n) => source[n].changes),
    );
    await p.click("#clear");
    assert(!(await p.isVisible("#arrivalCrop")));
    assert.equal(await p.textContent("#events"), "");
    assert.deepEqual(errors, []);
    console.log("归档换号、快速报牌双帧、窄屏和导出通过", indices);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

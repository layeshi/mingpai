// Exercise the replay controls with saved V11 observations and their actual source MP4s.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

(async () => {
  const [base, jobs, predictions] = process.argv.slice(2);
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 390, height: 844 },
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(base);
    await page
      .locator("#version")
      .filter({ hasText: /V11|V12|V13|V14|V15|V16|V17/ })
      .waitFor();
    const checks = new Set();
    for (const clip of fs
      .readdirSync(jobs)
      .filter((k) => /^[0-9a-f]{16}$/.test(k))) {
      const pred = path.join(predictions, clip);
      assert.equal(
        JSON.parse(fs.readFileSync(path.join(pred, "receipt.json"))).profile,
        "v11",
      );
      const rows = fs
        .readFileSync(path.join(pred, "tracks.jsonl"), "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
      const keep = new Set();
      for (const row of rows) {
        for (const e of row.changes.filter((c) => c.kind === "discard")) {
          if (e.basis === "seat_review")
            [e.proposal_frame, ...e.vote_frames, row.frame].forEach((f) =>
              keep.add(f),
            );
          if (e.superseded_id != null)
            [e.superseded_frame, e.support_frame, row.frame].forEach((f) =>
              keep.add(f),
            );
        }
        for (const t of row.tiles.filter((t) => t.probe_frame != null)) {
          const update = rows
            .flatMap((r) => r.memory.updates)
            .find((u) => u.kind === "river_to_meld" && u.id === t.id);
          if (update)
            [
              update.origin_frame,
              t.probe_frame,
              row.frame,
              update.frame,
            ].forEach((f) => keep.add(f));
        }
        if (row.reviews.some((q) => q.reason === "unconfirmed_source"))
          keep.add(row.frame);
      }
      const indices = [...keep].sort((a, b) => a - b);
      if (!indices.length) continue;
      let next = 0;
      await page.route("**/read", (route) =>
        route.fulfill({
          json: {
            ...rows[indices[Math.min(next, indices.length - 1)]],
            duplicate: next++ >= indices.length,
            ms: 0,
            profile: "v11",
          },
        }),
      );
      await page.setInputFiles("#file", path.join(jobs, clip, "video.mp4"));
      await page
        .locator("#continuity")
        .filter({ hasText: "已跟踪 1 帧" })
        .waitFor();
      await page.click("#play");
      await page
        .locator("#continuity")
        .filter({ hasText: "已跟踪 " + indices.length + " 帧" })
        .waitFor();
      await page.click("#play");
      const before = await page
        .locator("#video")
        .evaluate((v) => v.currentTime);
      for (const [label, rx] of [
        ["复核座位", /帧支持/],
        ["复查小牌", /局部复查/],
        ["比较候选", /候选.*消失/],
        ["查看来源", /未计入弃牌/],
      ]) {
        const buttons = page.getByRole("button", { name: label, exact: true });
        for (const b of await buttons.all()) {
          await b.click();
          checks.add(label);
          await page.locator("#sourceCrop").waitFor();
          if (label === "查看来源")
            assert(!(await page.isVisible("#arrivalCrop")));
          else await page.locator("#arrivalCrop").waitFor();
          await page.getByText("查看整桌位置", { exact: true }).click();
          await page.locator("#firstDesk").waitFor();
          assert.equal(await page.isVisible("#lastDesk"), label !== "查看来源");
          const marks = await page
            .locator(".deskFrames canvas:visible")
            .evaluateAll((nodes) =>
              nodes.every((c) => {
                const pixels = c
                  .getContext("2d")
                  .getImageData(0, 0, c.width, c.height).data;
                let n = 0;
                for (let k = 0; k < pixels.length; k += 4)
                  if (
                    pixels[k] === 255 &&
                    pixels[k + 1] === 217 &&
                    pixels[k + 2] === 87
                  )
                    n++;
                return n > 25;
              }),
            );
          assert(marks);
          const text = await page.textContent("#source");
          assert.match(text, rx);
          assert.doesNotMatch(text, /undefined|无法读取/);
          if (label === "复核座位" && text.includes("右家改为左家"))
            checks.add("改判");
          if (label === "复核座位" && text.includes("复核后仍为对家"))
            checks.add("保留");
          assert.equal(
            await page.locator("#video").evaluate((v) => v.currentTime),
            before,
          );
          assert(
            await page.evaluate(
              () => document.documentElement.scrollWidth <= innerWidth,
            ),
          );
          if (process.env.REVIEW)
            await page.screenshot({
              path: path.join(process.env.REVIEW, "review-" + label + ".jpg"),
              fullPage: true,
            });
        }
      }
      assert.equal(
        await page.locator("#events li").count(),
        indices
          .flatMap((n) => rows[n].changes)
          .filter((e) => e.kind === "discard").length,
      );
      const [download] = await Promise.all([
        page.waitForEvent("download"),
        page.click("#export"),
      ]);
      const saved = fs
        .readFileSync(await download.path(), "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
      assert.deepEqual(
        saved.map((f) => f.frame),
        indices,
      );
      for (const f of saved) {
        assert.deepEqual(f.changes, rows[f.frame].changes);
        assert.deepEqual(f.reviews, rows[f.frame].reviews);
        assert.deepEqual(f.memory, rows[f.frame].memory);
      }
      await page.click("#clear");
      assert(!(await page.isVisible("#withheld")));
      assert.equal(
        await page.locator("#firstDesk").evaluate((c) => c.width),
        0,
      );
      assert.equal(await page.textContent("#events"), "");
      await page.unroute("**/read");
    }
    assert.deepEqual(
      checks,
      new Set(["复核座位", "复查小牌", "比较候选", "查看来源", "改判", "保留"]),
    );
    assert.deepEqual(errors, []);
    console.log(
      "V11 归档复核、未计入记录、双画面、清空和原样导出通过",
      Array.from(checks),
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

// Replay real V13 observations without touching the original player during review.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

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
    await page.locator("#version").filter({ hasText: "V13" }).waitFor();
    const cases = new Map([
      ["river_taken", ["核对移牌", /未确认同一张实体牌/]],
      ["hand_to_pack", ["手牌来源", /仅核对数量/]],
      ["pack_reacquired", ["核对换号", /同组同名牌/]],
      ["river_seat_kept", ["复核原座位", /沿用/]],
      ["same_spot", ["对照原位置", /重新入镜/]],
      ["paired_flips", ["核对翻牌", /相邻翻牌/]],
      ["successive_flips", ["核对翻牌", /接连翻牌/]],
      ["pan_landing", ["核对两帧", /读到牌面/]],
      ["masked_landing", ["核对两帧", /读到牌面/]],
      ["hand_reappeared", ["核对手牌移出", /从手牌移动到牌河/]],
    ]);
    const done = new Set();
    let inspected = 0;
    for (const clip of fs
      .readdirSync(jobs)
      .filter((k) => /^[0-9a-f]{16}$/.test(k))) {
      const dir = path.join(predictions, clip);
      assert.equal(
        JSON.parse(fs.readFileSync(path.join(dir, "receipt.json"))).profile,
        "v13",
      );
      const rows = fs
        .readFileSync(path.join(dir, "tracks.jsonl"), "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
      for (const row of rows) {
        for (const u of [
          ...row.memory.updates,
          ...row.reviews,
          ...row.changes,
        ]) {
          const kind = u.reason || u.basis || u.kind;
          if (!cases.has(kind) || done.has(kind)) continue;
          const [label, explanation] = cases.get(kind);
          const selected = new Set([0, row.frame]);
          for (const f of [
            u.prior?.frame,
            u.origin?.frame,
            u.arrival?.frame,
            u.support_frame,
            u.departure?.frame,
            u.departure?.held_frame,
            u.mask_frame,
          ]) {
            if (f != null) selected.add(f);
          }
          for (const ref of [u.removed || []].flat()) selected.add(ref.frame);
          if (u.pack)
            for (const t of row.memory.items.filter((t) => t.pack === u.pack))
              selected.add(t.frame);
          // One frame may withdraw a river and two hand copies. Keep
          // the sources of every update rendered alongside the chosen one.
          for (const n of selected) {
            const r = rows[n];
            for (const update of r.memory.updates) {
              for (const extra of [
                update.origin,
                update.arrival,
                update.observation,
                update.removed,
              ].flat()) {
                if (extra?.frame != null) selected.add(extra.frame);
              }
              if (update.pack) {
                for (const t of r.memory.items.filter(
                  (t) => t.pack === update.pack,
                ))
                  selected.add(t.frame);
              }
            }
            for (const note of r.reviews) {
              if (note.prior?.frame != null) selected.add(note.prior.frame);
            }
          }
          const frames = Array.from(selected).sort((a, b) => a - b);
          let n = 0;
          await page.route("**/read", (route) =>
            route.fulfill({
              json: {
                ...rows[frames[Math.min(n, frames.length - 1)]],
                duplicate: n++ >= frames.length,
                ms: 0,
                profile: "v13",
              },
            }),
          );
          await page.setInputFiles("#file", path.join(jobs, clip, "video.mp4"));
          const count = (k) =>
            page
              .locator("#continuity")
              .filter({ hasText: "已跟踪 " + k + " 帧" })
              .waitFor();
          await count(1);
          await page.click("#play");
          await count(frames.length);
          await page.click("#play");
          const time = () =>
            page.locator("#video").evaluate((v) => v.currentTime);
          const initial = await time();
          const buttons = page.getByRole("button", {
            name: new RegExp("^" + label + "( [0-9]+)?$"),
          });
          assert.ok(await buttons.count(), kind);
          if (kind === "hand_to_pack")
            assert.equal(await buttons.count(), u.removed.length);
          for (const b of await buttons.all()) {
            await b.click();
            await page.locator("#sourceCrop").waitFor();
            await page.locator("#arrivalCrop").waitFor();
            await page.locator("#deskView summary").click();
            await page.locator("#lastDesk").waitFor();
            assert.match(await page.textContent("#source"), explanation);
            assert.doesNotMatch(
              await page.textContent("body"),
              /暂时无法|超出当前回看范围|undefined|NaN/,
            );
            assert.equal(await time(), initial);
            inspected++;
          }
          assert.ok(
            await page.evaluate(
              () => document.documentElement.scrollWidth <= innerWidth,
            ),
          );
          if (process.env.REVIEW)
            await page.locator("#inventory").screenshot({
              path: path.join(process.env.REVIEW, kind + ".png"),
            });
          const [download] = await Promise.all([
            page.waitForEvent("download"),
            page.click("#export"),
          ]);
          const data = fs
            .readFileSync(await download.path(), "utf8")
            .trim()
            .split("\n")
            .map(JSON.parse);
          assert.deepEqual(
            data.map((d) => d.frame),
            frames,
          );
          for (const field of ["memory", "changes", "reviews"])
            assert.deepEqual(data.at(-1)[field], row[field]);
          done.add(kind);
          await page.click("#clear");
          for (const selector of [
            "#riverReview",
            "#updateList",
            "#events",
            "#source",
          ])
            assert.equal(await page.textContent(selector), "");
          assert.ok(await page.isHidden("#sourcePanel"));
          await page.unroute("**/read");
        }
      }
    }
    assert.deepEqual(done, new Set(cases.keys()));
    assert.deepEqual(errors, []);
    console.log(
      "V13",
      inspected,
      "次双画面核对，时间位置不变，导出与清空通过",
      [...done],
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

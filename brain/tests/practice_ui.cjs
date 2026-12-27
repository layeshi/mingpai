// UI-only replay of a recorded historical V17 stream. The separate end-to-end
// test drives the video through the actual local recognition service.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");
(async () => {
  const [base, video, archive] = process.argv.slice(2);
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1200, height: 900 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (r) => {
      if (r.url().startsWith("http") && !r.url().startsWith(base + "/"))
        errors.push(r.url());
    });
    await p.goto(base);
    await p.locator("#version").filter({ hasText: "V17" }).waitFor();
    await p.setInputFiles("#file", video);
    await p.locator("#continuity").filter({ hasText: "已跟踪 1 帧" }).waitFor();
    const rows = zlib
      .gunzipSync(fs.readFileSync(archive))
      .toString()
      .trim()
      .split("\n")
      .map(JSON.parse);
    const signals = rows.map((r) => ({
      profile: "v17",
      frame: r.frame,
      t_ms: r.t_ms,
      segment: r.segment,
      reset: r.reset,
      changes: r.changes,
      memory: { ...r.memory, items: r.memory.items.filter((t) => t.pack) },
      tiles: r.tiles.filter((t) => t.seat_pending),
    }));
    const inject = async (a, b) => {
      for (let i = a; i < b; i += 70) {
        const slice = signals.slice(i, Math.min(b, i + 70));
        await p.evaluate((seq) => {
          for (const r of seq) recordPractice(r);
        }, slice);
      }
    };
    // Use actual row evidence for the first paired claim.
    const Book = require("../vision/tiles/web/practice.js");
    const history = new Book();
    let stop = 0,
      claim,
      origin;
    for (const r of rows) {
      history.ingest(r);
      const q = history.replay();
      claim = q.items.find((e) => e.kind === "碰" && e.from);
      if (claim && !q.pending) {
        origin = q.items.find((e) => e.key === claim.from);
        stop = r.frame + 1;
        break;
      }
    }
    assert.ok(origin);
    await p.evaluate(() => {
      resetPractice();
      log = [];
    });
    await inject(0, stop);
    const refs = [rows[origin.ref.frame], rows[claim.ref.frame]];
    await p.evaluate((source) => {
      log = source;
    }, refs);
    const list = p.locator("#practiceList");
    const hint = p.locator("#practiceHint");
    const from = list.locator("li").filter({ hasText: "已取走" }).first();
    await list.getByText("对照来源", { exact: true }).first().click();
    await p.locator("#sourceCrop").waitFor();
    await p.locator("#arrivalCrop").waitFor();
    await p.locator("#deskView summary").click();
    await p.locator("#lastDesk").waitFor();
    const raw = await p.evaluate(() => JSON.stringify(practice.entries));
    await from.getByText("更正", { exact: true }).click();
    await p.selectOption(
      '#practiceEditor [aria-label="座位"]',
      String(claim.seat),
    );
    await p
      .locator("#practiceEditor")
      .getByText("保存并重算", { exact: true })
      .click();
    assert.match(await hint.textContent(), /已暂停/);
    assert.match(await list.textContent(), /来源与当前/);
    await p.click("#practiceUndo");
    assert.doesNotMatch(await hint.textContent(), /已暂停/);
    assert.equal(await p.evaluate(() => JSON.stringify(practice.entries)), raw);
    await p.click("#practiceRedo");
    assert.match(await hint.textContent(), /已暂停/);
    await p.click("#practiceUndo");
    await p.locator("#practice details summary").click();
    if (process.env.REVIEW)
      await p.locator("#practice").screenshot({
        path: path.join(process.env.REVIEW, "practice-desktop.png"),
      });
    await inject(stop, rows.length);
    await p.setViewportSize({ width: 390, height: 844 });
    await p.check("#practiceOnly");
    assert.ok(await p.locator("#practiceList li").count());
    await p
      .locator("#practiceList li")
      .filter({ hasText: "来源弃牌未确认" })
      .first()
      .getByText("更正", { exact: true })
      .click();
    assert.ok(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    if (process.env.REVIEW)
      await p.locator("#practice").screenshot({
        path: path.join(process.env.REVIEW, "practice-mobile.png"),
      });
    await p.getByText("取消", { exact: true }).click();
    const [download] = await Promise.all([
      p.waitForEvent("download"),
      p.click("#practiceSave"),
    ]);
    const book = JSON.parse(fs.readFileSync(await download.path(), "utf8"));
    assert.equal(
      book.result.pending,
      await p.locator("#practiceList li").count(),
    );
    assert.ok(book.observations.some((e) => e.type === "set"));
    await p.evaluate(() =>
      recordPractice({
        profile: "v17",
        reset: true,
        segment: 2,
        frame: 0,
        t_ms: 1,
        tiles: [],
        changes: [],
        memory: { updates: [] },
      }),
    );
    assert.equal(await p.locator("#practiceList li").count(), 1);
    assert.ok(await p.locator("#practiceUndo").isDisabled());
    assert.match(await hint.textContent(), /已暂停/);
    assert.doesNotMatch(await hint.textContent(), /本段牌河与副露/);
    await p.click("#clear");
    assert.ok(await p.locator("#practice").isHidden());
    assert.equal(await hint.textContent(), "");
    assert.deepEqual(errors, []);
    console.log(
      "V17 practice replay",
      rows.length,
      book.observations.length,
      "pending",
      book.result.pending,
      "correction, undo/redo, sources, mobile, export, reset passed",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

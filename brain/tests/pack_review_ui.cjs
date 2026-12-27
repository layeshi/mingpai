// Replay selected archived V12 observations against the original MP4 for source review.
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
      .filter({ hasText: /V12|V13|V14|V15|V16|V17/ })
      .waitFor();
    let inspected = 0;
    const decisions = new Set();
    const independent = process.argv.includes("--v12");
    for (const clip of fs
      .readdirSync(jobs)
      .filter((k) => /^[0-9a-f]{16}$/.test(k))) {
      const dir = path.join(predictions, clip);
      assert.equal(
        JSON.parse(fs.readFileSync(path.join(dir, "receipt.json"))).profile,
        "v12",
      );
      const rows = fs
        .readFileSync(path.join(dir, "tracks.jsonl"), "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
      if (independent) {
        const dispute = rows.find((r) =>
          r.memory.packs.some((g) => g.disputed),
        );
        const oldest = rows.findLast((r) =>
          r.memory.packs.some((g) => r.t_ms - g.ms > 30000),
        );
        const end = dispute || oldest;
        if (end) rows.splice(end.frame + 1);
      }
      const last = rows.at(-1);
      const packs = last.memory.packs;
      if (!packs.length) continue;
      const indices = new Set([0, last.frame]);
      for (const t of last.memory.items.filter((t) => t.pack)) {
        indices.add(t.frame);
        if (t.move) indices.add(t.move.frame);
      }
      for (const r of rows) {
        if (r.memory.updates.some((u) => u.kind.startsWith("pack_")))
          indices.add(r.frame);
        for (const e of r.changes) {
          if (!["after_claim", "interrupted_landing"].includes(e.basis))
            continue;
          decisions.add(e.basis);
          indices.add(e.support_frame);
          indices.add(r.frame);
          if (e.claim_frame != null) indices.add(e.claim_frame);
        }
      }
      const selected = [...indices].sort((a, b) => a - b);
      let next = 0;
      await page.route("**/read", (route) =>
        route.fulfill({
          json: {
            ...rows[selected[Math.min(next, selected.length - 1)]],
            duplicate: next++ >= selected.length,
            ms: 0,
            profile: "v12",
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
        .filter({ hasText: "已跟踪 " + selected.length + " 帧" })
        .waitFor();
      await page.click("#play");
      assert.equal(
        await page.locator("#memoryRows .pack").count(),
        packs.length,
      );
      assert.equal(
        await page.locator("#memoryRows button").count(),
        last.memory.items.length,
      );
      for (const pack of packs) {
        const group = page.locator(
          '#memoryRows [data-pack="' + pack.pack + '"]',
        );
        const buttons = group.getByRole("button");
        assert.equal(await buttons.count(), pack.ids.length);
        if (pack.disputed) {
          assert.match(
            await group.locator("small").textContent(),
            /读数有分歧/,
          );
          assert.match(await page.textContent("#updateList"), /新读数/);
          decisions.add("disputed");
        }
        if (
          pack.kind === "kong" &&
          rows.some((r) =>
            r.memory.updates.some(
              (u) => u.pack === pack.pack && u.kind === "pack_upgraded",
            ),
          )
        ) {
          const notes = await page.textContent("#updateList");
          assert.match(notes, /看清第四张，记为杠/);
          assert.doesNotMatch(notes, /补杠/);
          decisions.add("fourth");
        }
        if (last.t_ms - pack.ms > 30000) {
          decisions.add("aged");
          assert.match(
            await group.locator("small").textContent(),
            /上次核对距今/,
          );
          assert.equal(await group.locator(".past").count(), pack.ids.length);
        }
        for (const button of await buttons.all()) {
          await button.click();
          await page.locator("#sourceCrop").waitFor();
          assert.doesNotMatch(
            await page.textContent("#source"),
            /暂时无法|超出/,
          );
          inspected++;
        }
      }
      for (const [label, key] of [
        ["移牌后连续读到", "after_claim"],
        ["遮挡后换号", "interrupted_landing"],
      ]) {
        if (!rows.some((r) => r.changes.some((e) => e.basis === key))) continue;
        const li = page.locator("#events li").filter({ hasText: label });
        await li.first().getByRole("button", { name: "核对两帧" }).click();
        await page.locator("#arrivalCrop").waitFor();
        await page.locator("#sourceCrop").waitFor();
      }
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      if (process.env.REVIEW)
        await page.locator("#inventory").screenshot({
          path: path.join(process.env.REVIEW, "packs-" + clip + ".png"),
        });
      const [download] = await Promise.all([
        page.waitForEvent("download"),
        page.click("#export"),
      ]);
      const exported = fs
        .readFileSync(await download.path(), "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
      assert.deepEqual(
        exported.map((r) => r.frame),
        selected,
      );
      for (const r of exported) {
        assert.deepEqual(r.memory, rows[r.frame].memory);
        assert.deepEqual(r.changes, rows[r.frame].changes);
      }
      await page.click("#clear");
      assert.equal(await page.locator(".pack").count(), 0);
      assert(!(await page.isVisible("#sourcePanel")));
      await page.unroute("**/read");
    }
    assert.deepEqual(errors, []);
    assert.deepEqual(
      decisions,
      independent
        ? new Set(["aged", "fourth", "disputed"])
        : new Set(["after_claim", "interrupted_landing", "aged"]),
    );
    console.log("V12 已核对", inspected, "张副露原始画面、清空、窄屏与导出", [
      ...decisions,
    ]);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

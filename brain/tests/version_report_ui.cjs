const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const { pathToFileURL } = require("node:url");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    const root = path.resolve(process.argv[2]);
    const p = await b.newPage({ viewport: { width: 1240, height: 980 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (r) => {
      if (!r.url().startsWith("file:")) errors.push(r.url());
    });
    const verify = process.argv.includes("--v17");
    const recovery = verify || process.argv.includes("--v16");
    const previous = process.argv.includes("--previous");
    const open = () =>
      p.goto(
        pathToFileURL(
          path.join(root, previous ? "previous.html" : "index.html"),
        ).href,
      );
    await open();
    const summary = JSON.parse(
      fs.readFileSync(path.join(root, "current/summary.json"), "utf8"),
    );
    const buttons = p.locator("nav button");
    assert.equal(await buttons.count(), summary.games + 1);
    const rows = p.locator("tbody tr");
    const final = recovery || process.argv.includes("--v15c");
    const recheck = final || process.argv.includes("--v15b");
    const reconciled = recheck || process.argv.includes("--v15");
    const stays = reconciled || process.argv.includes("--v14");
    const moves = stays || process.argv.includes("--v13");
    const packs = moves || process.argv.includes("--v12");
    const settling = packs || process.argv.includes("--v11");
    const identity = settling || process.argv.includes("--v10");
    const claims = identity || process.argv.includes("--v09");
    const timing = claims || process.argv.includes("--v08");
    assert.equal(
      await rows.count(),
      identity ? 19 : claims ? 17 : timing ? 13 : 12,
    );
    if (claims) {
      assert.match(await rows.nth(identity ? 15 : 13).textContent(), /原牌河/);
      assert.match(await rows.last().textContent(), /换三张/);
      const reports = Array.from({ length: summary.games }, (_, i) =>
        JSON.parse(
          fs.readFileSync(
            path.join(root, "current", String(i + 1), "report.json"),
          ),
        ),
      );
      const calls = reports.flatMap((r) => r.state.claims);
      if (identity) {
        assert.match(await rows.nth(13).textContent(), /原编号/);
        assert.equal(
          await rows
            .nth(13)
            .locator("td")
            .nth(1)
            .locator("small")
            .textContent(),
          calls.filter((c) => c.identity_linked).length + " / " + calls.length,
        );
        assert.match(await rows.nth(14).textContent(), /四张/);
      }
      const both = calls.filter((c) => c.meld_complete && !c.extra_in_river);
      assert.equal(
        await rows
          .nth(identity ? 17 : 15)
          .locator("td")
          .nth(1)
          .locator("small")
          .textContent(),
        both.length + " / " + calls.length,
      );
    }
    if (timing) assert.match(await rows.nth(6).textContent(), /实际报出/);
    for (let i = 0; i <= summary.games; i++) {
      await buttons.nth(i).click();
      assert.equal(await buttons.nth(i).getAttribute("aria-pressed"), "true");
      assert.match(await rows.nth(5).textContent(), /可见弃牌记对/);
      if (settling) {
        const paired = await p.locator("#errors strong").textContent();
        assert.match(paired, /共同记对/);
        const label = await buttons.nth(i).textContent();
        const counts = new Map();
        for (const version of [previous ? "previous" : "baseline", "current"]) {
          for (let n = 1; n <= summary.games; n++) {
            const r = JSON.parse(
              fs.readFileSync(
                path.join(root, version, String(n), "report.json"),
              ),
            );
            if (i && !label.includes(String(r.seed))) continue;
            for (const item of r.discards.rows) {
              if (item.outcome !== "correct" || item.visibility !== "visible")
                continue;
              const k = [r.seed, item.ref.id, item.ref.time].join("/");
              counts.set(k, 1 + (counts.get(k) || 0));
            }
          }
        }
        const both = [...counts.values()].filter((n) => n === 2).length;
        if (both) assert.ok(paired.includes("共同记对 " + both + " 次"));
        else assert.match(paired, /无法对照/);
      }
      if (!i) {
        const expected =
          summary.discards.visible_correct + " / " + summary.discards.visible;
        assert.equal(
          await rows.nth(5).locator("td").nth(1).locator("small").textContent(),
          expected,
        );
        if (process.env.REVIEW)
          await p.screenshot({
            path: path.join(process.env.REVIEW, "comparison.jpg"),
            fullPage: true,
          });
      }
    }
    await p.setViewportSize({ width: 390, height: 844 });
    assert.ok(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    const versions = verify
      ? [previous ? "V16" : "V14", "V17"]
      : recovery
        ? [previous ? "V15C" : "V14", "V16"]
        : reconciled
          ? ["V14", final ? "V15C" : recheck ? "V15B" : "V15"]
          : stays
            ? ["V13", "V14"]
            : moves
              ? ["V12", "V13"]
              : packs
                ? ["V11", "V12"]
                : settling
                  ? ["V10", "V11"]
                  : identity
                    ? ["V09", "V10"]
                    : claims
                      ? ["V08", "V09"]
                      : timing
                        ? ["V07", "V08"]
                        : ["V06", "V07"];
    for (const label of versions) {
      await p.getByRole("link", { name: "回看 " + label }).click();
      await p.waitForFunction(
        () => document.querySelector("video")?.readyState >= 2,
      );
      assert.ok(await p.isVisible("#detail"));
      await open();
    }
    assert.deepEqual(errors, []);
    console.log("同盘对照通过，分盘、全批汇总、两个离线回看链接及窄屏均通过");
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

// Exercise the production page and C++ bridge. Input is an archived observation
// stream, or a local MP4 in --live mode for the end-to-end smoke test.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
(async () => {
  const [base, video, file, out] = process.argv.slice(2);
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 960 },
    });
    page.setDefaultTimeout(7000);
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("requestfailed", (r) => {
      if (["stylesheet", "script"].includes(r.resourceType()))
        errors.push(r.url() + " " + r.failure()?.errorText);
    });
    page.on("request", (r) => {
      if (r.url().startsWith("http") && !r.url().startsWith(base + "/"))
        errors.push(r.url());
    });
    await page.goto(base);
    assert.deepEqual(errors, []);
    assert.deepEqual(
      await page.evaluate(() =>
        Array.from(
          document.styleSheets,
          (s) => new URL(s.href).pathname,
        ).sort(),
      ),
      ["/teaching.css", "/tiles.css"],
    );
    await page.locator("#version").filter({ hasText: "V18" }).waitFor();
    await page.setInputFiles("#file", video);
    await page
      .locator("#continuity")
      .filter({ hasText: "已跟踪 1 帧" })
      .waitFor();
    const live = file === "--live";
    if (live) {
      await page.click("#play");
      await page.waitForFunction(
        () =>
          document.querySelector("#play").textContent === "连续识别" &&
          document.querySelector("#export").disabled === false,
        undefined,
        { timeout: 480000 },
      );
    } else {
      const rows = fs
        .readFileSync(file, "utf8")
        .trim()
        .split("\n")
        .map(JSON.parse);
      await page.evaluate(() => resetPractice());
      for (let i = 0; i < rows.length; i += 50)
        await page.evaluate(
          (slice) => {
            for (const r of slice) recordPractice({ ...r, profile: "v18" });
          },
          rows.slice(i, i + 50),
        );
    }
    const items = await page.locator("#turn option").allTextContents();
    async function exportBook() {
      const download = page.waitForEvent("download");
      await page.click("#practiceSave");
      const data = JSON.parse(fs.readFileSync(await (await download).path()));
      assert.equal(data.profile, "v18");
      assert.equal(
        data.revision,
        process.argv.includes("--v183")
          ? "18.3"
          : process.argv.includes("--v182")
            ? "18.2"
            : "18.1",
      );
      assert.equal(data.decisions.length, items.length);
      assert.equal(data.corrections, data.activity.edits);
      return data;
    }
    // Measure a fixed review task before deliberately exercising undo, stale
    // requests and other UI controls. Never count those tests as user edits.
    async function recordTask(index, edits) {
      const { activity, decisions, through } = await exportBook();
      assert.deepEqual(activity, { edits, active: edits, undo: 0, redo: 0 });
      const task = {
        input: live ? "mp4" : "observations",
        lastFrame: through.frame,
        located: decisions.length,
        turn: index + 1,
        source: decisions[index].frame,
        actual: decisions[index].actual,
        activity,
      };
      console.log("review task", JSON.stringify(task));
      if (out && !out.startsWith("--"))
        fs.writeFileSync(
          out + "-task.json",
          JSON.stringify(task, null, 2) + "\n",
        );
      return task;
    }
    console.log(items);
    assert.ok(items.length > 0 && !(await page.isDisabled("#turn")));
    if (process.argv.includes("--sc-1490708")) {
      // The wearer declared 万. The second discard was recovered from river reads.
      await page.selectOption("#rule", "sc-v1");
      await page.selectOption("#turn", { index: 1 });
      assert.ok((await page.inputValue("#lack")) === "");
      await page.check("#ordinary");
      assert.ok(await page.isDisabled("#compare"));
      await page.selectOption("#lack", "W");
      await page.check("#ordinary");
      const request = page.waitForRequest((r) => r.url().endsWith("/lesson"));
      await page.click("#compare");
      await page.locator("#lessonResult table").waitFor();
      const input = (await request).postDataJSON();
      assert.equal(input.rule, "sc-v1");
      assert.equal(input.missing, "W");
      assert.deepEqual(input.rivers[0], ["W5"]);
      assert.deepEqual(
        (
          await page
            .locator("#lessonResult tbody td:first-child")
            .allTextContents()
        )
          .map((s) => s.split(" ")[0])
          .sort(),
        ["1万", "4万"],
      );
      const task = await recordTask(1, 0);
      assert.equal(task.actual, "W1");
      await page.selectOption("#lack", "B");
      assert.equal(await page.innerText("#lessonResult"), "");
      assert.match(await page.innerText("#lessonStatus"), /不符合定缺/);
      await page.selectOption("#turn", { index: 4 });
      assert.match(await page.innerText("#lessonStatus"), /缺口/);
      assert.ok(await page.isDisabled("#compare"));
      assert.deepEqual(errors, []);
      console.log("四川本人定缺、牌河补记和顺序缺口检查通过");
      return;
    }
    await page.selectOption("#rule", "cs-v1");
    // Historical 1420435: in frame 290 the middle is still visible.
    // Frame 294 shows the newly arrived 2万 while the arm hides the middle.
    if (process.argv.includes("--correct-1420435")) {
      assert.equal(items.length, 3);
      await page.selectOption("#turn", { index: 2 });
      assert.match(await page.innerText("#lessonStatus"), /未找到/);
      await page.click("#showBefore");
      for (const f of [290, 294]) {
        await page.fill("#atFrame", String(f));
        await page.click("#previewFrame");
        await page.waitForFunction((t) => {
          const v = document.getElementById("beforeVideo");
          return v.readyState >= 2 && Math.abs(v.currentTime - t) < 0.01;
        }, f / 5);
      }
      await page.selectOption("#adjustKind", "hand");
      await page.fill(
        "#adjustTiles",
        "3万 5万 9万 1筒 1筒 6筒 8筒 8筒 9筒 7万 2万",
      );
      await page.click("#adjustForm button");
      await page.check("#ordinary");
      await page.click("#compare");
      await page.locator("#lessonResult table").waitFor();
      assert.match(await page.innerText("#lessonResult"), /6筒/);
      const task = await recordTask(2, 1);
      assert.equal(task.source, 294);
      assert.equal(task.actual, "B6");
      console.log(await page.innerText("#lessonResult strong"));
      await page.click("#practiceUndo");
      assert.equal(await page.innerText("#lessonResult"), "");
      assert.match(await page.innerText("#lessonStatus"), /未找到/);
      assert.deepEqual(errors, []);
      console.log("OK");
      return;
    }
    await page.selectOption("#turn", { index: 0 });
    await page.check("#ordinary");
    if (!(await page.isEnabled("#compare")))
      throw new Error(await page.innerText("#lessonStatus"));
    const request = page.waitForRequest((r) => r.url().endsWith("/lesson"));
    await page.click("#compare");
    const sent = (await request).postDataJSON();
    assert.deepEqual(Object.keys(sent).sort(), [
      "hand",
      "melds",
      "missing",
      "rivers",
      "rule",
    ]);
    await page.locator("#lessonResult table").waitFor();
    console.log(await page.innerText("#lessonResult strong"));
    assert.equal(
      await page.locator("#lessonResult tbody tr").count(),
      new Set(sent.hand).size,
    );
    await recordTask(0, 0);
    const second = items.length > 1;
    if (second && live) {
      for (let i = 1; i < items.length; i++) {
        await page.selectOption("#turn", { index: i });
        await page.check("#ordinary");
        if (await page.isEnabled("#compare")) {
          await page.click("#compare");
          await page.locator("#lessonResult table").waitFor();
          console.log(await page.innerText("#lessonResult strong"));
        } else console.log(await page.innerText("#lessonStatus"));
      }
    }
    if (out) await page.locator("#teaching").screenshot({ path: out + ".png" });
    await page.selectOption("#rule", "sc-v1");
    assert.equal(await page.innerText("#lessonResult"), "");
    assert.ok(await page.isDisabled("#compare"));
    await page.selectOption("#rule", "cs-v1");
    await page.click("#showBefore");
    await page.locator("#beforeVideo").waitFor();
    await page.waitForFunction(
      () => document.getElementById("beforeVideo").readyState >= 2,
    );
    if (!live) {
      await page.check("#ordinary");
      await page.click("#compare");
      await page.locator("#lessonResult table").waitFor();
      await page.fill("#adjustTiles", "2条");
      assert.equal(await page.innerText("#lessonResult"), "");
      await page.check("#ordinary");
      await page.click("#compare");
      await page.locator("#lessonResult table").waitFor();
      await page.click("#practiceList button:text-is('更正')");
      assert.equal(await page.innerText("#lessonResult"), "");
      await page.click("#practiceEditor button:text-is('保存并重算')");
      await page.click("#practiceUndo");
      assert.equal(await page.innerText("#lessonResult"), "");
      await page.selectOption("#turn", { index: 0 });
      await page.selectOption("#adjustKind", "hand");
      await page.click("#adjustForm button");
      assert.match(await page.innerText("#lessonAt"), /人工更正/);
      await page.click("#practiceUndo");
      assert.doesNotMatch(await page.innerText("#lessonAt"), /人工更正/);
      await page.selectOption("#adjustKind", "play");
      await page.fill("#adjustTiles", "9条");
      await page.click("#adjustForm button");
      assert.equal(
        await page.locator("#turn option").count(),
        items.length + 1,
      );
      await page.click("#practiceUndo");
      assert.equal(await page.locator("#turn option").count(), items.length);
      const data = await exportBook();
      assert.deepEqual(data.activity, {
        active: 0,
        edits: 3,
        undo: 3,
        redo: 0,
      });
      await page.check("#ordinary");
      let release, completed;
      const wait = new Promise((done) => (release = done));
      const delivered = new Promise((done) => (completed = done));
      await page.route("**/lesson", async (route) => {
        const result = await route.fetch();
        await wait;
        await route.fulfill({ response: result }).catch(() => {});
        completed();
      });
      const pending = page.waitForRequest((r) => r.url().endsWith("/lesson"));
      await page.click("#compare");
      await pending;
      await page.selectOption("#turn", { index: 1 });
      release();
      await delivered;
      await page.unroute("**/lesson");
      await page.evaluate(
        () => new Promise((done) => requestAnimationFrame(() => done())),
      );
      assert.equal(await page.innerText("#lessonResult"), "");
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForFunction(
        () =>
          window.innerWidth === 390 &&
          document.documentElement.scrollWidth <= 390,
      );
      assert.equal(await page.locator("#beforeVideo").isVisible(), false);
      if (out)
        await page
          .locator("#teaching")
          .screenshot({ path: out + "-mobile.png" });
      await page.check("#ordinary");
      await page.click("#compare");
      await page.locator("#lessonResult table").waitFor();
      assert.ok(
        await page.evaluate(() => document.documentElement.scrollWidth <= 390),
      );
      // Simulate expiry of the server session while reviewing an old frame.
      await page.evaluate(() =>
        recordPractice({
          profile: "v18",
          reset: true,
          segment: 2,
          t_ms: 120000,
          frame: 0,
          tiles: [],
          changes: [],
          memory: {
            items: [],
            updates: [],
            packs: [],
            turn: { state: "observing" },
          },
        }),
      );
      assert.equal(await page.innerText("#lessonResult"), "");
      assert.ok(await page.isDisabled("#turn"));
      assert.ok(await page.isDisabled("#practiceUndo"));
      assert.match(await page.innerText("#practiceHint"), /暂停/);
    }
    await page.click("#clear");
    assert.equal(await page.innerText("#lessonResult"), "");
    assert.equal(await page.locator("#turn").isDisabled(), true);
    assert.deepEqual(errors, []);
    console.log("OK");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

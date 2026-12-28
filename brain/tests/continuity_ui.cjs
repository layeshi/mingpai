// Fixed development recordings only. No unopened reference data enters the page.
const { chromium } = require("playwright");
const { pathToFileURL } = require("node:url");
const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");
const assert = require("node:assert/strict");
const [url, report, folder, out] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  const errors = [];
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 920 },
    });
    page.setDefaultTimeout(12000);
    page.on("pageerror", (e) => errors.push(e.message));
    const study = path.join(__dirname, "../evidence/vision-continuity");
    const read = (file) => JSON.parse(fs.readFileSync(path.join(study, file)));
    const games = read("new/games.json");
    const load = async (seed, f) => {
      const g = games.find((g) => g.seed === seed);
      const turn = g.turns.find((t) => t.frame === f);
      await page.goto(url);
      await page.setInputFiles(
        "#file",
        path.join(folder, g.group, g.clip, "video.mp4"),
      );
      await page
        .locator("#continuity")
        .filter({ hasText: "已跟踪 1 帧" })
        .waitFor();
      const rows = zlib
        .gunzipSync(
          fs.readFileSync(
            path.join(folder, "sealed/v182", g.clip, "tracks.jsonl.gz"),
          ),
        )
        .toString()
        .trim()
        .split("\n")
        .map(JSON.parse);
      await page.evaluate(() => resetPractice());
      for (let i = 0; i < rows.length; i += 40)
        await page.evaluate(
          (chunk) => {
            for (const r of chunk) practice.ingest(r);
          },
          rows.slice(i, i + 40),
        );
      await page.evaluate(() => renderPractice());
      await page.selectOption("#rule", g.rule + "-v1");
      if (g.rule === "sc") await page.selectOption("#lack", "T");
      await page.selectOption(
        "#turn",
        await page.evaluate(
          (f) => practice.plays().find((p) => p.frame === f).key,
          turn.reported,
        ),
      );
      assert.match(await page.innerText("#version"), /18\.3/);
      assert.equal(await page.evaluate(() => practice.export().edition), 3);
      if (turn.valid)
        assert.ok(
          (await page.innerText("#lessonAt")).includes(
            "第 " + turn.source + " 帧",
          ),
        );
      assert.equal(
        await page
          .locator("#turn option")
          .filter({ hasText: "可比较" })
          .count(),
        g.stats.v183.valid,
      );
    };
    const compare = async () => {
      await page.check("#ordinary");
      await page.click("#compare");
      await page.locator("#lessonResult table").waitFor();
    };
    const gone = async () => {
      assert.equal(await page.innerText("#lessonResult"), "");
      assert.ok(await page.isDisabled("#compare"));
    };
    await load(2151515, 371);
    await page.click("#seatSummary");
    const exit = page.locator("#exitHistory div").filter({ hasText: "292 帧" });
    await compare();
    await exit.getByText("回看", { exact: true }).click();
    await gone();
    assert.equal(await page.inputValue("#exitFrame"), "292");
    assert.equal(await page.inputValue("#winFrom"), "play-371");
    await exit.getByText("排除记录").click();
    await gone();
    assert.equal(
      await page.locator("#turn option").filter({ hasText: "可比较" }).count(),
      1,
    );
    await exit.getByText("回看", { exact: true }).click();
    await page.click("#exitForm button.primary");
    assert.match(await page.innerText("#lessonAt"), /含人工离场确认/);
    assert.equal(
      await page.locator("#turn option").filter({ hasText: "可比较" }).count(),
      3,
    );
    await compare();
    await page.click("#practiceUndo");
    await gone();
    await page.click("#practiceRedo");
    await gone();
    await compare();
    await page.selectOption("#rule", "cs-v1");
    await gone();
    assert.ok(await page.isHidden("#retirements"));
    await load(2160752, 227);
    assert.match(await page.innerText("#lessonAt"), /移出的两张/);
    await page.locator("#lessonPublic summary").click();
    await compare();
    await page.getByText("回看吃碰前 216 帧").click();
    await gone();
    assert.equal(await page.inputValue("#atFrame"), "216");
    await load(2121219, 234);
    await page.locator("#lessonPublic summary").click();
    await page.getByText("来源 185 帧", { exact: true }).click();
    assert.equal(await page.inputValue("#atFrame"), "185");
    await page.getByText("成组 206 帧", { exact: true }).click();
    assert.equal(await page.inputValue("#atFrame"), "206");
    await load(2191260, 600);
    await compare();
    await page.setViewportSize({ width: 390, height: 844 });
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= 390),
    );
    await page.locator("#teaching").screenshot({ path: out + "-mobile.png" });
    await page.setViewportSize({ width: 1280, height: 920 });
    await page.goto(pathToFileURL(report).href);
    for (const option of await page
      .locator("#study option")
      .evaluateAll((os) => os.map((o) => o.value))) {
      const [batch, stress] = option.split("-");
      const results =
        batch === "archive"
          ? read("safety/results/archive.json").results
          : read(batch + "/results.json");
      const totals = results[stress || "regular"];
      await page.selectOption("#study", option);
      for (const area of ["cs", "sc", "all"]) {
        await page.selectOption("#area", area);
        const { v182: a, v183: b } = totals[area];
        assert.ok(
          (await page.innerText("#coverage")).includes(
            "V18.2 " +
              a.valid +
              "/" +
              a.plays +
              " → V18.3 " +
              b.valid +
              "/" +
              b.plays,
          ),
        );
        assert.equal(await page.locator("#turns button").count(), b.plays);
        assert.equal(await page.locator("#extras button").count(), b.unmatched);
        const counts = (await page.locator("#misses button").allInnerTexts())
          .slice(0, 3)
          .map((label) => Number(label.split(" ").pop()));
        assert.equal(counts.reduce((x, y) => x + y), b.plays - b.valid);
      }
    }
    await page.selectOption("#study", "revision/holdout");
    for (const [label, count] of [
      ["公开牌有误", 16],
      ["仅手牌有误", 13],
      ["两者全对仍未比较", 19],
    ]) {
      const btn = page.getByRole("button", { name: label + " " + count });
      await btn.click();
      assert.equal(await page.locator("#turns button").count(), count);
      await btn.click();
      assert.equal(await page.locator("#turns button").count(), 79);
    }
    await page.selectOption("#study", "archive");
    await page.getByRole("button", { name: "其中安全修订拦截 2" }).click();
    assert.equal(await page.locator("#turns button").count(), 2);
    assert.match(await page.innerText("#detail"), /采用帧过晚/);
    await page.locator("#turns button").last().click();
    assert.match(await page.innerText("#detail"), /比较手牌有误/);
    await page.selectOption("#study", "archive-stress");
    assert.equal(await page.locator("#turns button").count(), 1);
    assert.match(await page.innerText("#detail"), /公开牌错误且未暂停/);
    await page.selectOption("#study", "new");
    assert.equal(await page.inputValue("#filter"), "all");
    await page.selectOption("#filter", "gain");
    assert.equal(await page.locator("#turns button").count(), 7);
    await page.locator("#turns button").filter({ hasText: "2160752" }).click();
    await page.getByRole("button", { name: "确认余牌 225 帧" }).click();
    await page.waitForFunction(() => {
      const v = document.getElementById("clip");
      return v.readyState >= 2 && Math.abs(v.currentTime - 45) < 0.01;
    });
    await page.screenshot({ path: out + "-report.png" });
    await page.selectOption("#filter", "loss");
    assert.equal(await page.locator("#turns button").count(), 0);
    assert.ok(await page.isHidden("#clip"));
    assert.deepEqual(errors, []);
    console.log("OK");
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

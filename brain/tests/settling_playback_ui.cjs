// End-to-end smoke test. The page decodes and uploads every sample to the local observer.
const { chromium } = require("playwright");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const path = require("node:path");
(async () => {
  const [base, video] = process.argv.slice(2);
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM,
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1220, height: 940 } });
    const errors = [];
    const responses = [];
    p.on("response", (r) => {
      if (r.url() === base + "/read" && r.request().headers()["x-session"]) {
        responses.push(
          r.json().then((t) => ({
            frame: t.frame,
            t_ms: t.t_ms,
            segment: t.segment,
            reset: t.reset,
          })),
        );
      }
    });
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("request", (r) => {
      if (r.url().startsWith("http") && !r.url().startsWith(base + "/"))
        errors.push(r.url());
    });
    await p.goto(base);
    await p
      .locator("#version")
      .filter({ hasText: /V11|V12|V13|V14|V15|V16|V17/ })
      .waitFor();
    await p.setInputFiles("#file", video);
    await p.locator("#continuity").filter({ hasText: "已跟踪 1 帧" }).waitFor();
    await p.selectOption("#sampling", "200");
    await p.click("#play");
    await p.waitForFunction(
      () => document.getElementById("play").textContent === "连续识别",
      undefined,
      { timeout: process.argv.includes("--v17") ? 1800000 : 900000 },
    );
    const duration = await p.locator("#video").evaluate((v) => v.duration);
    const [download] = await Promise.all([
      p.waitForEvent("download"),
      p.click("#export"),
    ]);
    const records = fs
      .readFileSync(await download.path(), "utf8")
      .trim()
      .split("\n")
      .map(JSON.parse);
    const events = records.flatMap((r) =>
      r.changes.filter((e) => e.kind === "discard"),
    );
    const samples = await Promise.all(responses);
    assert.equal(samples.length, Math.ceil((duration - 0.0005) * 5));
    for (let i = 0; i < samples.length; i++) {
      const x = samples[i];
      assert.equal(x.frame, i);
      assert.equal(x.t_ms, i * 200);
      assert(x.t_ms < duration * 1000);
      if (i > 0)
        assert.equal(x.segment, samples[i - 1].segment + Number(x.reset));
    }
    const first = Math.max(
      0,
      samples.findLastIndex((r) => r.reset),
      samples.length - 1200,
    );
    if (first > 0) assert.match(await p.textContent("#continuity"), /已分段/);
    assert.deepEqual(
      records.map(({ frame, t_ms, segment, reset }) => ({
        frame,
        t_ms,
        segment,
        reset,
      })),
      samples.slice(first),
    );
    for (const f of records) {
      assert.equal(
        f.profile,
        process.argv.includes("--v17")
          ? "v17"
          : process.argv.includes("--v16")
            ? "v16"
            : process.argv.includes("--v15c")
              ? "v15c"
              : process.argv.includes("--v15b")
                ? "v15b"
                : process.argv.includes("--v15")
                  ? "v15"
                  : process.argv.includes("--v14")
                    ? "v14"
                    : process.argv.includes("--v13")
                      ? "v13"
                      : process.argv.includes("--v12")
                        ? "v12"
                        : "v11",
      );
      for (const e of f.changes.filter((c) => c.kind === "discard"))
        assert.equal(e.reported_ms, f.t_ms);
    }
    assert.equal(await p.locator("#events li").count(), events.length);
    assert(!/undefined|NaN/.test(await p.textContent("body")));
    const research = p.locator("#events button");
    if (await research.count()) {
      await research.first().click();
      await p.locator("#sourceCrop").waitFor();
      await p.locator("#arrivalCrop").waitFor();
      await p.locator("#deskView summary").click();
      await p.locator("#lastDesk").waitFor();
      if (process.env.REVIEW)
        await p.screenshot({
          path: path.join(process.env.REVIEW, "playback.jpg"),
          fullPage: true,
        });
    }
    console.log(
      JSON.stringify({
        samples: samples.length,
        exported: records.length,
        first,
        duration,
        reported: events.length,
        reviews: records.flatMap((r) => r.reviews).map((r) => r.reason),
        moves: records
          .flatMap((r) => r.memory.updates)
          .filter((u) => u.kind === "river_to_meld").length,
        seats: events.filter((e) => e.basis === "seat_review").length,
        replaced: events.filter((e) => e.superseded_id != null).length,
      }),
    );
    if (process.env.REVIEW) {
      await download.saveAs(path.join(process.env.REVIEW, "playback.jsonl"));
      fs.writeFileSync(
        path.join(process.env.REVIEW, "playback-samples.json"),
        JSON.stringify(samples),
      );
    }
    if (process.argv.includes("--v17")) {
      const [saved] = await Promise.all([
        p.waitForEvent("download"),
        p.click("#practiceSave"),
      ]);
      const book = JSON.parse(fs.readFileSync(await saved.path(), "utf8"));
      assert.equal(book.profile, "v17");
      assert.equal(
        book.observations.filter((e) => e.type === "play").length,
        events.length,
      );
      if (process.env.REVIEW)
        await saved.saveAs(path.join(process.env.REVIEW, "practice.json"));
      console.log(
        "V17 牌谱",
        book.observations.length,
        "待核对",
        book.result.pending,
      );
    }
    await p.click("#clear");
    assert.equal(await p.textContent("#practiceList"), "");
    assert.equal(await p.textContent("#practiceHint"), "");
    assert.equal(await p.textContent("#events"), "");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

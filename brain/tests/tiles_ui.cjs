const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
(async () => {
  const b = await chromium.launch({ executablePath: process.env.CHROMIUM });
  try {
    const p = await b.newPage({ viewport: { width: 1360, height: 910 } });
    p.setDefaultTimeout(6000);
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    const base = process.argv[2] || "http://127.0.0.1:8779";
    const example = "brain/vision/tiles/web/example.jpg";
    await p.goto(base);
    const loaded = () =>
      p.locator("#status").filter({ hasText: "本机推理" }).waitFor();
    await loaded();
    assert.ok((await p.locator("#results button").count()) > 5);
    if (process.env.REVIEW)
      await p.screenshot({ path: path.join(process.env.REVIEW, "tiles.jpg") });
    await p.locator("#results button").first().click();
    await p.getByText(/检测分数/).waitFor();
    assert.ok(await p.isVisible("#crop"));
    await p.check("#backs");
    assert.ok((await p.getByText("牌背", { exact: true }).count()) > 2);
    const [download] = await Promise.all([
      p.waitForEvent("download"),
      p.click("#save"),
    ]);
    const json = JSON.parse(fs.readFileSync(await download.path()));
    assert.equal(json.size[0], 1152);
    assert.ok(json.tiles.every((t) => t.surface !== "back" || t.code === null));
    assert.ok(json.tiles.some((t) => t.surface === "back"));
    assert.ok(json.tiles.some((t) => t.code));
    assert.ok(json.tiles.every((t) => typeof t.border === "boolean"));
    assert.equal(await p.isVisible("#inventory"), false);
    assert.ok(
      (await p.textContent("#version")).includes(json.profile.toUpperCase()),
    );
    if (
      [
        "v07",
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
        "v18",
      ].includes(json.profile)
    ) {
      await p.click("#blue");
      await loaded();
      assert.ok(await p.isChecked("#backs"));
      const [blue] = await Promise.all([
        p.waitForEvent("download"),
        p.click("#save"),
      ]);
      const observation = JSON.parse(fs.readFileSync(await blue.path()));
      assert.equal(observation.profile, json.profile);
      assert.ok(
        observation.tiles.filter((t) => t.surface === "back").length >= 40,
      );
      assert.ok(observation.tiles.every((t) => !("hint" in t)));
      assert.ok(
        observation.tiles.every((t) => t.surface !== "back" || t.code === null),
      );
      if (process.env.REVIEW)
        await p.screenshot({ path: path.join(process.env.REVIEW, "blue.jpg") });
    }
    await p.click("#clear");
    assert.ok(await p.isDisabled("#save"));
    await p.setInputFiles("#file", example);
    await loaded();
    await p.setViewportSize({ width: 390, height: 844 });
    assert.ok(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
    );
    if (process.env.REVIEW)
      await p.screenshot({
        path: path.join(process.env.REVIEW, "mobile.jpg"),
        fullPage: true,
      });
    if (process.argv[3]) {
      await p.setInputFiles("#file", process.argv[3]);
      await p.locator("#play").waitFor();
      await loaded();
      await p.click("#play");
      await p.waitForFunction(
        () => document.getElementById("video").currentTime > 0.5,
      );
      await p.click("#play");
      await p.fill("#time", "2");
      await p.waitForFunction(() =>
        document.querySelector("#clock").textContent.startsWith("2.00"),
      );
      await loaded();
      await p.click("#clear");
      assert.equal(await p.locator("#results button").count(), 0);
      assert.ok(await p.isHidden("#controls"));
    }
    await p.setInputFiles("#file", {
      name: "broken.png",
      mimeType: "image/png",
      buffer: Buffer.from("invalid"),
    });
    await p.getByText("请选择可读取的图片或录像。").waitFor();
    await p.click("#demo");
    await loaded();
    assert.equal(
      (
        await p.request.post(base + "/read", {
          data: fs.readFileSync(example),
          headers: {
            Origin: "https://example.invalid",
            "Content-Type": "image/jpeg",
          },
        })
      ).status(),
      403,
    );
    assert.deepEqual(errors, []);
    console.log("Tile UI passed");
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

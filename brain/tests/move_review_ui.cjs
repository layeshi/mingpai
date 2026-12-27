// Replay archived observations without touching the original player during review.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

(async () => {
  const [base, jobs, predictions] = process.argv.slice(2);
  const recovery = process.argv.includes("--v16");
  const final = process.argv.includes("--v15c");
  const recheck = process.argv.includes("--v15b");
  const stress = process.argv.includes("--stress");
  const reconcile = process.argv.includes("--v15");
  const stays = process.argv.includes("--v14");
  const profile = recovery
    ? "v16"
    : final
      ? "v15c"
      : recheck
        ? "v15b"
        : reconcile
          ? "v15"
          : stays
            ? "v14"
            : "v13";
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
      .filter({ hasText: /V13|V14|V15|V16|V17/ })
      .waitFor();
    const cases = new Map(
      recovery
        ? [
            ["fourth_checked", ["对照第四张", /第四个位置/]],
            ["kong_pending", ["比较碰牌和候选", /第四张待核对/]],
            ["additional_set", ["核对两组位置", /没有共用/]],
            ["staggered_set", ["同框", /三个位置/]],
            ["chow_taken", ["查看原位和顺子", /吃进/]],
            ["paired_landing", ["区分两张同名牌", /以原位置/]],
            ["exchange_row", ["换牌前后", /整排手牌/]],
            ["edge_return", ["核对重新入镜", /重新看清/]],
            ["held_departure", ["查看离手和落点", /移入本人牌河/]],
          ]
        : final
          ? stress
            ? [["separate_groups", ["分开核对两组", /六张牌分别可见/]]]
            : [
                ["separate_row", ["比对两排位置", /明显间隔/]],
                ["brief_arrival", ["核对短暂停留", /未补报弃牌/]],
                ["edge_read", ["查看组外读数", /未补猜第四张/]],
                ["pending_hand_edge", ["看原手牌", /沿用先前读数/]],
                ["moving_seat", ["核对转头前位置", /画面转动前/]],
                ["returning_neighbour", ["核对相邻新牌", /同时可见/]],
              ]
          : recheck
            ? stress
              ? [
                  ["possible_take", ["对照前次弃牌", /正在被取走/]],
                  ["changed_read", ["核对遮挡后读数", /解除遮挡/]],
                  ["seat_after_turn", ["核对转头后落点", /连续两帧支持/]],
                ]
              : [
                  ["river_reaffirmed", ["复核原落点", /帧确认原座位/]],
                  ["group_arrival", ["查看接收方", /仅核对张数/]],
                  ["hand_arrival", ["复核手牌", /手牌数量/]],
                  ["count_increase", ["查看新增同名牌", /原牌与新增同名牌/]],
                  ["released_copy", ["对照手牌和落点", /手牌离开/]],
                  ["hand_pan", ["对照手牌和落点", /转头前手内/]],
                  ["old_pair", ["对照两张旧牌", /转头后未重复/]],
                  ["simultaneous_faces", ["核对翻牌", /两张牌先后翻开/]],
                  ["renewed_read", ["复核", /重现读数/]],
                ]
            : reconcile
              ? [
                  ["pack_overlap", ["比对副露与手牌", /排列重合/]],
                  ["source_vacated", ["查看取牌依据", /仅核对张数/]],
                  ["isolated_meld", ["查看同席位置", /距离和大小/]],
                  ["occupied_river", ["核对冲突读数", /原读数/]],
                  ["claim_seat", ["比对报出座位", /初始候选/]],
                  ["interrupted_read", ["核对两帧", /读到牌面/]],
                  ["carried_copy", ["核对两帧", /读到牌面/]],
                  ["simultaneous_faces", ["核对翻牌", /两张牌先后翻开/]],
                ]
              : stays
                ? [
                    ["river_retained", ["核对保留依据", /最后一次看清/]],
                    ["river_split", ["核对两张同名牌", /同一画面/]],
                    ["retry", ["核对手牌移出", /从手牌移动到牌河/]],
                    ["covered_arrival", ["查看遮挡", /未从牌背推断/]],
                    ["edge_landing", ["核对离手落点", /本人手牌与牌河/]],
                    ["separate_copies", ["核对离手落点", /本人手牌与牌河/]],
                    ["clear_spot", ["回看原桌面", /参照牌/]],
                  ]
                : [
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
                  ],
    );
    const done = new Set();
    let inspected = 0;
    for (const clip of fs
      .readdirSync(jobs)
      .filter((k) => /^[0-9a-f]{16}$/.test(k))) {
      const dir = path.join(predictions, clip);
      if (recovery && !fs.existsSync(path.join(dir, "receipt.json"))) continue;
      assert.equal(
        JSON.parse(fs.readFileSync(path.join(dir, "receipt.json"))).profile,
        profile,
      );
      const file = path.join(dir, "tracks.jsonl");
      const raw = fs.existsSync(file)
        ? fs.readFileSync(file, "utf8")
        : require("node:zlib")
            .gunzipSync(fs.readFileSync(file + ".gz"))
            .toString("utf8");
      const rows = raw.trim().split("\n").map(JSON.parse);
      for (const row of rows) {
        for (const u of [
          ...row.memory.updates,
          ...row.reviews,
          ...row.changes,
          ...row.tiles
            .filter(
              (t) =>
                t.renewed_read &&
                row.memory.items.some(
                  (x) => x.id === t.id && x.frame === row.frame,
                ),
            )
            .map((t) => ({
              kind: "renewed_read",
              id: t.id,
              ...t.renewed_read,
            })),
        ]) {
          const retry =
            u.kind === "discard" &&
            row.tiles.find((t) => t.id === u.id)?.landing_retry;
          const kind = retry
            ? "retry"
            : u.kind === "source_vacated"
              ? u.kind
              : u.reason || u.basis || u.kind;
          if (!cases.has(kind) || done.has(kind)) continue;
          const [label, explanation] = cases.get(kind);
          const selected = new Set([0, row.frame]);
          for (const f of [
            u.prior?.frame,
            u.observation?.frame,
            u.first_frame,
            ...(u.support || []).map((t) => t.frame),
            u.proposal_frame,
            u.transfer_frame,
            u.prior_frame,
            u.existing?.frame,
            ...(u.prior_frames || []),
            ...(u.held || []).map((t) => t.frame),
            u.reference_frame,
            ...(u.vote_frames || []),
            ...(u.arrivals || []).map((v) => v.frame),
            u.origin?.frame,
            u.arrival?.frame,
            u.support_frame,
            u.departure?.frame,
            u.departure?.held_frame,
            retry?.frame,
            retry?.held_frame,
            u.mask_frame,
            u.play_frame,
            u.next_frame,
            u.source?.frame,
            ...(u.reads || []),
            ...(u.empty_views || []).map((v) => v.first.frame),
          ]) {
            if (f != null) selected.add(f);
          }
          for (const ref of [
            u.removed || [],
            u.prior || [],
            u.occupied || [],
            u.pairs || [],
            u.proof?.origin || [],
          ].flat(2))
            if (ref.frame != null) selected.add(ref.frame);
          if (u.pack)
            for (const t of row.memory.items.filter((t) => t.pack === u.pack))
              selected.add(t.frame);
          // One frame may withdraw a river and two hand copies. Keep
          // the sources of every update rendered alongside the chosen one.
          for (const n of selected) {
            const r = rows[n];
            for (const update of r.memory.updates) {
              for (const extra of [
                update.prior,
                ...(update.occupied || []),
                ...(update.pairs || []).flat(),
                update.source,
                update.sibling,
                update.current,
                update.origin,
                update.arrival,
                update.observation,
                { frame: update.reference_frame },
                ...(update.arrivals || []),
                ...(update.support || []),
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
            for (const event of r.changes) {
              if (event.kind !== "discard") continue;
              const pending = r.tiles.find(
                (t) => t.id === event.id,
              )?.landing_retry;
              for (const n of [
                ...(event.vote_frames || []),
                pending?.held_frame,
                pending?.frame,
                event.departure?.held_frame,
                event.departure?.frame,
                event.origin?.frame,
                event.proof?.origin?.frame,
                event.existing?.frame,
                event.proposal_frame,
                event.prior_frame,
                ...(event.held || []).map((t) => t.frame),
                event.mask_frame,
                event.support_frame,
                ...(event.empty_views || []).map((v) => v.first.frame),
              ]) {
                if (n != null) selected.add(n);
              }
            }
            for (const note of r.reviews) {
              if (note.prior?.frame != null) selected.add(note.prior.frame);
              for (const prev of note.prior_frames || []) selected.add(prev);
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
                profile,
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
          if (kind === "river_retained") {
            const button = page.locator("#memoryRows .retained").first();
            assert.match(await button.textContent(), /保留/);
            await button.click();
            await page.locator("#sourceCrop").waitFor();
            assert.match(await page.textContent("#source"), /超过 30 秒/);
            await page
              .getByRole("button", { name: "看下一次出牌" })
              .first()
              .click();
            await page.locator("#arrivalCrop").waitFor();
            assert.match(await page.textContent("#source"), /随后/);
          }
          const buttons =
            kind === "renewed_read"
              ? page.locator("#memoryRows .renewed").first()
              : page.getByRole("button", {
                  name: new RegExp("^" + label + "( [0-9]+)?$"),
                });
          assert.ok(await buttons.count(), kind);
          if (kind === "hand_to_pack" || kind === "hand_arrival")
            assert.equal(await buttons.count(), u.removed.length);
          for (const b of await buttons.all()) {
            await b.click();
            await page.locator("#sourceCrop").waitFor();
            const single = kind === "pending_hand_edge";
            if (!single) await page.locator("#arrivalCrop").waitFor();
            await page.locator("#deskView summary").click();
            await page.locator(single ? "#firstDesk" : "#lastDesk").waitFor();
            assert.match(await page.textContent("#source"), explanation);
            if (["separate_groups", "separate_row"].includes(kind))
              assert.match(await page.textContent("#source"), /同帧不同位置/);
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
          for (const field of ["memory", "changes", "reviews", "tiles"])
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
      profile.toUpperCase(),
      inspected,
      "次画面核对，时间位置不变，导出与清空通过",
      [...done],
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});

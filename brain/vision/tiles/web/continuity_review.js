"use strict";

class ContinuityReview extends TurnReview {
  constructor(book) {
    super(book);
    $("version").textContent = "V18.3 · 本机识别";
    document.title = "明局 · V18.3 录像复盘";
    $("lessonTitle").textContent = "本人弃牌复盘 · V18.3";
  }

  // Populate the form only. The reviewer still has to check the image and
  // explicitly confirm. Sources are re-read after corrections and undo.
  locate(e) {
    if (running) pause();
    this.invalidate();
    $("exitFrame").value = e.frame;
    $("winner").value = e.seat;
    $("winKind").value = e.kind === "self" ? "self" : "hu";
    this.sources();
    if (e.from && [...$("winFrom").options].some((o) => o.value === e.from))
      $("winFrom").value = e.from;
    this.preview(e.frame);
    $("exitMessage").textContent =
      "已定位亮牌，请核对座位、方式与来源后再确认。";
  }
  reconcile(record) {
    super.reconcile(record);
    if (this.book.rule !== "sc-v1") return;
    const history = $("exitHistory");
    const visible = this.book.reveals.concat(
      this.book.exits.filter((e) => this.book.edits.get(e.key)?.accepted),
    );
    for (const [i, e] of visible.entries()) {
      const line = history.children[i];
      if (e.basis === "manual" || !line) continue;
      line.querySelector("button").onclick = () => this.locate(e);
      if (e.origin)
        line.append(
          practiceButton("回看来源", () => {
            const play = record.items.find((p) => p.key === e.from);
            if (play) this.preview(play.ref?.frame ?? play.frame);
          }),
        );
    }
    for (const e of this.book.previews) {
      if (
        record.exits.some((x) => x.seat === e.seat) ||
        this.book.reveals.some((x) => x.seat === e.seat)
      )
        continue;
      const play = record.items.find((x) => x.key === e.from);
      if (
        !play ||
        play.ignored ||
        play.taken ||
        play.pending ||
        play.seat !== e.origin.seat ||
        play.codes[0] !== e.origin.codes[0]
      )
        continue;
      const line = document.createElement("div");
      line.className = "practiceFields";
      line.textContent =
        "第 " +
        e.frame +
        " 帧 · " +
        sides[e.seat] +
        "亮牌待核对，尚未离场。此前 " +
        sides[play.seat] +
        "打出 " +
        showCodes(play.codes);
      line.append(
        practiceButton("回看来源", () =>
          this.preview(play.ref?.frame ?? play.frame),
        ),
        practiceButton("定位亮牌", () => this.locate(e)),
      );
      history.append(line);
    }
  }
  renderDecision() {
    super.renderDecision();
    const { at, play, record } = this.position();
    const proof = at?.turn?.proof;
    if (proof && !play?.correctedHand) {
      $("lessonAt").textContent += " · 已按吃碰前整手与移出的两张牌核对";
      $("beforeTable").append(
        practiceButton("回看吃碰前 " + proof.standing + " 帧", () =>
          this.preview(proof.standing),
        ),
      );
    }
    for (const e of record?.items || []) {
      const p = e.proof;
      if (
        !p ||
        !e.current ||
        e.pending ||
        e.ignored ||
        ![
          "short_transfer",
          "chow_reacquired",
          "paired_landing",
          "observed_triple",
          "chow_source",
        ].includes(p.basis)
      )
        continue;
      const from = record.items.find((x) => x.key === p.from);
      const line = document.createElement("div");
      line.className = "practiceFields";
      line.textContent =
        sides[e.seat] +
        " " +
        e.kind +
        " · " +
        sides[p.source] +
        "打出 " +
        showCodes([p.code]);
      const f = from.ref?.frame ?? from.frame;
      line.append(
        practiceButton(
          (p.basis === "chow_source" ? "入组 " : "来源 ") + f + " 帧",
          () => this.preview(f),
        ),
        practiceButton(
          (p.basis === "chow_source" ? "余牌核对 " : "成组 ") + p.frame + " 帧",
          () => this.preview(p.frame),
        ),
      );
      $("beforeTable").append(line);
    }
  }
}

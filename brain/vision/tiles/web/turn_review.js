"use strict";

class TurnReview extends Teaching {
  constructor(book) {
    super(book);
    $("version").textContent = "V18.2 · 本机识别";
    document.title = "明局 · V18.2 录像复盘";
    $("lessonTitle").textContent = "本人弃牌复盘 · V18.2";
    $("rule").onchange = () => {
      book.rule = $("rule").value;
      this.invalidate();
      if (book.current) renderPractice();
      else this.refresh();
    };
    $("exitForm").oninput = () => this.invalidate();
    $("retirements").ontoggle = () => {
      if ($("retirements").open) {
        if (running) pause();
        this.invalidate();
        this.sources();
      }
    };
    $("watchExit").onclick = () => {
      if ($("exitFrame").value) this.preview(Number($("exitFrame").value));
    };
    $("exitFrame").oninput =
      $("winKind").onchange =
      $("winner").onchange =
        () => this.sources();
    $("exitForm").onsubmit = (e) => {
      e.preventDefault();
      this.invalidate();
      try {
        if (running || task || book.rule !== "sc-v1")
          throw Error("请暂停识别，选择四川规则。");
        const frame = Number($("exitFrame").value);
        const kind = $("winKind").value;
        book.confirmExit(
          frame,
          Number($("winner").value),
          kind,
          kind === "hu" ? $("winFrom").value : undefined,
        );
        practiceChange("已按在场座位重算，可撤销。");
        $("exitMessage").textContent =
          "已从第 " + frame + " 帧起重算。请重新核对需要比较的局面。";
      } catch (error) {
        $("exitMessage").textContent = error.message;
      }
    };
  }
  reset() {
    super.reset();
    $("retirements").hidden = true;
    $("retirements").open = false;
    $("exitHistory").replaceChildren();
    $("exitForm").reset();
    $("winFrom").replaceChildren();
    $("exitMessage").textContent = "";
  }
  sources() {
    const at = this.book.frames.get(Number($("exitFrame").value));
    const hu = $("winKind").value === "hu";
    $("fromField").hidden = !hu;
    $("winFrom").disabled = !hu;
    const p = at && this.book.replay(at).items.findLast(action);
    const options = [new Option("请核对离场帧和来源", "")];
    if (
      p?.type === "play" &&
      !p.taken &&
      !p.pending &&
      p.frame < at.frame &&
      p.seat !== Number($("winner").value)
    )
      options.push(
        new Option(
          "第 " + p.frame + " 帧 · " + sides[p.seat] + " " + showCodes(p.codes),
          p.key,
        ),
      );
    $("winFrom").replaceChildren(...options);
    $("exitMessage").textContent = "";
  }
  reconcile(record) {
    super.reconcile(record);
    const enabled = this.book.rule === "sc-v1";
    $("retirements").hidden = !enabled;
    $("exitHistory").replaceChildren();
    if (!enabled) return;
    $("seatSummary").textContent =
      "四川和牌离场 · 当前在场 " +
      record.activeSeats.map((s) => sides[s]).join("、");
    $("exitFrame").max = this.book.last.frame;
    this.sources();
    for (const e of [...this.book.reveals, ...this.book.exits]) {
      const edit = this.book.edits.get(e.key);
      if (e.basis === "manual" && !edit?.accepted) continue;
      const line = document.createElement("div");
      line.className = "practiceFields";
      const prior = record.items.find((p) => p.key === e.from);
      const status = edit?.ignored
        ? "已排除"
        : !record.exits.some((x) => x.key === e.key)
          ? "待核对"
          : e.basis === "manual"
            ? "人工确认"
            : "连续亮牌";
      line.textContent =
        "第 " +
        e.frame +
        " 帧 · " +
        sides[e.seat] +
        " " +
        (e.kind === "self"
          ? "自摸"
          : prior
            ? "和" +
              sides[prior.seat] +
              showCodes(prior.codes) +
              "（第 " +
              prior.frame +
              " 帧）"
            : "亮牌") +
        " · " +
        status;
      line.append(
        practiceButton("回看", () => {
          this.preview(e.frame);
          $("exitFrame").value = e.frame;
          $("winner").value = e.seat;
          this.sources();
        }),
        practiceButton(edit?.ignored ? "恢复记录" : "排除记录", () => {
          pause();
          this.book.edit(e.key, { ignored: !edit?.ignored });
          practiceChange("离场记录已更新，可撤销。");
        }),
      );
      $("exitHistory").append(line);
    }
  }
  renderDecision() {
    super.renderDecision();
    const q = this.position().record;
    if (q && this.book.rule === "sc-v1") {
      $("lessonAt").textContent +=
        " · 当时在场 " + q.activeSeats.map((s) => sides[s]).join("、");
      if (q.exits.some((e) => e.basis === "manual"))
        $("lessonAt").textContent += " · 含人工离场确认";
    }
  }
}

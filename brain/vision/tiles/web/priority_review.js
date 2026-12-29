"use strict";

class PriorityReview extends ResumeReview {
  constructor(book) {
    super(book);
    this.strategy = document.createElement("p");
    this.strategy.id = "comparisonStrategy";
    $("rule").closest(".practiceFields").after(this.strategy);
    this.priority = document.createElement("section");
    this.priority.id = "priorityReview";
    this.priority.hidden = true;
    this.priority.setAttribute("aria-label", "优先核对");
    $("lessonBody").before(this.priority);
    this.skipped = new Set();
    this.missing = document.createElement("div");
    this.missing.id = "landingReview";
    $("adjust").before(this.missing);
    this.mode = "impact";
  }
  reset() {
    super.reset();
    this.skipped?.clear();
    this.missing?.replaceChildren();
    if (this.strategy) this.strategy.textContent = "";
    this.lastReview = null;
    if (this.priority) {
      this.priority.replaceChildren();
      this.priority.hidden = true;
    }
  }
  // The cross-turn card replaces the old, second first-pending prompt.
  firstPending() {}
  refresh() {
    super.refresh();
    this.strategy.textContent =
      {
        "cs-v1": "比较策略为 B10。长沙历史录像保留原规则。",
        "cs-v2":
          "比较策略为 B10。庄家、锁牌和过胡信息未完整核实，暂不使用 CS2。",
        "sc-v1": "比较策略为 B10。各家定缺和离场信息未完整核实，暂不使用 B15。",
      }[$("rule").value] || "";
    this.renderPriority();
    this.renderLandings();
  }
  renderLandings() {
    const box = this.missing;
    box.replaceChildren();
    if (running || !this.book.last) return;
    const plays = this.book.plays();
    for (const hint of this.book.landingHints) {
      if (
        plays.some((p) => p.id === hint.id || Math.abs(p.ms - hint.ms) <= 1500)
      )
        continue;
      const line = document.createElement("div");
      line.className = "practiceFields";
      line.textContent =
        seconds(hint.ms) +
        " · " +
        showCodes([hint.code]) +
        "离开手牌，落点不明，未自动记为弃牌。";
      line.append(
        practiceButton("核对落点", () => {
          if (running || task || !box.contains(line)) return;
          this.playRange({ start: hint.before, frame: hint.confirmed });
          $("adjustKind").value = "play";
          $("adjustSeat").value = "0";
          this.fill();
          $("adjustMessage").textContent =
            "请自行核对落点、帧号和牌面。无法确定时不要补记。";
        }),
      );
      box.append(line);
    }
  }
  renderPriority() {
    const box = this.priority;
    box.replaceChildren();
    box.hidden = true;
    const rule = $("rule").value,
      missing = $("lack").value;
    if (running || !this.book.last || !rule || (rule === "sc-v1" && !missing)) {
      this.lastReview = null;
      this.skipped.clear();
      return;
    }
    const book = this.book;
    const revision = [book.last.segment, book.last.frame, rule, missing].join(
      "/",
    );
    const ready = book
      .plays()
      .filter((p) => book.decision(p.key, rule, missing).view)
      .map((p) => p.key);
    const before = this.lastReview;
    const stamp = JSON.stringify(book.activity);
    const changed = before?.revision === revision && before.stamp !== stamp;
    if (before?.revision !== revision || changed) this.skipped.clear();
    this.lastReview = { ready, revision, stamp };
    const issues = rankReviews(book, rule, missing, this.mode);
    const target = issues.find((i) => !this.skipped.has(i.key));
    if (!issues.length && !changed) return;
    box.hidden = false;
    if (changed) {
      const { added, lost } = coverageChange(before.ready, ready);
      const line = document.createElement("div");
      line.setAttribute("role", "status");
      line.textContent =
        "本次重算 · 新增可比较 " +
        added +
        " 手 · 新暂停 " +
        lost +
        " 手 · 仍有 " +
        (book.plays().length - ready.length) +
        " 手待核对";
      if (book.undoStack.length)
        line.append(
          practiceButton("撤销这次更正", () => $("practiceUndo").click()),
        );
      box.append(line);
    }
    if (!issues.length) return;
    const title = document.createElement("div");
    title.className = "lessonHeader";
    const headline = document.createElement("b");
    headline.textContent = target
      ? "建议先核对 · " + seconds(book.frames.get(target.frame).ms)
      : "已暂时跳过所有疑点";
    const order = document.createElement("select");
    order.id = "reviewOrder";
    order.setAttribute("aria-label", "疑点排序");
    order.add(new Option("按影响手数", "impact"));
    order.add(new Option("按时间", "time"));
    order.value = this.mode;
    order.onchange = () => {
      this.mode = order.value;
      this.skipped.clear();
      this.renderPriority();
    };
    title.append(headline, order);
    box.append(title);
    if (!target) {
      box.append(
        practiceButton("重新查看", () => {
          this.skipped.clear();
          this.renderPriority();
        }),
      );
      return;
    }
    const message = document.createElement("p");
    message.textContent =
      target.reason +
      " · 关联 " +
      target.keys.length +
      " 手" +
      (target.sole
        ? "，其中 " + target.sole + " 手只发现这一处阻塞。"
        : "，另有疑点需要核对。") +
      "确认后会重新检查整手牌。";
    const actions = document.createElement("div");
    actions.className = "practiceFields";
    const current = () =>
      !running &&
      !task &&
      this.lastReview?.revision === revision &&
      JSON.stringify(book.activity) === stamp &&
      box.contains(actions);
    const review = () => {
      if (!current()) return;
      $("turn").value = target.play;
      this.select();
      if (target.type === "interval" || target.type === "gap")
        this.playRange(
          { start: target.start ?? target.frame, frame: target.frame },
          target.type === "gap",
        );
      else this.preview(target.frame);
    };
    const watch = practiceButton(
      target.type === "gap" ? "从开局回看" : "回看这一处",
      review,
    );
    watch.classList.add("primary");
    actions.append(watch);
    if (target.type === "gap" && rule === "sc-v1") {
      const confirm = practiceButton("确认开局至此无人出牌", () => {
        if (!current()) return;
        try {
          this.invalidate();
          book.confirmOpening(target.frame, book.last.segment);
          practiceChange("已核对开局。其他疑点仍需分别核对。");
        } catch (error) {
          $("lessonStatus").textContent = error.message;
        }
      });
      confirm.hidden = true;
      watch.onclick = () => {
        if (!current()) return;
        review();
        if (objectURL && !$("beforeVideo").hidden) confirm.hidden = false;
      };
      actions.append(confirm);
      message.textContent += " 仅当录像从开局开始、此前无人出牌时才能确认。";
    }
    if (["set", "check", "change"].includes(target.type)) {
      actions.append(
        practiceButton("定位并更正", () => {
          if (!current()) return;
          review();
          const rows = this.position().record?.items || [];
          const item = rows.find((x) => x.key === target.key && x.pending);
          if (item && book.ids.has(item.editKey ?? item.key)) {
            editPractice(item, rows);
            $("practiceEditor").scrollIntoView({ block: "nearest" });
          }
        }),
      );
    }
    actions.append(
      practiceButton("看不清，保留暂停", () => {
        if (!current()) return;
        this.skipped.add(target.key);
        this.invalidate();
        this.renderPriority();
      }),
    );
    box.append(message, actions);
  }
  renderDecision() {
    super.renderDecision();
    const { record } = this.position();
    for (const item of record?.items || []) {
      const proof = item.proof;
      if (
        !["witnessed_pickup", "separate_contributions", "direct_row"].includes(
          proof?.basis,
        ) ||
        item.pending ||
        item.ignored ||
        item.resolved
      )
        continue;
      const source = record.items.find((p) => p.key === proof.from);
      if (!source?.taken) continue;
      const line = document.createElement("div");
      line.className = "practiceFields";
      line.textContent =
        sides[proof.source] +
        "的" +
        showCodes([proof.code]) +
        "已计入" +
        sides[item.seat] +
        "副露";
      for (const [label, frame] of [
        ["弃牌", source.frame],
        ["取牌", proof.actionFrame],
        ["确认成组", proof.frame],
      ]) {
        if (label === "取牌" && frame === proof.frame) continue;
        line.append(
          practiceButton(label + " " + frame + " 帧", () =>
            this.preview(frame),
          ),
        );
      }
      $("beforeTable").append(line);
    }
  }
}

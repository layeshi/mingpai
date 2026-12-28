"use strict";

// Loaded only by the V18 viewer. ReplayBook owns the timeline and edits.
// The player showing a reference frame never seeks the recognition stream.
class Teaching {
  constructor(book) {
    this.book = book;
    this.epoch = 0;
    $("sampling").value = "200";
    $("version").textContent = "V18 · 本机识别";
    document.title = "明局 · V18.1 录像复盘";
    $("lessonTitle").textContent = "本人弃牌复盘 · V18.1";
    document.querySelector("h1").textContent = "录像复盘";
    document.querySelector(".tools p").textContent =
      "打开练习录像，从头连续识别。暂停后核对本人出牌，比较当时的打法。";
    this.checks = document.createElement("div");
    this.checks.id = "checks";
    $("practiceHint").after(this.checks);
    $("turn").onchange = () => this.select();
    for (const id of ["rule", "lack"]) $(id).onchange = () => this.refresh();
    $("ordinary").onchange = () => this.renderDecision();
    $("compare").onclick = () => this.compare();
    $("verifyRecord").onclick = () => {
      this.book.confirmRecord($("turn").value);
      practiceChange("已记录本次公开牌核对结果。");
    };
    $("showBefore").onclick = () => {
      const d = this.position();
      this.preview(d.at?.frame ?? this.previousFrame(d.play));
    };
    $("previewFrame").onclick = () => this.preview(Number($("atFrame").value));
    // Withdraw the previous comparison as soon as the reviewer starts
    // changing evidence, even if the replacement form is not submitted.
    for (const id of ["adjustForm", "practiceEditor", "atFrame"])
      $(id).addEventListener("input", () => this.invalidate());
    $("adjustKind").onchange = () => this.fill();
    $("adjustForm").onsubmit = (e) => {
      e.preventDefault();
      this.correct();
    };
    $("adjust").ontoggle = () => {
      if ($("adjust").open) {
        this.invalidate();
        if (running) pause();
        $("atFrame").value ||= this.book.last?.frame ?? "";
      }
    };
  }
  invalidate() {
    this.epoch++;
    this.request?.abort();
    this.request = null;
    $("lessonResult").replaceChildren();
    $("ordinary").checked = false;
    $("compare").disabled = true;
    $("lessonStatus").textContent = "";
  }
  reset() {
    this.invalidate();
    $("rule").value = $("lack").value = "";
    $("lackField").hidden = true;
    $("lessonBody").hidden = true;
    $("turn").replaceChildren(new Option("暂无记录", ""));
    $("turn").disabled = true;
    $("lessonTotal").textContent = "等待录像";
    $("lessonGuide").textContent = "从头连续识别，暂停后可选取本人弃牌。";
    $("adjust").open = false;
    $("adjustForm").reset();
    $("adjustSeat").hidden = false;
    $("atFrame").value = "";
    this.clearPreview();
    this.checks.replaceChildren();
    $("heldTiles").replaceChildren();
    $("beforeTable").replaceChildren();
    $("lessonAt").textContent = "";
  }
  clearPreview() {
    const media = $("beforeVideo");
    media.onloadedmetadata = null;
    media.hidden = true;
    media.removeAttribute("src");
    media.load();
    $("previewTime").textContent = $("adjustMessage").textContent = "";
  }
  previousFrame(play) {
    return [...this.book.frames.keys()].findLast(
      (i) => i < (play.ref?.frame ?? play.frame),
    );
  }
  preview(frame) {
    if (running) pause();
    this.clearPreview();
    this.invalidate();
    const at = this.book.frames.get(frame);
    $("adjust").open = true;
    if (!at || !objectURL) {
      $("adjustMessage").textContent = "本段没有该帧，请核对帧号。";
      return;
    }
    $("atFrame").value = frame;
    $("previewTime").textContent = seconds(at.ms);
    const media = $("beforeVideo");
    media.onloadedmetadata = () => {
      media.currentTime = at.ms / 1000;
    };
    media.src = objectURL;
    media.hidden = false;
    $("adjust").scrollIntoView({ block: "nearest" });
  }
  fill() {
    const kind = $("adjustKind").value;
    $("adjustSeat").hidden = kind === "hand";
    $("adjustTiles").value =
      kind === "hand" ? (this.position().hand || []).join(" ") : "";
  }
  correct() {
    try {
      const f = Number($("atFrame").value);
      if (!$("atFrame").value || !this.book.frames.has(f))
        throw Error("请填写本段帧号");
      const kind = $("adjustKind").value;
      const codes = $("adjustTiles")
        .value.trim()
        .toUpperCase()
        .split(/[、,，\s]+/)
        .map((c) =>
          c.replace(
            /^([1-9])([万筒条])$/,
            (_, rank, suit) => ({ 万: "W", 筒: "B", 条: "T" })[suit] + rank,
          ),
        );
      if (kind === "hand") this.book.correctHand($("turn").value, f, codes);
      else {
        if (kind === "play" ? codes.length !== 1 : !BaseBook.meld(codes))
          throw Error("请按所选动作输入弃牌或完整的吃碰杠组合。");
        this.book.supplement(f, Number($("adjustSeat").value), codes);
      }
      practiceChange("已保存，原始识别保持不变。");
      $("adjustMessage").textContent = "已重算。可在练习牌谱中撤销或更正来源。";
    } catch (e) {
      $("adjustMessage").textContent = e.message;
    }
  }
  static mismatch(d) {
    return (
      sides[d.seat] +
      zones[d.zone] +
      " · " +
      nameOf(d) +
      (d.delta > 0 ? " 牌谱少记 " : " 牌谱多记 ") +
      Math.abs(d.delta) +
      " 张"
    );
  }
  reconcile(record) {
    this.checks.replaceChildren();
    for (const d of record.differences) {
      const line = document.createElement("div");
      line.textContent = Teaching.mismatch(d);
      if (d.ref)
        line.append(
          practiceButton("看第 " + d.ref.frame + " 帧", () =>
            this.preview(d.ref.frame),
          ),
        );
      if (d.delta === 1 && d.zone === "river" && d.ref)
        line.append(
          practiceButton("核对补记", () => {
            this.preview(d.ref.frame);
            $("adjustKind").value = "play";
            this.fill();
            $("adjustSeat").value = d.seat;
            $("adjustTiles").value = nameOf(d);
          }),
        );
      if (d.key)
        line.append(
          practiceButton("更正记录", () =>
            editPractice(
              record.items.find((e) => e.key === d.key),
              record.items,
            ),
          ),
        );
      this.checks.append(line);
    }
    for (const e of record.items.filter(
      (e) =>
        e.rechecked && !e.ignored && !e.resolved && !this.book.edits.has(e.key),
    )) {
      const line = document.createElement("div");
      line.textContent =
        "座位复核 · " + showCodes(e.codes) + " 更新为" + sides[e.seat];
      line.append(
        practiceButton("原画面", () => this.preview(e.frame)),
        practiceButton("复核画面", () => this.preview(e.rechecked.frame)),
      );
      this.checks.append(line);
    }
    for (const g of record.gaps) {
      const line = document.createElement("div");
      line.textContent =
        g.reason + " · 第 " + g.start + " 至 " + g.frame + " 帧";
      line.append(practiceButton("回看", () => this.preview(g.start)));
      this.checks.append(line);
    }
  }
  refresh() {
    const plays = this.book.plays();
    const old = $("turn").value;
    const rule = $("rule").value,
      missing = $("lack").value;
    const ready = !running && rule && (rule !== "sc-v1" || missing);
    const eligible = ready
      ? plays.map((p) => !this.book.decision(p.key, rule, missing).blocked)
      : [];
    $("turn").replaceChildren(
      ...plays.map(
        (p, i) =>
          new Option(
            i +
              1 +
              " · " +
              seconds(p.ref?.ms ?? p.ms) +
              " · " +
              showCodes(p.codes) +
              (ready ? (eligible[i] ? " · 可比较" : " · 待核对") : ""),
            p.key,
          ),
      ),
    );
    if (!plays.length) $("turn").add(new Option("暂无记录", ""));
    if (plays.some((p) => p.key === old)) $("turn").value = old;
    $("turn").disabled = running || !plays.length;
    $("lessonTotal").textContent =
      (ready
        ? eligible.filter(Boolean).length + " / " + plays.length + " 次可比较"
        : plays.length + " 次出牌") +
      " · " +
      this.book.activity.edits +
      " 次更正";
    $("lessonGuide").textContent = running
      ? "正在连续识别，暂停后再比较。"
      : plays.length
        ? "按首次看见弃牌的时间排列。请核对出牌前画面和玩法。"
        : "尚未记录本人弃牌。请连续识别，或回看画面补记。";
    $("atFrame").max = this.book.last?.frame ?? 0;
    this.select();
  }
  position() {
    return this.book.decision(
      $("turn").value,
      $("rule").value,
      $("lack").value,
    );
  }
  select() {
    this.invalidate();
    this.clearPreview();
    $("lackField").hidden = $("rule").value !== "sc-v1";
    $("lessonBody").hidden = running || !$("turn").value;
    if (!$("lessonBody").hidden) {
      this.renderDecision();
      const d = this.position();
      $("atFrame").value = d.at?.frame ?? this.previousFrame(d.play) ?? "";
    }
    if ($("adjustKind").value === "hand") this.fill();
  }
  renderDecision() {
    const d = this.position();
    $("lessonResult").replaceChildren();
    $("lessonAt").textContent = d.at
      ? "第 " +
        d.at.frame +
        " 帧 · " +
        seconds(d.at.ms) +
        (d.play.correctedHand ? " · 人工更正" : " · 出牌前手牌")
      : "缺少确认画面";
    $("heldTiles").replaceChildren(
      ...(d.hand || [])
        .slice()
        .sort()
        .map((code) => {
          const span = document.createElement("span");
          span.textContent = nameOf({ code });
          if (code === d.actual) span.className = "actual";
          return span;
        }),
    );
    $("lessonPublic").hidden = !d.record;
    $("beforeTable").replaceChildren();
    if (d.record) {
      for (const [s, name] of sides.entries()) {
        const line = document.createElement("div");
        line.textContent =
          name +
          "　牌河 " +
          (showCodes(d.rivers[s]) || "—") +
          "　副露 " +
          (d.melds[s].map(showCodes).join(" / ") || "—");
        $("beforeTable").append(line);
      }
    }
    $("lessonStatus").textContent = d.blocked
      ? [
          "已暂停 · " + d.blocked,
          ...(d.record?.differences || []).map(Teaching.mismatch),
          ...(d.record?.gaps || []).map(
            (g) => "第 " + g.start + " 至 " + g.frame + " 帧 " + g.reason,
          ),
          ...(d.record?.items || [])
            .filter((e) => e.pending)
            .map((e) => "第 " + e.frame + " 帧 " + e.pending),
        ].join("。")
      : "实际打出 " +
        nameOf({ code: d.actual }) +
        "。只比较普通弃牌，不判断是否应该和牌或开杠。";
    $("verifyRecord").hidden = !d.confirmation;
    $("compare").disabled =
      !!d.blocked || !$("ordinary").checked || running || !!task;
    if (!$("ordinary").checked && this.request) this.invalidate();
  }
  async compare() {
    const d = this.position();
    if (!d.view || running || task || !$("ordinary").checked) return;
    const epoch = ++this.epoch;
    const controller = (this.request = new AbortController());
    $("compare").disabled = true;
    $("lessonResult").textContent = "正在本机比较…";
    try {
      const response = await fetch("/lesson", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(d.view),
        signal: controller.signal,
      });
      const data = await response.json();
      if (this.epoch !== epoch) return;
      if (!response.ok || !data.choices.some((c) => c.code === d.actual))
        throw Error(data.error || "实际弃牌不在合法候选中，请重新核对。");
      this.explain(data, d);
    } catch (error) {
      if (this.epoch === epoch)
        $("lessonResult").textContent = "已暂停 · " + error.message;
    } finally {
      if (this.epoch === epoch) {
        this.request = null;
        $("compare").disabled = false;
      }
    }
  }
  explain({ best, choices, rule, policy }, d) {
    const root = $("lessonResult");
    const unseen = (c) => Object.values(c.draws).reduce((n, k) => n + k, 0);
    const top = choices.find((c) => c.code === best),
      played = choices.find((c) => c.code === d.actual);
    const summary = document.createElement("strong");
    summary.textContent =
      best === d.actual
        ? "实际与建议一致 · 打 " + nameOf(top)
        : "实际打 " + nameOf(played) + "　建议打 " + nameOf(top);
    const reason = document.createElement("p");
    const describe = (c) =>
      "打" +
      nameOf(c) +
      "后结构向听 " +
      c.distance +
      "，" +
      (c.distance ? "改善牌形" : "常态可和") +
      "的未见牌 " +
      unseen(c) +
      " 张";
    reason.textContent =
      (rule === "sc-v1" && d.hand.some((c) => c[0] === d.view.missing)
        ? "定缺牌尚未打完，只能打缺门。"
        : "") +
      describe(played) +
      (best === d.actual ? "。" : "。" + describe(top) + "。");
    const alternative =
      best === d.actual
        ? choices
            .filter((c) => c !== played)
            .sort((a, b) => a.distance - b.distance || unseen(b) - unseen(a))[0]
        : top;
    if (alternative) {
      const other = nameOf(alternative);
      const delta = unseen(played) - unseen(alternative);
      if (played.distance === alternative.distance) {
        reason.textContent +=
          "与打" +
          other +
          "相比，向听数相同，" +
          (delta === 0
            ? "未见张数也相同。"
            : "实际打法" +
              (delta > 0 ? "多" : "少") +
              "保留 " +
              Math.abs(delta) +
              " 张未见进张。");
      } else {
        reason.textContent +=
          "与打" +
          other +
          "相比，实际打法的结构向听" +
          (played.distance < alternative.distance ? "低" : "高") +
          " " +
          Math.abs(played.distance - alternative.distance) +
          "。";
      }
    } else reason.textContent += "当时只有这一种合法弃牌。";
    const table = document.createElement("table");
    const header = table.createTHead().insertRow();
    for (const text of ["弃牌", "结构向听", "未见张数", "牌种 × 张数"]) {
      const th = document.createElement("th");
      th.textContent = text;
      header.append(th);
    }
    const body = table.createTBody();
    for (const c of new Set([top, played, alternative || top, ...choices])) {
      const tr = body.insertRow();
      if (c === top) tr.className = "best";
      tr.insertCell().textContent =
        nameOf(c) +
        (c === top ? " · 建议" : "") +
        (c === played ? " · 实际" : "");
      tr.insertCell().textContent = c.distance;
      tr.insertCell().textContent = unseen(c);
      tr.insertCell().textContent =
        Object.entries(c.draws)
          .map(([code, n]) => nameOf({ code }) + "×" + n)
          .join("、") || "无";
    }
    const note = document.createElement("p");
    note.textContent =
      policy +
      " · " +
      rule +
      "　按常规形和七对比较，兼顾搭子和牌型。结构向听为 0 时只列符合本规则的常态和牌。未见张数扣除了手牌与已记公开牌，可能包含他家暗牌，不能当作牌墙余量或和牌概率。";
    root.replaceChildren(summary, reason, table, note);
  }
}

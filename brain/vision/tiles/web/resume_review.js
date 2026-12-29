"use strict";
// Only the desktop reviewer can attest to what happened before tracking resumed.
// A rule change must not carry a Sichuan opening confirmation into another book.
class DesktopResumeBook extends ResumeBook {
  confirmOpening(frame, segment) {
    const gap = this.entries.find((e) => e.type === "gap");
    if (
      this.rule !== "sc-v1" ||
      !gap ||
      gap.frame !== frame ||
      this.last?.segment !== segment ||
      !this.frames.has(frame)
    )
      throw Error("起始画面已改变，请重新回看。");
    this.edit(gap.key, {
      checked: true,
      opening: { frame, segment, rule: this.rule },
    });
  }
  replay(at = this.current, raw = false, rule = this.rule) {
    const edits = this.edits,
      proof = edits.get("gap")?.opening;
    if (
      raw ||
      !proof ||
      (rule === proof.rule &&
        this.last?.segment === proof.segment &&
        this.frames.has(proof.frame))
    )
      return super.replay(at, raw, rule);
    this.edits = new Map(edits);
    this.edits.delete("gap");
    try {
      return super.replay(at, raw, rule);
    } finally {
      this.edits = edits;
    }
  }
}
class ResumeReview extends ContinuityReview {
  constructor(book) {
    super(book);
    this.profile = document.body.dataset.profile;
    const version =
      this.profile === "v184" ? "V18.4" : this.profile.toUpperCase();
    $("version").textContent = version + " · 本机识别";
    document.title = "明局 · " + version + " 录像复盘";
    $("lessonTitle").textContent = "本人弃牌复盘 · " + version;
    const picker = $("sampling");
    if (this.profile !== "v184") {
      picker.add(new Option("约 15 帧/秒", 1000 / 15));
      picker.add(new Option("约 30 帧/秒", 1000 / 30));
      picker.title = "按原片帧率选择，连续识别可慢于原速。旧基准为每秒 5 帧。";
    }
    this.helper = document.createElement("div");
    this.helper.id = "resumePanel";
    $("lessonGuide").after(this.helper);
    if (this.profile === "v20") {
      const panel = document.createElement("details");
      panel.id = "afterReview";
      const title = document.createElement("summary");
      title.textContent = "V20 · 对照多种可能的牌谱";
      this.trace = document.createElement("div");
      this.trace.textContent = "连续识别后查看平面配准和待核对项。";
      this.offline = document.createElement("div");
      this.offline.setAttribute("role", "status");
      this.after = practiceButton("查看事后还原（最近 300 帧）", () =>
        this.reconstruct(),
      );
      panel.append(title, this.trace, this.after, this.offline);
      this.helper.after(panel);
    }
  }
  invalidate() {
    super.invalidate();
    this.afterTask?.abort();
    if (this.offline) this.offline.replaceChildren();
  }
  reset() {
    super.reset();
    this.helper?.replaceChildren();
    if (this.trace) this.trace.textContent = "打开新录像后重新计算。";
  }
  observeEstimate(row) {
    if (!this.trace) return;
    this.offline.replaceChildren();
    const e = row.estimate;
    if (!e) {
      this.trace.textContent = "未取得当前画面的估计。";
      return;
    }
    this.trace.textContent =
      "第 " +
      row.frame +
      " 帧 · " +
      (e.registered ? "桌面已配准" : "等待稳定锚点") +
      " · " +
      e.branches +
      " 种候选 · " +
      e.ambiguous +
      " 处待核对。候选可能残留旧牌，权重只用于排序，未自动入账。";
    for (const [i, h] of (e.choices || []).entries()) {
      const line = document.createElement("p");
      const diff = h.changes
        .map(
          (c) =>
            (c.add ? "多" : "少") +
            sides[c.seat] +
            { hand: "手牌", river: "牌河", meld: "副露" }[c.zone] +
            showCodes([c.code]),
        )
        .join("，");
      line.textContent =
        "候选 " +
        (i + 1) +
        " · 权重 " +
        (100 * h.weight).toFixed(1) +
        "% · " +
        h.count +
        " 张" +
        (i > 0
          ? diff
            ? " · 相对候选 1 " + diff
            : " · 与候选 1 牌面相同"
          : "");
      this.trace.append(line);
    }
  }
  async reconstruct() {
    if (running) pause();
    this.invalidate();
    if (!session || !this.book.last) {
      this.offline.textContent = "请先连续识别一段录像。";
      return;
    }
    const id = session,
      epoch = this.epoch;
    const controller = (this.afterTask = new AbortController());
    this.offline.textContent = "正在复核已经看过的画面…";
    try {
      const res = await fetch("/after", {
        method: "POST",
        headers: { "X-Session": id, "Content-Type": "application/json" },
        signal: controller.signal,
      });
      if (!res.ok) throw Error();
      const data = await res.json();
      if (epoch !== this.epoch || session !== id) return;
      this.offline.textContent =
        "仅供事后回看 · 第 " +
        data.first +
        "–" +
        data.last +
        " 帧中有 " +
        data.changed +
        " 帧的估计发生变化。最多列出前 12 处，请核对原画面。不会改变出牌建议。";
      for (const item of data.examples) {
        const line = document.createElement("div");
        line.className = "practiceFields";
        line.textContent =
          "第 " +
          item.frame +
          " 帧 · " +
          item.changes
            .map(
              (c) =>
                (c.add ? "补入" : "移除") +
                sides[c.seat] +
                { hand: "手牌", river: "牌河", meld: "副露" }[c.zone] +
                showCodes([c.code]),
            )
            .join("，");
        line.append(practiceButton("回看", () => this.preview(item.frame)));
        this.offline.append(line);
      }
    } catch (err) {
      if (!controller.signal.aborted)
        this.offline.textContent = "本段已过期或无法还原，请重新连续识别。";
    }
  }
  select() {
    this.helper?.replaceChildren();
    super.select();
  }
  clearPreview() {
    const media = $("beforeVideo");
    media.ontimeupdate = null;
    media.pause();
    media.controls = false;
    super.clearPreview();
  }
  playRange(g, opening = false) {
    const start = this.book.frames.get(g.start);
    const end = this.book.frames.get(g.frame);
    if (!start || !end || !objectURL) return;
    this.preview(g.start);
    const media = $("beforeVideo");
    media.controls = true;
    media.onloadedmetadata = () => {
      media.currentTime = opening ? 0 : Math.max(0, start.ms / 1000 - 0.25);
      media.playbackRate = 0.75;
      media.play().catch(() => {
        if (!media.hidden)
          $("adjustMessage").textContent = "点播放键查看间隔。";
      });
    };
    media.ontimeupdate = () => {
      if (media.currentTime >= end.ms / 1000 + 0.25) {
        media.pause();
        media.ontimeupdate = null;
      }
    };
    $("previewTime").textContent =
      seconds(opening ? 0 : start.ms) +
      " 至 " +
      seconds(end.ms) +
      " · 请核对中间有没有吃碰杠或离场";
  }
  // Previewing a gap must leave its second endpoint and confirmation accessible.
  preview(frame) {
    super.preview(frame);
    if (!$("lessonBody").hidden) this.renderDecision();
  }
  reviewEvidence(d) {
    const end = d.at?.frame ?? this.previousFrame(d.play);
    if (end == null) return;
    const evidence = this.book.frames.get(end)?.turn?.review ?? [];
    for (const g of evidence) {
      if (g.frame > end) continue;
      const line = document.createElement("div");
      line.className = "practiceFields";
      const split = g.kind === "split_peng";
      line.textContent =
        sides[g.seat] +
        " · " +
        showCodes([g.code]) +
        (split
          ? "在转头前后分两次出现，疑似碰牌。"
          : "有四张相邻，分区仍待核对。") +
        "请回看，未自动入账。";
      const points = split
        ? [g.source.frame, ...g.witnesses]
        : [g.first, g.frame];
      for (const f of new Set(points)) {
        if (f <= end && this.book.frames.has(f))
          line.append(
            practiceButton(
              (f === g.source?.frame ? "来源 " : "回看 ") + f + " 帧",
              () => this.preview(f),
            ),
          );
      }
      this.helper.append(line);
    }
  }
  firstPending(d, rule, missing) {
    const q = d.record;
    const first = q.items
      .filter((e) => e.pending && !e.ignored && !e.resolved)
      .sort((a, b) => a.frame - b.frame)[0];
    if (!first) return;
    const segment = this.book.last.segment;
    const affected = this.book
      .plays()
      .filter((p) =>
        this.book
          .decision(p.key, rule, missing)
          .record?.items.some((x) => x.key === first.key && x.pending),
      );
    const line = document.createElement("div");
    line.className = "practiceFields";
    line.textContent =
      "先核对第 " +
      first.frame +
      " 帧 · " +
      first.pending +
      "。同一处影响 " +
      affected.length +
      " 手。";
    if (first.type === "gap") {
      line.append(
        practiceButton("从头回放到这里", () =>
          this.playRange({ start: first.frame, frame: first.frame }, true),
        ),
      );
      if (rule === "sc-v1" && missing) {
        line.append(
          "如果录像从中途开始，请保留暂停。",
          practiceButton("确认开局至此无人出牌", () => {
            if (
              running ||
              this.position().play?.key !== d.play.key ||
              $("rule").value !== rule ||
              $("lack").value !== missing
            )
              return;
            this.invalidate();
            try {
              this.book.confirmOpening(first.frame, segment);
              const restored = affected.filter(
                (p) => !this.book.decision(p.key, rule, missing).blocked,
              ).length;
              practiceChange(
                "已人工核对开局，恢复 " +
                  restored +
                  " 手。其他间隔仍需单独核对。可撤销。",
              );
            } catch (err) {
              $("lessonStatus").textContent = err.message;
            }
          }),
        );
      }
    } else {
      line.append(practiceButton("回看疑点", () => this.preview(first.frame)));
      if (!first.sourceOnly && this.book.ids.has(first.editKey ?? first.key)) {
        line.append(
          practiceButton("更正这一项", () => editPractice(first, q.items)),
        );
      }
    }
    this.helper.append(line);
  }
  renderDecision() {
    super.renderDecision();
    const d = this.position(),
      q = d.record;
    this.helper.replaceChildren();
    if (d.play) this.reviewEvidence(d);
    if (!d.at) {
      if (d.play) {
        $("lessonStatus").textContent +=
          "。未看清新摸牌或吃碰后的余牌。请回看手牌右侧，必要时用下方的手牌更正补录。";
        const until = d.play.ref ?? d.play;
        const frame = [...this.book.frames.values()].findLast(
          (f) =>
            f.frame < until.frame &&
            until.ms - f.ms <= 3500 &&
            f.turn?.edgeHint,
        );
        if (frame) {
          const hint = frame.turn.edgeHint;
          $("lessonStatus").append(
            practiceButton(
              "回看第 " +
                frame.frame +
                " 帧 · 边缘疑似" +
                showCodes([hint.proposed]),
              () => {
                this.preview(frame.frame);
                $("adjust").open = true;
                $("adjustKind").value = "hand";
                this.fill();
                $("atFrame").value = String(frame.frame);
                $("adjustTiles").value = hint.standing.join(" ") + " ";
                $("adjustMessage").textContent =
                  "只填入了其余手牌。请核对整手并亲自补上被挡的这张牌。";
              },
            ),
          );
        }
      }
      return;
    }

    for (const item of q?.items || []) {
      const proof = item.proof;
      if (
        !proof ||
        !["hand_difference", "witnessed_transfer"].includes(proof.basis)
      )
        continue;
      const line = document.createElement("div");
      line.className = "practiceFields";
      line.textContent =
        showCodes([proof.code]) +
        " · " +
        (proof.basis === "hand_difference"
          ? "通过余牌变化追认来源，未生成原手建议"
          : "碰牌前短暂出现的来源");
      for (const [text, f] of [
        ["回看来源", proof.ref.frame],
        ["查看成组", proof.setFrame],
        ...(proof.frame !== proof.setFrame ? [["证据齐全", proof.frame]] : []),
      ])
        line.append(practiceButton(text + " " + f, () => this.preview(f)));
      $("beforeTable").append(line);
    }
    if (!q) return;
    if (q.items.some((e) => e.type === "gap" && e.checked && e.opening))
      $("lessonAt").textContent += " · 含人工开局确认";
    const rule = $("rule").value,
      missing = $("lack").value;
    if (!rule || (rule === "sc-v1" && !missing)) return;
    this.firstPending(d, rule, missing);
    if (q.invalidOrder) return;
    for (const g of q.gaps.filter((g) => g.reason.startsWith("弃牌间隔较长"))) {
      const positions = () =>
        this.book.plays().map((p) => this.book.decision(p.key, rule, missing));
      const affected = positions().filter((x) =>
        x.record?.gaps.some(
          (h) =>
            h.start === g.start && h.frame === g.frame && h.reason === g.reason,
        ),
      );
      const line = document.createElement("div");
      line.className = "practiceFields";
      line.textContent =
        "第 " +
        g.start +
        "–" +
        g.frame +
        " 帧影响 " +
        affected.length +
        " 手。请看完整段，若漏记吃碰杠或离场，请先补记。";
      line.append(
        practiceButton("回放这段", () => this.playRange(g)),
        practiceButton("看起点", () => this.preview(g.start)),
        practiceButton("看终点", () => this.preview(g.frame)),
      );
      if (rule !== "sc-v1") {
        line.append("长沙请逐手核对副露与来源，确认只对本手生效。");
        this.helper.append(line);
        continue;
      }
      line.append(
        practiceButton("确认这段没有漏记", () => {
          if (
            running ||
            this.position().play?.key !== d.play.key ||
            $("rule").value !== rule ||
            $("lack").value !== missing
          )
            return;
          this.invalidate();
          try {
            this.book.confirmInterval(
              d.play.key,
              rule,
              missing,
              g.start,
              g.frame,
            );
            const restored = affected.filter(
              (x) =>
                x.blocked &&
                !this.book.decision(x.play.key, rule, missing).blocked,
            ).length;
            practiceChange(
              "已核对这一段，恢复 " + restored + " 手，其他疑点保留。可撤销。",
            );
          } catch (e) {
            $("lessonStatus").textContent = e.message;
          }
        }),
      );
      this.helper.append(line);
    }
    if (q.reviewedGaps?.length)
      $("lessonAt").textContent += " · 含人工间隔确认";
  }
}

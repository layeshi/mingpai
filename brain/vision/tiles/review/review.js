"use strict";
const el = (id) => document.getElementById(id);
const { games, summary } = JSON.parse(el("data").textContent);
const video = el("video");
const labels = {
  play_missed: "漏记",
  play_wrong_code: "错牌",
  play_wrong_seat: "错座",
  play_wrong_both: "牌座均错",
  play_unknown: "未知",
  play_extra: "多报",
  play_duplicate: "重复",
  play_order: "错序",
  play_review: "待核实",
  play_unseen: "未见正面",
  play_unseen_reported: "未见却报出",
  play_review_reported: "证据不足仍报出",
  play_correct: "记对",
  state: "局面差异",
  claim: "副露核对",
  wrong: "错认",
  miss: "漏框",
  rejected: "未报牌名",
  wrong_region: "区域或座位不符",
  unmatched: "无匹配标注",
  back_named: "牌背报出牌名",
  private_named: "他家手牌报出牌名",
  id_switch: "连续帧换号",
  lost_transfer: "跨区换号",
  lost_occluded: "遮挡后未接续",
  lost_offscreen: "出画后未接续",
};
const categories = ["弃牌", "局面", "追踪", "牌面"];
const groupOf = (k) =>
  k.startsWith("play_")
    ? 0
    : ["state", "claim"].includes(k)
      ? 1
      : k.startsWith("lost_") || k === "id_switch"
        ? 2
        : 3;
const create = (tag, text) => {
  const e = document.createElement(tag);
  e.textContent = text;
  return e;
};
const percent = (n, d) => (d ? (((n || 0) * 100) / d).toFixed(1) + "%" : "—");
const frac = (a, b) => (a || 0) + " / " + (b || 0);
const fmt = (t) =>
  Math.floor(t / 60) + ":" + String((t % 60).toFixed(1)).padStart(4, "0");
const rule = (g) => (g.rule === "cs" ? "长沙经典" : "四川血战");
function metrics(id, { vision: v, discards: d, state: s }) {
  const cards = [
    [
      "清晰牌面命中",
      percent(v.right, v.clear),
      frac(v.right, v.clear) + " 张次",
    ],
    [
      "可见弃牌记对",
      frac(d.visible_correct, d.visible),
      "共 " + d.total + " 次弃牌 · 报出 " + d.reported + " 次",
    ],
    ["跨区编号接续", frac(v.transfer_kept, v.transfers), "仅计两端均匹配的牌"],
    [
      "公开局面全对",
      frac(s.public_exact, s.public_points),
      "按座位核对牌河与副露",
    ],
  ];
  el(id).replaceChildren(
    ...cards.map(([label, value, note]) => {
      const item = create("div", "");
      item.className = "stat";
      item.append(
        create("span", label),
        create("b", value),
        create("span", note),
      );
      return item;
    }),
  );
}
el("batch").textContent =
  (summary.development ? "开发回归 · " : "合成") +
  (summary.full ? "整盘" : "片段") +
  " · " +
  summary.games +
  " 局 · " +
  summary.frames +
  " 帧";
metrics("all", summary);
const state = summary.state;
el("points").textContent =
  "非空检查点逐张全对的次数为本人手牌 " +
  frac(state.hand_exact, state.hand_points) +
  "、四家牌河 " +
  frac(state.river_exact, state.river_points) +
  "、四家副露 " +
  frac(state.meld_exact, state.meld_points) +
  "。本人手牌与公开局面同时全对 " +
  frac(state.exact, state.checkpoints) +
  " 次。";
el("more").textContent =
  "本批共 " +
  (summary.vision.miss || 0) +
  " 次清晰正面漏框、" +
  (summary.vision.rejected || 0) +
  " 次未报牌名、" +
  (summary.vision.wrong || 0) +
  " 次错认。弃牌中 " +
  (summary.discards.review || 0) +
  " 次待核，" +
  (summary.discards.unseen || 0) +
  " 次未见正面。";
let g,
  fps,
  group,
  rows = [],
  index = -1,
  frame = 0;
const batch = 30;
const current = () => rows[index];
function polygon(points, color, dash) {
  if (!points) return;
  const p = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
  p.setAttribute("points", points.map((a) => a.join(",")).join(" "));
  p.setAttribute("fill", "none");
  p.setAttribute("stroke", color);
  p.setAttribute("stroke-width", "2.5");
  p.setAttribute("vector-effect", "non-scaling-stroke");
  if (dash) p.setAttribute("stroke-dasharray", "5 4");
  el("marks").append(p);
}
function draw(f) {
  frame = f;
  el("stamp").textContent = fmt(f / fps) + " · #" + f;
  el("scrub").value = f;
  el("back").disabled = f === 0;
  el("next").disabled = f === g.frames - 1;
  el("marks").replaceChildren();
  const a = current();
  if (!a) return;
  if (a.frame === f) {
    polygon(a.refBox, "#45ffda");
    polygon(a.box, "#ff9b34", true);
  }
  if (a.reported === f) polygon(a.reportedBox, "#ff9b34", true);
}
function seek(f) {
  video.pause();
  draw(Math.max(0, Math.min(g.frames - 1, f)));
  video.currentTime = (frame + 0.25) / fps;
}
function tick() {
  if (video.paused) return;
  draw(Math.min(g.frames - 1, Math.floor(video.currentTime * fps)));
  requestAnimationFrame(tick);
}
video.onplay = () => {
  el("play").textContent = "暂停";
  requestAnimationFrame(tick);
};
video.onpause = () => {
  el("play").textContent = "播放";
};
video.onerror = () => {
  el("warning").hidden = false;
};
video.onended = () => draw(g.frames - 1);
el("scrub").oninput = (e) => seek(+e.target.value);
el("play").onclick = () =>
  video.paused
    ? video.play().catch((e) => {
        if (e.name !== "AbortError") el("warning").hidden = false;
      })
    : video.pause();
el("back").onclick = () => seek(frame - 1);
el("next").onclick = () => seek(frame + 1);
el("home").onclick = () => seek(current()?.frame ?? 0);
el("jump").onclick = () => seek(current().reported ?? current().previous);
function select(i, force = false) {
  const old = Math.floor(index / batch);
  index = i;
  const a = current(),
    page = Math.floor(index / batch);
  if (force || old !== page) {
    const list = el("items");
    list.replaceChildren();
    rows.slice(page * batch, (page + 1) * batch).forEach((r, j) => {
      const btn = create("button", "");
      btn.className = "item";
      const title = create(
        "strong",
        labels[r.kind] + (r.action ? " · " + r.action + "后" : ""),
      );
      if (r.kind === "play_correct") title.className = "ok";
      btn.append(
        create("time", fmt(r.frame / fps)),
        title,
        create("small", r.expected),
      );
      btn.onclick = () => select(page * batch + j);
      list.append(btn);
    });
    list.scrollTop = 0;
    if (!a) list.append(create("p", "这类没有需要复查的条目。"));
    el("page").textContent = a
      ? frac(page + 1, Math.ceil(rows.length / batch))
      : "—";
    el("prevPage").disabled = page <= 0;
    el("nextPage").disabled = (page + 1) * batch >= rows.length;
  }
  const list = el("items");
  Array.from(list.children).forEach((b, j) =>
    b.setAttribute("aria-current", j === i % batch),
  );
  el("home").disabled = !a;
  el("detail").hidden = !a;
  if (!a) return seek(0);
  const active = list.children[i % batch];
  const b = active.getBoundingClientRect(),
    rect = list.getBoundingClientRect();
  if (b.bottom > rect.bottom) list.scrollTop += b.bottom - rect.bottom;
  if (b.top < rect.top) list.scrollTop += b.top - rect.top;
  el("title").textContent =
    labels[a.kind] +
    (a.action ? " · " + a.action + "后" : "") +
    "　#" +
    a.frame +
    (a.track ? " · 编号 " + a.track : "");
  el("expected").textContent = a.expected;
  el("observed").textContent = a.observed;
  el("jump").hidden = a.reported == null && a.previous == null;
  el("jump").textContent = a.reported != null ? "看报出帧" : "看前次位置";
  seek(a.frame);
}
el("prevPage").onclick = () => select((Math.floor(index / batch) - 1) * batch);
el("nextPage").onclick = () => select((Math.floor(index / batch) + 1) * batch);
function filter() {
  rows = g.cases.filter(
    (a) =>
      groupOf(a.kind) === group &&
      (!el("kind").value || a.kind === el("kind").value),
  );
  el("count").textContent = rows.length + " 条";
  let i = group === 0 ? rows.findIndex((r) => r.kind !== "play_correct") : 0;
  select(Math.max(i, 0), true);
}
el("kind").onchange = filter;
function choose(i) {
  group = i;
  Array.from(el("groups").children).forEach((b, n) =>
    b.setAttribute("aria-pressed", i === n),
  );
  const counts = new Map();
  g.cases
    .filter((a) => groupOf(a.kind) === i)
    .forEach((a) => counts.set(a.kind, (counts.get(a.kind) || 0) + 1));
  el("kind").replaceChildren(new Option("全部结果", ""));
  for (const [k, label] of Object.entries(labels))
    if (counts.has(k))
      el("kind").add(new Option(label + " · " + counts.get(k), k));
  filter();
}
categories.forEach((text, i) => {
  const b = create("button", text);
  b.onclick = () => choose(i);
  el("groups").append(b);
});
function load(i) {
  video.pause();
  g = games[i];
  fps = g.format[2];
  el("meta").textContent =
    rule(g) +
    " · " +
    g.format[0] +
    " × " +
    g.format[1] +
    " · " +
    fps +
    " 帧/秒 · " +
    fmt(g.frames / fps);
  metrics("metrics", g);
  el("scrub").max = g.frames - 1;
  el("marks").setAttribute("viewBox", "0 0 " + g.format[0] + " " + g.format[1]);
  el("warning").hidden = true;
  video.src = i + 1 + "/video.mp4";
  video.load();
  choose(
    g.cases.length
      ? Math.min(
          ...[0, 1, 2, 3].filter((i) =>
            g.cases.some((a) => groupOf(a.kind) === i),
          ),
        )
      : 0,
  );
}
games.forEach((g, i) =>
  el("game").add(new Option(rule(g) + " · " + g.seed, i)),
);
el("game").onchange = (e) => load(+e.target.value);
window.onkeydown = (e) => {
  if (
    ["INPUT", "SELECT"].includes(e.target.nodeName) ||
    !e.key.startsWith("Arrow") ||
    e.altKey ||
    e.ctrlKey ||
    e.metaKey
  )
    return;
  e.preventDefault();
  if (e.key === "ArrowLeft" || e.key === "ArrowRight")
    return seek(frame + (e.key === "ArrowLeft" ? -1 : 1));
  const i = index + (e.key === "ArrowDown" ? 1 : -1);
  if (i >= 0 && i < rows.length) select(i);
};
load(0);

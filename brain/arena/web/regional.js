"use strict";
const $ = (id) => document.getElementById(id);
const seats = ["东", "南", "西", "北"];
const suits = "万筒条";
const ops = {
  PLAY: "打",
  HU: "和",
  PASS: "过",
  SWAP: "换出",
  LACK: "定缺",
  SHOW: "起手亮牌",
  CHI: "吃（中张）",
  PENG: "碰",
  OPEN: "开杠",
  BU: "补张",
  GANG: "杠",
  TAKE: "要海底",
};
const phases = {
  DRAW: "摸牌",
  PLAY: "响应弃牌",
  DISCARD: "吃碰后弃牌",
  START: "起手",
  SEA: "海底漫游",
  BLOOM: "杠上开花",
  CANNON: "杠上炮",
  ROB: "抢杠",
  LACK: "定缺",
  SWAP: "换三张",
};
const names = { B10: "B10", ONNX: "川麻 ONNX", record: "导入牌谱" };
const kinds = {
  ai: "AI 对局",
  simulation: "模拟对局",
  human: "真人对局",
  mixed: "人机对局",
};
const tile = (t) => String((t % 9) + 1) + suits[Math.floor(t / 9)];
const action = (a) =>
  a
    .split(" ")
    .map((x) => ops[x] || (x[1] || "") + suits["WBT".indexOf(x[0])])
    .join(" ");
const percent = (n) => (100 * n).toFixed(2) + "%";
const signed = (n) => (Number(n) > 0 ? "+" : "") + n;
let catalog = [],
  data,
  game,
  steps,
  index,
  request = 0;
function element(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
async function read(path) {
  const res = await fetch("/api/regional" + path);
  const payload = await res.json();
  if (!res.ok) throw Error(payload.error);
  return payload;
}
function fail(err) {
  $("result").hidden = true;
  $("invalid").textContent = err.message;
}
function filter() {
  $("example").href = "/api/regional-example?rule=" + $("rule").value;
  $("example").download = $("rule").value + ".json";
  $("file").value = "";
  const rows = catalog.filter((r) => r.rule === $("rule").value);
  $("report").replaceChildren(
    ...rows.map((r) => new Option(r.name + " · " + names[r.reference], r.name)),
  );
  load();
}
async function load(upload) {
  const id = ++request;
  $("report").querySelector('option[value="upload"]')?.remove();
  $("result").hidden = true;
  $("origin").textContent = $("note").textContent = "";
  $("invalid").textContent = catalog
    .filter((r) => r.error)
    .map((r) => r.name + " " + r.error)
    .join("；");
  try {
    if (!upload && !$("report").value) throw Error("没有通过校验的评测记录");
    let report;
    if (upload) {
      $("report").selectedIndex = -1;
      if (upload.size > 65536) throw Error("单盘文件不得超过 64 KB");
      let record;
      try {
        record = JSON.parse(await upload.text());
      } catch {
        throw Error("请选择只含一盘的 JSON 文件");
      }
      const res = await fetch("/api/regional-review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rule: $("rule").value, record }),
      });
      report = await res.json();
      if (!res.ok) throw Error(report.error);
      if (id === request) {
        $("report").add(new Option("本次导入", "upload", false, true));
        $("report").selectedOptions[0].disabled = true;
      }
    } else
      report = await read("?name=" + encodeURIComponent($("report").value));
    if (id !== request) return;
    data = report;
    const s = data.summary,
      title = names[data.reference];
    $("origin").textContent = s
      ? s.walls +
        " 副新牌墙，轮换四座，共 " +
        s.games +
        " 盘。三位对手均为明局固定规则策略。" +
        (data.reference === "ONNX"
          ? "四川外部模型按明局桌规运行。"
          : "本地策略对照。")
      : "导入已结束的牌局，按每个决策时点的玩家视角重放。";
    $("note").textContent =
      (data.native?.first || "按明局桌规核对。") +
      " " +
      (data.native?.stop
        ? "源记录可核对 " +
          data.native.prefix.length +
          " 次选择。停止原因为" +
          data.native.stop +
          "。"
        : "") +
      "模拟重打与原平台成绩分开。";
    const panel = $("summary");
    panel.replaceChildren();
    if (s) {
      panel.append(
        element("small", "每盘净得分差　/　B11 减 " + title),
        element("h2", signed(s.mean.toFixed(3)) + " 分"),
        element(
          "p",
          "95% 区间 [" +
            (s.ci ? s.ci.map((x) => x.toFixed(3)).join(", ") : "未估计") +
            "] · " +
            s.verdict,
        ),
      );
      for (const values of [
        ["策略", "净得分", "和牌率", "放铳率"],
        ...[
          [s.a, "B11"],
          [s.b, title],
        ].map(([r, name]) => [
          name,
          r.net.toFixed(3),
          percent(r.win),
          percent(r.loss),
        ]),
      ]) {
        const row = element("div", "", "metrics");
        row.append(...values.map((v) => element("span", v)));
        panel.append(row);
      }
    } else
      panel.append(
        element("h2", "原局盲测 · " + data.cases.length + " 盘"),
        element("p", "未做同墙对照，无法判断牌力差异。"),
      );
    $("game").replaceChildren(
      ...data.cases.map(
        (g, i) => new Option(g.label || g.origin + " · " + g.id, i),
      ),
    );
    $("game").selectedIndex = data.cases.length > 1 && s ? 1 : 0;
    $("result").hidden = false;
    chooseGame();
  } catch (err) {
    if (id === request) fail(err);
  }
}
function chooseGame() {
  game = data.cases[+$("game").value];
  $("reviewer").textContent = "明局 " + (game.reviewer || "B11");
  $("sample").textContent =
    game.version + " / " + kinds[game.kind] + " · " + game.id;
  $("seat").replaceChildren(...seats.map((s, i) => new Option(s + "座", i)));
  $("seat").value = game.focus ?? 0;
  chooseSeat();
}
function chooseSeat() {
  steps = game.views[+$("seat").value];
  const at = steps.findIndex((v) => v.actual !== v.brain);
  $("first").disabled = at < 0;
  $("first").onclick = () => render(at);
  render(Math.max(0, at));
}
function render(i) {
  index = i;
  const v = steps[i];
  $("branch").textContent = "";
  $("hand").replaceChildren();
  for (const id of ["prev", "next", "fork"]) $(id).disabled = true;
  for (const id of [
    "context",
    "actual",
    "choice",
    "original",
    "why",
    "legal",
    "legalCount",
    "match",
  ])
    $(id).textContent = "";
  if (!v) {
    $("where").textContent = "该座位没有可选决策";
    return;
  }
  $("where").textContent =
    i +
    1 +
    " / " +
    steps.length +
    "　" +
    phases[v.phase] +
    " · 余 " +
    v.left +
    " 张";
  Array.from(v.hand).forEach((count, t) => {
    for (let j = 0; j < Number(count); j++) {
      const el = element(
        "span",
        (t % 9) + 1,
        "tile " + "WBT"[Math.floor(t / 9)],
      );
      el.append(element("small", suits[Math.floor(t / 9)]));
      $("hand").append(el);
    }
  });
  const info = [];
  if (v.tile >= 0)
    info.push(
      seats[v.actor] +
        "座" +
        ({ DRAW: "摸入", PLAY: "打出", ROB: "补杠" }[v.phase] || "") +
        tile(v.tile),
    );
  if (v.lack[v.seat] >= 0) info.push("定缺" + suits[v.lack[v.seat]]);
  v.packs.forEach((row, s) =>
    row.forEach(([kind, t]) =>
      info.push(seats[s] + ["", "吃（中张）", "碰", "杠"][kind] + tile(t)),
    ),
  );
  v.out.forEach((out, s) => {
    if (out) info.push(seats[s] + "座已和");
  });
  $("context").textContent = info.join(" · ");
  $("original").textContent =
    "原选择" +
    (data.summary
      ? " · " + (v.seat === game.focus ? names[data.reference] : "固定规则策略")
      : "");
  $("actual").textContent = action(v.actual);
  $("choice").textContent = action(v.brain);
  $("why").textContent =
    {
      rule: "依照和牌或亮牌规则",
      "short-suit": "优先处理较短的花色",
      replacement: "优先补摸",
    }[v.reason] || v.reason;
  $("legalCount").textContent = "查看 " + v.legal.length + " 个合法动作";
  $("legal").textContent = v.legal.map(action).join("、");
  $("prev").disabled = !i;
  $("next").disabled = i === steps.length - 1;
  $("fork").disabled = v.branch === undefined;
  $("fork").onclick = () => {
    $("branch").textContent =
      "原局净得分 " +
      signed(game.scores[v.seat]) +
      " 分，" + (game.reviewer || "B11") + " 从首次分歧接管后 " +
      signed(v.branch) +
      " 分。后续三家由固定策略重新决策，分差包含后续打法的影响。";
  };
  $("match").textContent =
    "本座 " +
    steps.filter((x) => x.actual === x.brain).length +
    " / " +
    steps.length +
    " 次选择相同。已排除唯一合法动作。仅首次分歧提供接管结果。";
}
$("prev").onclick = () => render(index - 1);
$("next").onclick = () => render(index + 1);
$("reset").onclick = () => render(0);
$("seat").onchange = chooseSeat;
$("game").onchange = chooseGame;
$("rule").onchange = filter;
$("report").onchange = () => load();
$("read").onclick = async () => {
  const file = $("file").files[0];
  if (!file) {
    $("invalid").textContent = "请先选择一份 JSON 牌谱。";
    return;
  }
  $("read").disabled = true;
  try {
    await load(file);
  } finally {
    $("read").disabled = false;
  }
};
read("")
  .then((rows) => {
    catalog = rows;
    filter();
  })
  .catch(fail);

import { code, name, tile, installFaces } from "./faces.js";
import { tableAudio } from "./table-audio.js";
const $ = (id) => document.getElementById(id);
const winds = [..."东南西北"],
  suits = "万筒条";
const versions = {
  base: "基础策略",
  B10: "B10 · 进攻",
  B11: "B11 · 攻守",
  B12: "B12 · 净得分",
  B13: "B13 · 稳健攻守",
  B14: "B14 · 进张推演",
  B15: "B15 · 攻防兼备",
  CS2: "CS2 · 长沙新版",
  ONNX: "四川 ONNX",
  human: "我",
};
const rules = { "cs-v2": "长沙新版", cs: "长沙经典 · v1", sc: "四川血战到底" };
const icons = {
  sound: "M3 9h4l5-4v14l-5-4H3ZM16 8q4 4 0 8M19 5q7 7 0 14",
  mute: "M3 9h4l5-4v14l-5-4H3ZM16 10l5 5m0-5-5 5",
  expand: "M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5",
  panel: "M3 4h18v16H3ZM15 4v16",
  play: "M7 4v16l12-8Z",
  pause: "M8 5v14m8-14v14",
  prev: "M6 5v14m12-14L8 12l10 7Z",
  step: "M18 5v14M6 5l10 7-10 7Z",
};
const icon = (id) =>
  `<svg width="20" height="20" viewBox="0 0 24 24" fill="${id === "play" ? "currentColor" : "none"}" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="${id === "pause" ? 4 : 1.8}"><path d="${icons[id]}"/></svg>`;
const esc = (x) =>
  String(x)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const sign = (n) => (n > 0 ? "+" : "") + n;
const seat = (s) => (s >= 0 ? winds[s] + "家" : "");
const opt = (v, label) => new Option(label, v);
const verbs = {
  PLAY: "打",
  DRAW: "摸牌",
  PASS: "过",
  HU: "和",
  SELF: "自摸",
  PENG: "碰",
  CHI: "吃",
  GANG: "杠",
  BU: "补张",
  OPEN: "开杠",
  UPGRADE: "补杠",
  OFFER: "申报补杠",
  SHOW: "起手亮牌",
  SWAP: "换三张",
  LACK: "定缺",
  BIRD: "扎鸟",
  FIRST: "庄家先打",
  DICE: "开杠掷骰",
  PAIR: "开杠双张",
  CANNON: "杠上炮响应",
  SEA: "海底漫游",
  TAKE: "要海底",
  DECLINE: "不要海底",
  DEAL: "已发牌",
  END: "牌墙已尽",
};
const payment = {
  HU: "放铳",
  SELF: "自摸",
  ROB: "抢杠和",
  GANG: "杠分",
  CHECK: "查叫",
  SHOW: "起手亮牌",
};
function actionText(a) {
  const [op, ...args] = a.split(" ");
  if (op === "DICE") return "开杠掷骰 " + args[0] + " 点";
  if (op === "LACK") return "缺" + suits["WBT".indexOf(args[0])];
  if (op === "CHI") {
    const t = code(args[0]);
    return "吃 " + [t - 1, t, t + 1].map(name).join(" ");
  }
  return [verbs[op] || op, ...args.map((x) => name(code(x)))].join(" ");
}
function reason(r) {
  const map = {
    only: "只有这一种合法动作",
    rule: "符合和牌或起手亮牌条件",
    "short-suit": "优先处理较短的花色",
    replacement: "选择杠或补张后补摸",
    triplet: "可组成刻子",
    closed: "保留手牌结构",
  };
  if (/^cs-eye=|^sc-clear=/.test(r)) return "基础策略牌形评分 " + r.split("=")[1];
  return map[r] || r;
}
function defaults(rule = $("rule").value) {
  return [rule === "cs-v2" ? "CS2" : "B11", "B10", "base", "B11"];
}
let localPolicies = ["B11", "B10", "base"];
let bots = defaults(),
  human = false,
  modelError = "",
  available = false;
let game = null,
  frames = [],
  pos = 0,
  playing = false,
  justFinished = false,
  busy = false,
  timer,
  selected = [],
  viewer = -1,
  pauseCount = 0;
let previews = {},
  errorTime;
const latest = () => game && pos === game.at;
const legal = () => (latest() ? game.legal : []);
const live = () => game && !frames[game.at].done;
const speed = () => Number($("speed").value);
const me = () => (game ? game.me : human ? Number($("seat").value) : -1);
const assigned = () =>
  game ? game.order.map((p) => game.config.players[p]) : bots.map((v, s) => (s === me() ? "human" : v));
const shownSeat = () => (live() && me() >= 0 ? me() : viewer);
const current = () => (game ? frames[pos] : previews[$("rule").value]);
function message(e) {
  clearTimeout(errorTime);
  $("error").textContent = e.message || String(e);
  $("error").hidden = false;
  errorTime = setTimeout(() => ($("error").hidden = true), 6500);
}
async function api(op, data = {}) {
  const response = await fetch("/api/table", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ op, ...data }),
  });
  const result = await response.json();
  if (!response.ok) throw Error(result.error || "请求失败");
  return result;
}
function button(id, fn) {
  $(id).onclick = async (e) => {
    try {
      await fn(e);
    } catch (e) {
      pause();
      message(e);
    }
  };
}
function symbol(id, glyph, title) {
  const b = $(id);
  b.innerHTML = icon(glyph);
  b.title = title || b.getAttribute("aria-label");
  b.setAttribute("aria-label", b.title);
}
installFaces();
for (const id of ["prev", "step", "expand", "panel"]) symbol(id, id);
symbol("sound", "mute");
winds.forEach((w, s) => $("seat").add(opt(s, w + "家")));
$("view").add(opt(-1, "全桌视角"));
winds.forEach((w, s) => $("view").add(opt(s, w + "家视角")));
$("more").append($("continuous"));
function setup() {
  const sc = $("rule").value === "sc";
  const gold = $("rule").value === "cs-v2";
  $("ruleNote").textContent = sc
    ? "换三张 · 定缺 · 和后离场 · 三番封顶"
    : gold ? "五种起手胡 · 双张开杠 · 通炮 · 海底漫游" : "二五八将 · 起手亮牌 · 扎两鸟";
  $("watch").classList.toggle("active", !human);
  $("join").classList.toggle("active", human);
  $("mySeat").hidden = !human;
  $("players").replaceChildren();
  winds.forEach((w, s) => {
    const row = document.createElement("div");
    row.className = "seatRow";
    row.innerHTML = `<span class="wind">${w}</span>`;
    const input = document.createElement("select");
    input.setAttribute("aria-label", w + "家策略");
    if (s === me()) {
      input.add(opt("human", "我 · 本人操作"));
      input.disabled = true;
    } else {
      if ((!sc && bots[s] === "B15") || (!gold && bots[s] === "CS2")) bots[s] = defaults()[s];
      for (const k of [...localPolicies, ...(sc ? ["ONNX"] : [])]) {
        if (k === "B15" && !sc) continue;
        if (k === "CS2" && !gold) continue;
        const o = opt(k, versions[k]);
        o.disabled = k === "ONNX" && !!modelError;
        input.add(o);
      }
      if (bots[s] === "ONNX" && (!sc || modelError)) bots[s] = defaults()[s];
      input.value = bots[s];
      input.onchange = () => {
        bots[s] = input.value;
        draw();
      };
    }
    row.append(input, audio.seatSelect(s, w));
    $("players").append(row);
  });
  $("modelNote").textContent = sc ? modelError || "四川 ONNX 为本机外部模型，可按席位选用。" : "";
  $("start").textContent = human ? "入座开打" : "开始对战";
  $("start").disabled = !available || busy;
  $("intro").textContent = !available
    ? "请先构建 region_exam 并重启本机竞技场。"
    : human
      ? "自己打牌时可随时请求提示，结算后可看四家手牌。"
      : "可为四家分别选择策略。各家独立决策，可随时暂停。";
  viewer = me();
  render();
  if (!previews[$("rule").value] && available) preview($("rule").value);
}
async function preview(rule) {
  try {
    previews[rule] = await api("preview", { rule });
    if (!game && rule === $("rule").value) draw();
  } catch (e) {
    message(e);
  }
}
button("watch", () => {
  human = false;
  setup();
});
button("join", () => {
  human = true;
  setup();
});
$("rule").onchange = () => {
  bots = defaults();
  setup();
};
$("seat").onchange = setup;
button("reset", () => {
  // The form's #reset button shadows its native reset method.
  HTMLFormElement.prototype.reset.call($("config"));
  bots = defaults();
  human = false;
  setup();
});
const audio = tableAudio(
  $("voice"),
  $("voiceCast"),
  (on) => symbol("sound", on ? "sound" : "mute", on ? "静音" : "开启声音"),
  message,
  () => !game,
);
button("sound", audio.toggle);
button("expand", async () => {
  if (document.fullscreenElement) await document.exitFullscreen();
  else await document.body.requestFullscreen();
});
document.onfullscreenchange = () =>
  symbol("expand", "expand", document.fullscreenElement ? "退出全屏" : "全屏观战");
button("panel", () => {
  const wide = document.body.classList.toggle("wide");
  symbol("panel", "panel", wide ? "展开侧栏" : "收起侧栏");
});
function openSetup() {
  if (busy) return;
  pause();
  if (game) {
    human = game.me >= 0;
    bots = assigned().map((p, i) => (p === "human" ? defaults(game.config.rule)[i] : p));
    if (human) $("seat").value = game.me;
    $("rule").value = game.config.rule;
    $("count").value = game.config.count;
    $("rotate").checked = game.config.rotate;
    $("seed").value = "";
  }
  game = null;
  frames = [];
  selected = [];
  pos = 0;
  sessionStorage.removeItem("table");
  document.body.classList.remove("wide");
  symbol("panel", "panel", "收起侧栏");
  $("config").hidden = false;
  $("live").hidden = true;
  $("more").append($("continuous"));
  setup();
}
button("new", openSetup);
$("config").onsubmit = (e) => {
  e.preventDefault();
  if (busy) return;
  perform("new", {
    config: {
      players: assigned(),
      rule: $("rule").value,
      count: +$("count").value,
      seed: $("seed").value === "" ? null : +$("seed").value,
      rotate: $("rotate").checked,
    },
  });
};
function pause(finishCall = false) {
  pauseCount++;
  if (!finishCall) audio.stop();
  playing = false;
  justFinished = false;
  clearTimeout(timer);
  controls();
}
function schedule() {
  clearTimeout(timer);
  if (!playing || busy || !game || legal().length) return;
  const f = current();
  if (f.done) {
    if (
      justFinished &&
      $("auto").checked &&
      game.num === game.current &&
      game.num + 1 < game.config.count
    ) {
      timer = setTimeout(() => perform("next"), 4000);
    } else pause(true);
    return;
  }
  const op = f.events.at(-1)[1].split(" ")[0];
  const ms = op === "DRAW" ? 1050 : op === "PLAY" ? 1450 : op === "DEAL" ? 1400 : 2050;
  timer = setTimeout(advance, Math.max(ms / speed(), audio.delay()));
}
function seek(n, animate = false) {
  if (busy || !game) return;
  if (!animate) pause();
  const prev = current(),
    from = locations();
  pos = Math.max(0, Math.min(n, game.at));
  selected = [];
  render();
  if (animate) {
    animateFrame(prev, from);
    if (live() && latest()) pause(true);
  }
  schedule();
}
function advance() {
  if (!game || busy) return;
  if (!latest()) {
    seek(pos + 1, true);
    return;
  }
  if (!legal().length && !current().done) perform("step");
}
function toggle() {
  if (!game || legal().length) return;
  if (busy) {
    pause();
    return;
  }
  if (playing) {
    pause();
    return;
  }
  if (current().done) {
    pos = 0;
    selected = [];
    audio.play(current().events);
  }
  playing = true;
  render();
  schedule();
}
button("play", toggle);
button("step", () => {
  pause();
  advance();
});
button("prev", () => seek(pos - 1));
button("edge", () => seek(game.at));
$("seek").oninput = (e) => seek(+e.target.value);
$("speed").onchange = schedule;
$("view").onchange = () => {
  viewer = +$("view").value;
  render();
};
$("auto").onchange = schedule;
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
window.addEventListener("pagehide", () => pause());
async function perform(op, fields = {}) {
  if (busy) return;
  busy = true;
  clearTimeout(timer);
  $("error").hidden = true;
  const old = current(),
    from = locations();
  const wasLive = live();
  const beforePause = pauseCount;
  const cold = ["new", "load", "next"].includes(op);
  if (cold) audio.stop();
  try {
    controls();
    const r = await api(op, {
      ...(game && !["new", "load"].includes(op) ? { id: game.id, num: game.num, at: game.at } : {}),
      ...fields,
    });
    if (r.full) frames = r.frames;
    else frames[r.at] = r.frames[0];
    game = r;
    justFinished = op === "step" && frames[r.at].done;
    pos = op === "load" && frames[r.at].done ? 0 : r.at;
    if (op !== "hint") selected = [];
    if (cold) {
      viewer = r.me;
      playing = op !== "load" && !document.hidden;
      $("config").hidden = true;
      $("live").hidden = false;
      $("live").append($("continuous"));
      $("explain").open = false;
      sessionStorage.setItem("table", JSON.stringify({ id: r.id, num: r.num }));
    }
    if (op === "step" && wasLive && current().done && r.me >= 0) viewer = r.me;
    if (op === "step" && fields.action) playing = !document.hidden;
    if (current().done && !($("auto").checked && r.num + 1 < r.config.count)) playing = false;
    busy = false;
    render();
    if (op === "step") animateFrame(old, from, beforePause === pauseCount);
    if (op === "new" || op === "next") audio.play(current().events);
    schedule();
  } catch (e) {
    busy = false;
    pause();
    message(e);
    if (op === "load") sessionStorage.removeItem("table");
  }
}
async function records() {
  if (busy) return;
  pause();
  const { items } = await api("list");
  $("list").replaceChildren();
  if (!items.length) $("list").textContent = "还没有对战记录。";
  for (const m of items) {
    const line = document.createElement("div");
    line.className = "record";
    line.innerHTML = `<strong>${rules[m.rule]} · ${m.human ? "人机" : "AI"}<small>${new Date(m.stamp * 1000).toLocaleString("zh-CN")} · 已完成 ${m.finished}/${m.count} 盘</small></strong>`;
    const pick = document.createElement("select");
    pick.setAttribute("aria-label", "选择回放盘次");
    for (let n = m.num; n >= 0; n--) pick.add(opt(n, `第 ${n + 1} 盘`));
    const go = document.createElement("button");
    pick.onchange = () => (go.textContent = +pick.value < m.finished ? "回放" : "继续");
    pick.onchange();
    go.onclick = () => {
      $("records").close();
      perform("load", { id: m.id, num: +pick.value });
    };
    const del = document.createElement("button");
    del.textContent = "删除";
    del.onclick = async () => {
      if (!confirm("删除这一整场的本机记录？删除后无法恢复。")) return;
      try {
        await api("delete", { id: m.id });
        if (game?.id === m.id) openSetup();
        await records();
      } catch (e) {
        message(e);
      }
    };
    line.append(pick, go, del);
    $("list").append(line);
  }
  if (!$("records").open) $("records").showModal();
}
button("history", records);
button("close", () => $("records").close());
function privateEvent(ev) {
  const [s, a, r, t] = ev;
  if (shownSeat() < 0 || s === shownSeat()) return ev;
  return [s, /^(DRAW|SWAP|SELF) /.test(a) ? a.split(" ")[0] : a, "", 0];
}
function humanTiles(f) {
  const list = f.hands[me()]?.slice() || [];
  if (f.phase === "DRAW" && f.actor === me()) list.push(...list.splice(list.indexOf(f.tile), 1));
  return list;
}
const swapCmd = () => {
  const cards = humanTiles(current());
  return (
    "SWAP " +
    selected
      .map((i) => cards[i])
      .sort((a, b) => a - b)
      .map((t) => "WBT"[Math.floor(t / 9)] + ((t % 9) + 1))
      .join(" ")
  );
};
function possible(t, i) {
  const f = current();
  if (!game || !legal().length || t < 0) return false;
  if (f.phase === "SWAP") {
    const cards = humanTiles(f);
    if (selected.includes(i)) return true;
    const arr = [...selected.map((j) => cards[j]), t];
    return legal().some((a) => {
      const rest = a.split(" ").slice(1).map(code);
      return arr.every((v) => {
        const k = rest.indexOf(v);
        if (k < 0) return false;
        rest.splice(k, 1);
        return true;
      });
    });
  }
  return legal().some((a) => a.startsWith("PLAY ") && code(a.slice(5)) === t);
}
function pick(i) {
  if (busy || !legal().length) return;
  const f = current(),
    t = humanTiles(f)[i];
  if (!possible(t, i)) return;
  if (f.phase === "SWAP")
    selected = selected.includes(i) ? selected.filter((j) => j !== i) : [...selected, i];
  else if (selected[0] === i) {
    const action = legal().find((a) => a.startsWith("PLAY ") && code(a.slice(5)) === t);
    perform("step", { action });
    return;
  } else selected = [i];
  draw();
  choices();
}
function choices() {
  const box = $("choices");
  const actions = legal();
  $("humanBar").hidden = !game || game.me < 0 || current().done;
  $("watching").hidden = actions.length > 0;
  $("watching").textContent = !latest()
    ? "正在回看 · " + (live() ? "回到现场后继续打牌" : "仅重现已发生的选择")
    : current()?.out?.[me()]
      ? "你已和牌，等待其他玩家完成本盘。"
      : "等待其他玩家行动 · 轮到你时会停下来";
  box.hidden = !actions.length;
  if (box.hidden) return;
  const f = current(),
    swapping = f.phase === "SWAP",
    discard = actions.some((a) => a.startsWith("PLAY "));
  const instructions = swapping
    ? `选择同花色三张交给下家 · 已选 ${selected.length}/3`
    : f.phase === "SEA" ? "海底漫游 · 是否要最后一张牌？"
    : f.phase === "BLOOM" ? "杠后双张 · 可自摸"
    : f.phase === "CANNON" ? "杠后双张 · 可和杠上炮"
    : f.phase === "LACK"
      ? "选择要定缺的花色"
      : discard
        ? selected.length
          ? "再点选中的牌，或按「打出」"
          : "轮到你了 · 点手牌选中"
        : "请选择响应";
  box.replaceChildren();
  const p = document.createElement("p");
  p.textContent = instructions;
  box.append(p);
  const add = (label, action, main = true) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.className = main ? "action" : "";
    b.disabled = !action || busy;
    b.dataset.action = action || "";
    b.onclick = () => perform("step", { action });
    box.append(b);
  };
  if (swapping) add("确认换牌", actions.includes(swapCmd()) ? swapCmd() : null);
  if (discard) {
    const t = humanTiles(f)[selected[0]];
    add(
      "打出" + (t !== undefined ? " " + name(t) : ""),
      actions.find((a) => a.startsWith("PLAY ") && code(a.slice(5)) === t),
    );
  }
  if (!swapping)
    for (const a of actions.filter((a) => !a.startsWith("PLAY "))) add(actionText(a), a, a !== "PASS");
  const hint = document.createElement("button");
  hint.textContent = "提示";
  hint.id = "hint";
  hint.onclick = () => perform("hint");
  box.append(hint);
  if (game.hint) {
    const tip = document.createElement("small");
    tip.textContent = (game.hintPolicy || "B11") + " 建议 · " + actionText(game.hint[0])
      + (game.hintPolicy === "CS2" ? "" : "　" + reason(game.hint[1]));
    box.append(tip);
  }
}
function hand(f, s, priv) {
  let list = f.hands[s].slice();
  const drawn = f.phase === "DRAW" && s === f.actor;
  if (drawn && f.tile >= 0) list.push(...list.splice(list.indexOf(f.tile), 1));
  if (priv) list = [...f.shown[s], ...Array(list.length - f.shown[s].length).fill(-1)];
  const marked = [...f.shown[s]];
  const packs = f.packs[s]
    .map(
      ([k, t]) =>
        '<div class="pack">' +
        (k === 1 ? [t - 1, t, t + 1] : Array(k === 3 ? 4 : 3).fill(t)).map((t) => tile(t)).join("") +
        "</div>",
    )
    .join("");
  return (
    packs +
    list
      .map((t, i) => {
        let cls = drawn && i === list.length - 1 ? "drawn " : "";
        if (marked.includes(t)) {
          marked.splice(marked.indexOf(t), 1);
          cls += "revealed ";
        }
        if (s === me() && legal().length) {
          if (selected.includes(i)) cls += "selected ";
          if (possible(t, i)) cls += "selectable ";
          else if (["DRAW", "DISCARD", "SWAP"].includes(f.phase)) cls += "invalid ";
          if (game.hint?.[0] === "PLAY " + "WBT"[Math.floor(t / 9)] + ((t % 9) + 1)) cls += "suggest ";
        }
        return tile(t, cls).replace("<span ", `<span data-index="${i}" `);
      })
      .join("")
  );
}
function draw() {
  const f = current(),
    box = $("felt"),
    plane = $("plane");
  if (!f || !box.clientHeight) return;
  $("zoom").hidden = true;
  const scale = Math.min(box.clientWidth / 948, box.clientHeight / 800);
  const W = box.clientWidth / scale,
    H = box.clientHeight / scale;
  plane.style.setProperty("--hand-width", Math.min(46, (W - 402) / 14 - 2) + "px");
  plane.style.width = W + "px";
  plane.style.height = H + "px";
  plane.style.transform = `scale(${scale}) translate(-50%,-50%)`;
  const focus = me() < 0 ? 0 : me();
  const visible = shownSeat();
  const roster = assigned();
  const offer = f.phase === "ROB" && f.events.find((e) => e[1].startsWith("OFFER "));
  const last = privateEvent(offer || f.events.at(-1)),
    [actor, action] = last;
  const [op, c] = action.split(" ");
  const active = legal().length ? me() : actor;
  let html = "";
  for (let s = 0; s < 4; s++) {
    const dir = (s - focus + 4) % 4;
    const lateral = dir % 2;
    const priv = visible !== -1 && s !== visible;
    const river = f.rivers[s]
      .map((t, i) =>
        tile(t, f.phase === "PLAY" && f.actor === s && i === f.rivers[s].length - 1 ? "latest" : ""),
      )
      .join("");
    const remaining = f.front + f.left + f.reserve;
    const first = Math.max(s * 14, f.front),
      end = Math.min((s + 1) * 14, remaining);
    let wall = "";
    for (let j = s * 14; j < s * 14 + 14; j += 2) {
      const n = f.slots
        ? Number(f.slots.includes(j)) + Number(f.slots.includes(j + 1))
        : Math.max(0, Math.min(end, j + 2) - Math.max(first, j));
      wall += tile(-1, n === 0 ? "empty" : n === 1 ? "single" : "").replace(
        "<span ",
        `<span data-stack="${j / 2}" `,
      );
    }
    html += `<div class="side ${lateral ? "lateral" : ""}" id="side${s}"><div class="hand">${hand(f, s, priv)}</div><div class="wall">${wall}</div><div class="river">${river}</div></div>`;
    const status = f.out[s]
      ? "已和"
      : legal().length && s === me()
        ? "待选择"
        : s === active && !f.done
          ? "行动中"
          : s === 0
            ? "庄家"
            : "";
    html += `<div class="badge b${dir} ${s === active && !f.done ? "active" : ""} ${f.out[s] ? "retired" : ""}"><span class="wind">${winds[s]}</span><div><strong>${versions[roster[s]]}</strong><small>${sign(f.scores[s])} 分 ${f.lack[s] >= 0 ? "缺" + suits[f.lack[s]] : ""} ${status}</small></div></div>`;
  }
  const face = f.claimed >= 0 ? f.claimed : c && /^[WBT][1-9]$/.test(c) && op !== "SWAP" ? code(c) : -1;
  const title =
    op === "LACK"
      ? "已定缺"
      : op === "SWAP"
        ? "换三张"
        : op === "DEAL"
          ? "开局"
          : (seat(actor) + " " + (verbs[op] || op)).trim();
  const center = f.done && face < 0 ? "本盘结算" : title;
  const winners = f.events.filter((e) => /^(HU|SELF)/.test(e[1]));
  const desc =
    winners.length > 1
      ? winners.map((e) => winds[e[0]]).join("、") + " 同和"
      : face >= 0
        ? seat(actor) + " " + (op === "DRAW" ? "摸" : verbs[op]) + name(face)
        : title;
  const pair = f.pair || (op === "BIRD" && action.split(" ").slice(1).map(code));
  const display = pair ? `<div>${pair.map((t) => tile(t)).join("")}</div>`
    : face >= 0 ? tile(face) : `<span class="big">${center.length > 4 ? verbs[op] : center}</span>`;
  const caption = pair ? (winners.length > 1 ? desc : verbs[op])
    : offer && f.die ? seat(actor) + " 申报开杠"
    : face >= 0 ? desc : f.done ? "查看结算" : f.phase === "SWAP" ? "同花色换三张" : f.phase === "LACK" ? (legal().length ? "请选择定缺" : "等待定缺") : f.phase === "START" ? "起手检查" : legal().length ? "等待你选择" : "第 " + (pos + 1) + " 步";
  html += `<div class="center"><small>${f.done ? "本盘结束" : "余 " + f.left + " 张"}</small>${display}<strong>${esc(caption)}</strong></div>`;
  plane.innerHTML = html;
  for (let s = 0; s < 4; s++) {
    const dir = (s - focus + 4) % 4,
      side = $("side" + s);
    side.style.setProperty("--dir", dir);
    side.style.setProperty("--radius", (dir % 2 ? W : H) / 2 + "px");
    const river = side.querySelector(".river");
    const count = f.rivers[s].length;
    const cols = count > 18 ? 8 : 6;
    river.style.setProperty("--cols", cols);
    river.style.setProperty("--rows", Math.max(1, Math.ceil(count / cols)));
  }
  for (const t of plane.querySelectorAll(".selectable")) {
    t.tabIndex = 0;
    t.setAttribute("role", "button");
  }
}
new ResizeObserver(draw).observe($("felt"));
$("plane").onclick = (e) => {
  const t = e.target.closest(".selectable");
  if (t) pick(+t.dataset.index);
};
$("plane").onkeydown = (e) => {
  if (e.target.matches(".selectable") && ["Enter", " "].includes(e.key)) {
    e.preventDefault();
    pick(+e.target.dataset.index);
  }
};
$("plane").onpointerover = (e) => {
  const el = e.target.closest(".tile:not(.back)");
  if (!el || e.pointerType === "touch") return;
  const z = $("zoom"),
    rect = $("felt").getBoundingClientRect(),
    r = el.getBoundingClientRect(),
    t = +el.dataset.t;
  z.innerHTML = tile(t) + "<small>" + name(t) + "</small>";
  z.hidden = false;
  z.style.left = Math.min(rect.width - 88, Math.max(1, r.left - rect.left + r.width / 2 - 42)) + "px";
  z.style.top = (r.top - rect.top > 130 ? r.top - rect.top - 127 : r.bottom - rect.top + 10) + "px";
};
$("plane").onpointerout = () => ($("zoom").hidden = true);
function locations() {
  const rect = (el) => el.getBoundingClientRect();
  return {
    hands: winds.map((_, s) =>
      Array.from(document.querySelectorAll(`#side${s} .hand [data-index]`), (el) => ({
        t: +el.dataset.t,
        box: rect(el),
      })),
    ),
    latest: document.querySelector(".river .latest")?.getBoundingClientRect(),
    wall: Array.from(document.querySelectorAll("[data-stack]"), rect),
  };
}
function animateFrame(prev, from, audible = true) {
  const f = current(),
    [s, action] = privateEvent(f.events.at(-1));
  const [op, c] = action.split(" ");
  if (audible)
    audio.play(f.events.map(privateEvent), {
      rule: game.config.rule,
      claimed: f.claimed,
      order: game.order,
    });
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || s < 0) return;
  const side = $("side" + s);
  let target, source;
  if (op === "PLAY") {
    target = side.querySelector(".river .latest");
    const cards = from.hands[s];
    const slot = cards.findLast((card) => card.t === code(c)) || cards[Math.floor(cards.length / 2)];
    source = slot?.box;
  } else if (op === "DRAW") {
    target = side.querySelector(".drawn");
    const drawn = f.drawSlot ?? (f.front > prev.front ? prev.front : f.front + f.left);
    source = from.wall[Math.floor(drawn / 2)];
  } else if (["PENG", "CHI", "GANG", "BU", "OPEN"].includes(op)) {
    const pack = side.querySelector(".pack:last-of-type");
    target = pack?.querySelector(`[data-t="${f.claimed}"]`) || pack?.lastElementChild;
    source = prev.phase === "PLAY" ? from.latest : from.hands[s].find((card) => card.t === code(c))?.box;
  } else if (op === "SWAP") {
    // Three tiles travel together to the next seat. Unknown exchanges remain face down.
    for (const raw of f.events) {
      const [giver, exchange] = privateEvent(raw);
      const group = exchange === "SWAP" ? [-1, -1, -1] : exchange.split(" ").slice(1).map(code);
      const start = from.hands[giver][6].box;
      const dest = $("side" + ((giver + 1) % 4))
        .querySelector(".hand")
        .getBoundingClientRect();
      const felt = $("felt").getBoundingClientRect();
      const el = document.createElement("div");
      el.className = "flying";
      el.style.setProperty("--tile", Math.min(29, felt.width / 33) + "px");
      el.style.left = "0";
      el.style.top = "0";
      el.innerHTML = group.map((t) => tile(t)).join("");
      $("felt").append(el);
      const point = (r) => [r.left + r.width / 2 - felt.left, r.top + r.height / 2 - felt.top];
      const [x, y] = point(start),
        [u, v] = point(dest);
      const turn = ((giver - Math.max(me(), 0) + 4) % 4) * 90;
      const at = (x, y, a) => `translate(${x}px,${y}px) translate(-50%, -50%) rotate(${a}deg)`;
      el.animate(
        [
          { transform: at(x, y, turn), opacity: 0 },
          { transform: at(0.83 * x + 0.17 * u, 0.83 * y + 0.17 * v, turn), opacity: 1, offset: 0.2 },
          {
            transform: at(0.17 * x + 0.83 * u, 0.17 * y + 0.83 * v, turn + 90),
            opacity: 1,
            offset: 0.8,
          },
          { transform: at(u, v, turn + 90), opacity: 0 },
        ],
        { duration: 1150 / speed(), easing: "ease-in-out" },
      ).onfinish = () => el.remove();
    }
  }
  if (!target || !source) return;
  const a = source,
    b = target.getBoundingClientRect(),
    table = $("felt").getBoundingClientRect();
  const fly = document.createElement("div");
  fly.className = "flying";
  fly.innerHTML = tile(+target.dataset.t);
  $("felt").append(fly);
  fly.style.setProperty("--tile", Math.max(22, Math.min(b.width, b.height)) + "px");
  fly.style.left = b.left + b.width / 2 - table.left + "px";
  fly.style.top = b.top + b.height / 2 - table.top + "px";
  const dx = a.left + a.width / 2 - b.left - b.width / 2,
    dy = a.top + a.height / 2 - b.top - b.height / 2;
  const turn = ((s - (me() < 0 ? 0 : me()) + 4) % 4) * 90;
  const at = (x, y, k) => `translate(-50%,-50%) translate(${x}px,${y}px) rotate(${turn}deg) scale(${k})`;
  const duration = (op === "PLAY" ? 580 : 420) / speed();
  target.style.visibility = "hidden";
  const anim = fly.animate(
    [
      { transform: at(dx, dy, 1) },
      { transform: at(dx * 0.85, dy * 0.85, 1.4), offset: 0.34 },
      { transform: at(0, 0, 1) },
    ],
    { duration, easing: "ease-in-out" },
  );
  anim.onfinish = () => {
    fly.remove();
    target.style.visibility = "";
  };
}
function controls() {
  const f = current(),
    end = f?.done;
  const waiting = !!legal().length;
  $("status").textContent = !game
    ? "牌桌预览"
    : end
      ? "本盘结束"
      : waiting
        ? "轮到你了"
        : !latest() || !live()
          ? "回放"
          : playing
            ? "现场对战"
            : "已暂停";
  $("status").classList.toggle("on", !!game && (playing || waiting));
  $("tableRule").textContent = rules[game ? game.config.rule : $("rule").value];
  $("roundNo").textContent = game ? `第 ${game.num + 1}/${game.config.count} 盘` : "示例牌局";
  $("start").disabled = busy || !available;
  $("play").disabled = !game || waiting;
  symbol("play", playing ? "pause" : "play", playing ? "暂停" : end ? "从头回放" : "继续");
  $("prev").disabled = !pos || busy;
  $("step").disabled = !game || end || busy || waiting;
  $("edge").hidden = !game || !live() || latest();
  $("view").disabled = !game || (live() && me() >= 0);
  $("view").value = shownSeat();
  $("seek").max = game?.at || 0;
  $("seek").value = pos;
  $("seek").disabled = !game || busy;
  $("position").textContent = game ? pos + 1 + " / " + (game.at + 1) : "未开局";
}
function details() {
  const f = current(),
    cfg = game.config;
  $("gameTitle").textContent = f.done
    ? "本盘结算"
    : !latest() || !live()
      ? "牌局回放"
      : me() >= 0
        ? "人机同桌"
        : "现场观战";
  $("meta").textContent = [
    cfg.version || cfg.rule + "-v1",
    cfg.rotate ? "逐盘轮座" : "固定座次",
    cfg.custom ? "指定牌墙 " + cfg.seed : "seed" in cfg ? "种子 " + cfg.seed : "随机发牌",
    game.assisted ? "辅助练习" : "",
  ]
    .filter(Boolean)
    .join(" · ");
  const totals = game.results.slice(0, game.num + (f.done ? 1 : 0));
  $("tally").innerHTML =
    "<h2>本场累计</h2>" +
    assigned()
      .map((p, s) => {
        let total = 0,
          wins = 0,
          loss = 0;
        for (const r of totals) {
          const k = r.order.indexOf(game.order[s]);
          total += r.scores[k];
          wins += r.wins[k];
          loss += r.losses[k];
        }
        return `<div class="score"><span class="wind">${winds[s]}</span><div>${versions[p]} · ${"ABCD"[game.order[s]]}<small>和牌 ${wins}　放铳 ${loss}</small></div><b class="${total < 0 ? "loss" : ""}">${sign(total)}<small>本盘 ${sign(f.scores[s])}</small></b></div>`;
      })
      .join("");
  const next = f.done && game.num === game.current && game.num + 1 < cfg.count;
  const birds = f.events.find((e) => e[1].startsWith("BIRD "));
  const transactions =
    (birds ? '<p class="note">' + actionText(birds[1]) + "</p>" : "") +
    f.ledger
      .map(
        ([a, b, v, k]) =>
          `<div class="resultLine"><span>${payment[k] || k}　${winds[a]} → ${winds[b]}</span><b>${v} 分</b></div>`,
      )
      .join("");
  $("finish").innerHTML = f.done
    ? `<h2>${f.ledger.some((p) => ["SELF", "HU", "ROB"].includes(p[3])) ? "和牌结算" : "流局结算"}</h2>${transactions || "本盘无得失"}${next ? '<button class="primary" id="next">下一盘</button>' : game.num < game.current ? '<button class="primary" id="nextRecord">查看下一盘</button>' : '<p class="note">本场已完成 · 成绩仅用于本场比较</p>'}<button id="again">从头回放</button>`
    : transactions;
  if (next) button("next", () => perform("next"));
  if ($("nextRecord")) button("nextRecord", () => perform("load", { id: game.id, num: game.num + 1 }));
  if (f.done)
    button("again", () => {
      pause();
      toggle();
    });
  $("log").innerHTML = frames
    .slice(0, pos + 1)
    .map((b, i) => {
      const rows = b.events.map((ev) => {
        const [s, a, r, t] = privateEvent(ev);
        return `${seat(s)} ${esc(actionText(a))}${r || t ? `<small>${esc(reason(r))} ${t ? (t / 1000).toFixed(3) + " ms" : ""}</small>` : ""}`;
      });
      return `<button data-pos="${i}">${i + 1}　${rows.join("<br>")}</button>`;
    })
    .reverse()
    .join("");
  $("seatInfo").textContent = f.done
    ? "点击动作记录可回看当时的牌桌。"
    : !latest()
      ? "正在回看已发生的动作。"
      : legal().length
        ? "等待你选择，不限时。确认后只能回看。"
        : me() >= 0
          ? f.out[me()]
            ? "你已和牌，其他玩家继续。整盘结束后可查看四家。"
            : "对局中仅显示你的手牌和公开信息。"
          : "每家独立决策。使用下方控制条暂停、逐步看牌或切换视角。";
}
$("log").onclick = (e) => {
  const b = e.target.closest("button");
  if (b) seek(+b.dataset.pos);
};
function render() {
  for (const fly of document.querySelectorAll(".flying")) fly.remove();
  controls();
  draw();
  choices();
  if (game) details();
}
document.addEventListener("keydown", (e) => {
  if (!game || $("records").open || e.target.closest("button,input,select,summary,[role=button]"))
    return;
  if (e.key === " ") {
    e.preventDefault();
    toggle();
  }
  if (e.key === "ArrowLeft") seek(pos - 1);
  if (e.key === "ArrowRight") {
    pause();
    advance();
  }
});
async function init() {
  const data = await api("list");
  available = data.available;
  for (const policy of ["B12", "B13", "B14", "B15", "CS2"]) {
    if (data.policies?.includes(policy)) localPolicies.unshift(policy);
  }
  // Old local judges can still serve v1 games, never reinterpret their cs alias.
  if (!localPolicies.includes("CS2")) {
    $("rule").querySelector('[value="cs-v2"]').remove();
    bots = defaults();
  }
  modelError = data.modelError;
  const recent = sessionStorage.getItem("table");
  if (recent) await perform("load", JSON.parse(recent));
  if (!game) setup();
}
init().catch(message);

import { installFaces, tile, code, name } from "./faces.js";

const $ = (id) => document.getElementById(id);
const paths = {
  film: "M3 5h18v14H3z M7 5v14M17 5v14M3 10h4m10 0h4M3 14h4m10 0h4",
  pulse: "M2 12h5l3-9 4 18 3-9h5",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4 2.83q-1 .4-1 2.17M12 17h.01",
  stack: "m3 8 9-5 9 5-9 5z M3 12l9 5 9-5 M3 16l9 5 9-5",
  down: "m6 9 6 6 6-6",
  glasses:
    "M2 13l2-8h2m16 8-2-8h-2M10 14q2-2 4 0M2 15a4 4 0 1 0 8 0 4 4 0 1 0-8 0m12 0a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
  view: "M8 3H5q-2 0-2 2v3m13-5h3q2 0 2 2v3M3 16v3q0 2 2 2h3m8 0h3q2 0 2-2v-3M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0",
  restart: "M3 11a9 9 0 1 1 1 6M3 5v6h6",
  prev: "M5 5v14M19 5 8 12l11 7Z",
  next: "M19 5v14M5 5l11 7-11 7Z",
  play: "M6 4v16l13-8Z",
  pause: "M6 4h4v16H6zM14 4h4v16h-4z",
  step: "M18 5v14M5 5l10 7-10 7Z",
  expand: "M4 9V4h5m6 0h5v5m0 6v5h-5M9 20H4v-5",
  hand: "M3 6h5v13H3zm6-2h5v15H9zm6 2 5-1 2 13-5 1Z",
  board: "M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z",
  history: "M3 5v6h6M3 11a9 9 0 1 1 1.8 6.5M12 7v5l3 2",
  close: "M5 5l14 14M19 5 5 19",
  right: "m9 5 7 7-7 7",
  arrow: "M12 20V4m-6 6 6-6 6 6",
  spark: "M10 4Q10 13 2 13Q10 13 10 22Q10 13 18 13Q10 13 10 4ZM19 2v6m-3-3h6",
  fix: "M3 4v6h6m-6 0a9 9 0 1 1 1 7m5-4 2 2 5-6",
  clock: "M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0M12 6v6l4 2",
};
const icon = (key) =>
  `<svg viewBox="0 0 24 24" aria-hidden="true" class="icon ${key}"><path d="${paths[key]}"/></svg>`;
document.querySelectorAll("[data-icon]").forEach((n) => (n.outerHTML = icon(n.dataset.icon)));
installFaces();

const seats = ["本人", "下家", "对家", "上家"];
const calls = { CHI: "吃", PENG: "碰", HU: "胡", GANG: "杠" };
const tips = ["look", "play", "call", "supplement"];
const label = (c) => name(code(c));
const face = (c, cls = "") => tile(code(c), cls);
const cards = (group) => group.map((c) => face(c)).join("");
const pad = (x) => String(x).padStart(2, "0");
const timestamp = (i) => pad(Math.floor(i / 5 / 60)) + ":" + pad(Math.floor(i / 5) % 60);
const text = (id, s) => {
  if ($(id).textContent !== s) $(id).textContent = s;
};
const html = (id, s) => {
  const el = $(id);
  if (el.rendered !== s) {
    el.innerHTML = s;
    el.rendered = s;
  }
};

function describe(e) {
  const who = seats[e.seat];
  switch (e.kind) {
    case "play":
      return "建议打出 " + label(e.tile);
    case "call":
      return who + "打出" + label(e.tile) + " · 可" + e.calls.map((c) => calls[c]).join("、");
    case "look":
      return "请低头看牌";
    case "supplement":
      return (e.form === "upgrade" ? "碰后可补 " : "可补张 ") + label(e.tile);
    case "river":
      return who + "打出 " + label(e.tile);
    case "repair":
      return "补记 · " + who + "打出 " + label(e.tile);
    case "ready":
      return "已识别起手牌";
    case "heal":
      return "重新看清手牌，已修正记录";
    case "fix":
      return who + "副露已修正";
    case "upgrade":
      return who + "副露更新为杠" + label(e.cards[0]);
    case "meld": {
      const same = new Set(e.cards).size === 1;
      const verb = e.cards.length === 4 ? "杠" : same ? "碰" : "吃";
      return who + verb + " " + (same ? label(e.cards[0]) : e.cards.map(label).join(" "));
    }
  }
}
function lens(tip) {
  if (!tip || !$("lens").checked) {
    $("hud").hidden = true;
    return;
  }
  const t =
    tip.kind === "play"
      ? "打 " + label(tip.tile)
      : tip.kind === "call"
        ? "可" + tip.calls.map((c) => calls[c]).join("、") + " " + label(tip.tile)
        : describe(tip);
  html("hud", (tip.tile ? face(tip.tile) : icon("glasses")) + `<strong>${t}</strong>`);
  $("hud").hidden = false;
}
function hand(row) {
  const { board: b, tip } = row;
  const pending = !row.seen && row.partial?.length;
  text("count", b.hand.length ? b.hand.length + " 张" : "");
  let hint = tip
    ? describe(tip)
    : row.locked
      ? "杠后暂停建议"
      : pending
        ? "理牌中 · 暂识别 " + pending + " 张"
        : !row.seen
          ? "正在确认起手牌"
          : row.visible < b.hand.length
            ? "保留已识别手牌"
            : "等待牌局变化";
  if (row.i === total - 1) hint = "本盘已结束";
  html("hint", (tip ? icon("spark") : "") + hint);
  $("hint").classList.toggle("active", !!tip);
  $("hand").classList.toggle("partial", !!pending);
  const sorted = [...(pending ? row.partial : b.hand)].sort((a, b) => code(a) - code(b));
  const chosen = tip?.kind === "play" ? sorted.lastIndexOf(tip.tile) : -1;
  html(
    "hand",
    sorted.map((c, j) => face(c, chosen === j ? "chosen" : "")).join("") ||
      '<span class="empty">等待手牌进入画面…</span>',
  );
  html(
    "seats",
    seats
      .map((s, i) => {
        const p = b.melds[i].map((g) => `<span class="pack">${cards(g)}</span>`).join("");
        return `<div class="line seat"><span><i class="seat-icon s${i}"></i>${s}</span>
      <div>${cards(b.rivers[i]) || "—"}</div><div>${p || "—"}</div></div>`;
      })
      .join(""),
  );
}
function history(i) {
  const visible = events.filter((e) => e.i <= i && (!$("only").checked || tips.includes(e.kind))).reverse();
  const body = visible
    .map((e) => {
      const important = tips.includes(e.kind);
      const pic = important ? "spark" : ["heal", "repair", "fix", "upgrade"].includes(e.kind) ? "fix" : "arrow";
      const style = important ? "key" : pic === "fix" ? "correct" : "action";
      return `<button data-i="${e.i}" class="${style} ${i === e.i ? "current" : ""}">
      <time>${timestamp(e.i)}</time><span class="event-icon">${icon(pic)}</span><span>${describe(e)}</span>${icon("right")}</button>`;
    })
    .join("");
  html("log", body || '<div class="empty">等待下一条' + ($("only").checked ? "提示" : "记录") + "…</div>");
}

let library,
  mode = "replay",
  key,
  session,
  total = 1,
  at = -1,
  rows = [],
  events = [],
  indices = [];
let playing = false,
  generation = 0,
  request = 0,
  nextFrame = null,
  timer,
  busy = false;
const live = () => mode === "live";
// Frame history is immutable. Expiry affects only the actively playing view.
const timings = new Map();
let onScreen, expiry, shownTip;
const nowMs = () => Math.round(performance.timeOrigin + performance.now());
function withdraw(reason) {
  clearTimeout(expiry);
  if (onScreen) {
    onScreen.withdrawnAt = nowMs();
    onScreen.reason = reason;
    onScreen = null;
  }
}
function present(row, realtime) {
  let tip = row.tip;
  const entry = realtime && tip && timings.get(tip.start);
  if (onScreen !== entry) withdraw("frame");
  if (entry) {
    const remaining = entry.deadline - performance.now();
    if (remaining <= 0 || entry.withdrawnAt || entry.droppedAt) {
      withdraw("expired");
      if (!entry.displayedAt && !entry.droppedAt) entry.droppedAt = nowMs();
      tip = null;
    } else {
      clearTimeout(expiry);
      onScreen = entry;
      entry.displayedAt ??= nowMs();
      entry.lens ??= $("lens").checked;
      expiry = setTimeout(() => {
        withdraw("expired");
        shownTip = null;
        lens(null);
        hand({ ...rows[at], tip: null });
      }, remaining);
    }
  }
  shownTip = tip;
  lens(tip);
  hand({ ...row, tip });
}
$("timings").onclick = () => {
  const cues = [...timings.values()].map(({ deadline, ...entry }) => entry);
  const file = new Blob([JSON.stringify({ clip: key, app: library.app, backend: library.backend, cues }, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(file);
  a.download = "companion-" + key + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
function controls() {
  const ready = at >= 0 && !busy,
    done = at === total - 1;
  $("play").disabled = !ready;
  $("restart").disabled = busy || !key;
  $("prev").disabled = !ready || !indices.some((k) => k < at);
  $("next").disabled = !ready || !indices.some((k) => k > at);
  $("step").disabled = !ready || done;
  $("progress").disabled = !ready;
  $("speed").disabled = live();
  $("play").innerHTML = icon(playing ? "pause" : "play");
  $("play").title = playing ? "暂停" : done ? "重新播放" : "播放";
  $("play").setAttribute("aria-label", $("play").title);
  text(
    "modeTag",
    live()
      ? at < rows.length - 1
        ? "已识别片段"
        : done
          ? "识别结束"
          : playing
            ? "实时识别"
            : "识别暂停"
      : "合成录像",
  );
  $("modeTag").classList.toggle("running", live() && playing && at === rows.length - 1);
}
function collect(row) {
  rows.push(row);
  row.events.forEach((e) => {
    events.push({ ...e, i: row.i });
    if (tips.includes(e.kind)) indices.push(row.i);
  });
}
function firstHighlight() {
  if (library.app === "mingju-companion-v1.3") {
    return indices.find((i) => {
      const tip = rows[i].tip;
      if (key === "concealed") return tip.kind === "supplement";
      if (key === "claimed") return tip.calls?.includes("GANG");
      if (key === "repeat" || key === "upgrade") return tip.kind === "look";
      return tip.kind === "play";
    });
  }
  if (key === "table") return indices.find((i) => rows[i].tip.kind === "play" && rows[i].board.melds[0].length);
}
function markers() {
  html("marks", indices.map((i) => `<i style="left:${(100 * i) / (total - 1)}%"></i>`).join(""));
}
function render(i, realtime) {
  at = i;
  const row = rows[i];
  present(row, realtime);
  history(i);
  text("now", timestamp(i === total - 1 ? total : i));
  text("frame", "第 " + (i + 1) + " 帧");
  html("latency", icon("clock") + (live() ? "本帧处理 " : "录制时处理 ") + Math.round(row.ms) + " ms");
  $("progress").value = i;
  $("progress").setAttribute("aria-valuetext", timestamp(i) + "，第" + (i + 1) + "帧");
  $("fill").style.width = (100 * i) / (total - 1) + "%";
  controls();
}
async function api(path, post = false) {
  const res = await fetch("/api/" + path, post ? { method: "POST", headers: { "X-Mingju": "viewer" } } : {});
  const json = await res.json();
  if (!res.ok) throw new Error(json.error);
  return json;
}
function pause() {
  clearTimeout(timer);
  clearTimeout(expiry);
  playing = false;
  request++;
  controls();
}
function error(e) {
  pause();
  withdraw("error");
  shownTip = null;
  busy = false;
  $("notice").hidden = false;
  text("notice", (e.message || "载入失败") + " 可切换牌局或重新载入。");
  $("loading").hidden = true;
  $("hud").hidden = true;
  $("hand").querySelector(".chosen")?.classList.remove("chosen");
  html("hint", "提示已暂停");
  controls();
}
async function readFrame(i, gen) {
  // A pause/seek can interrupt decoding. Keep any already-requested live
  // frame, but never advance the screen until the user resumes.
  if (i === rows.length && live()) {
    if (!nextFrame) {
      const sent = performance.now();
      nextFrame = api("live/" + session + "/" + i, true)
        .then(({ row, jpg }) => {
          if (generation !== gen) return;
          if (row.tip?.start === i) {
            timings.set(i, {
              ...row.tip,
              requestedAt: Math.round(performance.timeOrigin + sent),
              generatedAt: row.generatedAt,
              receivedAt: nowMs(),
              deadline: sent + ((row.tip.duration ?? (row.tip.kind === "call" ? 2 : 5)) * 1000) / library.fps,
            });
          }
          row.url = "data:image/jpeg;base64," + jpg;
          collect(row);
          if (rows.length === total) session = null;
          markers();
        })
        .finally(() => {
          if (gen === generation) nextFrame = null;
        });
    }
    await nextFrame;
  }
  if (generation !== gen || !rows[i]) return;
  const img = new Image();
  img.src = rows[i].url || "/api/replay/" + key + "/" + i + ".jpg";
  img.alt = "合成牌局的第一人称画面";
  await img.decode();
  return img;
}
async function show(i, auto = false, due = performance.now()) {
  const gen = generation,
    ticket = ++request,
    start = performance.now();
  if (i < 0 || i >= total || (live() && i > rows.length)) return;
  try {
    const image = await readFrame(i, gen);
    if (!image || gen !== generation || ticket !== request) return;
    image.id = "picture";
    $("picture").replaceWith(image);
    $("loading").hidden = true;
    busy = false;
    render(i, live() && auto && i === rows.length - 1);
    if (!auto || !playing) return;
    if (
      document.hidden ||
      $("guide").open ||
      i === total - 1 ||
      ($("hold").checked && shownTip?.start === i)
    ) {
      pause();
      return;
    }
    // Recover small overruns without accumulating an unbounded frame queue.
    const next = live() ? Math.max(due + 1000 / library.fps, start) : start + 200 / Number($("speed").value);
    timer = setTimeout(() => show(i + 1, true, next), Math.max(0, next - performance.now()));
  } catch (e) {
    if (gen === generation && ticket === request) error(e);
  }
}
function jump(i) {
  if (busy || i < 0 || i >= total || (live() && i > rows.length)) return;
  pause();
  show(i);
}
function toggle() {
  if (busy || at < 0) return;
  if (playing) return pause();
  if (at === total - 1) return openClip(true);
  playing = true;
  if (onScreen) present(rows[at], true);
  controls();
  show(at + 1, true);
}
function release() {
  if (session) {
    const old = session;
    session = null;
    fetch("/api/live/" + old + "/stop", {
      method: "POST",
      headers: { "X-Mingju": "viewer" },
      keepalive: true,
    }).catch(() => {});
  }
}
// Serialize starts so an older response cannot replace a newer live session.
let starting = Promise.resolve();
async function openClip(run = false) {
  const gen = ++generation;
  pause();
  withdraw("switch");
  timings.clear();
  shownTip = null;
  $("timings").hidden = !live();
  release();
  nextFrame = null;
  key = $("clip").value;
  rows = [];
  events = [];
  indices = [];
  at = -1;
  total = 1;
  $("progress").value = 0;
  $("fill").style.width = "0%";
  text("now", "00:00");
  text("end", "00:00");
  busy = true;
  $("speed").value = "1";
  $("hud").hidden = $("picture").hidden = $("notice").hidden = true;
  $("loading").hidden = false;
  text("loading", live() ? "正在启动本机识别…" : "正在读取本机录像…");
  ["hand", "seats", "log", "hint", "marks", "latency"].forEach((id) => html(id, ""));
  ["frame", "count"].forEach((id) => text(id, ""));
  text(
    "source",
    (live() ? "逐帧计算" : "已保存的逐帧结果") +
      (live() && library.backend?.startsWith("coreml") ? "  ·  Core ML + CPU" : "") +
      "  ·  V24 视觉  /  B10 决策  ·  cs-v1  ·  5 fps",
  );
  controls();
  try {
    if (!key)
      throw new Error(
        live() ? "缺少本机录像或模型 " + library.missing.join("、") : "暂无识别回放，请切换至实时识别。",
      );
    let first = 0;
    if (live()) {
      starting = starting.catch(() => {}).then(() => (gen === generation ? api("start/" + key, true) : null));
      const result = await starting;
      if (gen !== generation) {
        if (result) await api("live/" + result.session + "/stop", true);
        return;
      }
      session = result.session;
      total = result.count;
    } else {
      const result = await api("replay/" + key);
      if (gen !== generation) return;
      result.rows.forEach(collect);
      total = rows.length;
      if (!run) first = firstHighlight() ?? indices[0] ?? 0;
    }
    markers();
    text("end", timestamp(total));
    $("progress").max = total - 1;
    playing = run && !document.hidden && !$("guide").open;
    await show(first, playing);
  } catch (e) {
    if (gen === generation) error(e);
  }
}
function switchMode(which) {
  const preferred = $("clip").value;
  mode = which;
  for (const id of ["live", "replay"]) $(id).setAttribute("aria-pressed", String(id === which));
  $("clip").replaceChildren();
  library.clips.forEach((c, j) => {
    if (c[mode]) $("clip").add(new Option(pad(j + 1) + "  " + c.title, c.key, false, c.key === preferred));
  });
  openClip(live());
}
$("hold").onchange = () => {
  if ($("hold").checked && shownTip) pause();
};
$("lens").onchange = () => lens(shownTip);
$("only").onchange = () => history(at);
$("clip").onchange = () => openClip(live());
$("live").onclick = () => {
  if (!live() && library) switchMode("live");
};
$("replay").onclick = () => {
  if (live() && library) switchMode("replay");
};
$("restart").onclick = () => openClip(true);
$("prev").onclick = () => jump(indices.filter((i) => i < at).pop() ?? at);
$("next").onclick = () => jump(indices.find((i) => i > at) ?? at);
$("step").onclick = () => jump(at + 1);
$("play").onclick = $("stage").onclick = toggle;
$("log").onclick = (e) => {
  const b = e.target.closest("button");
  if (b) jump(Number(b.dataset.i));
};
$("progress").oninput = (e) => {
  const to = Math.min(rows.length - 1, Number(e.target.value));
  e.target.value = to;
  if (to >= 0) jump(to);
};
$("help").onclick = () => {
  if (!busy) pause();
  $("guide").showModal();
};
$("close").onclick = () => $("guide").close();
$("expand").onclick = async () => {
  const el = $("player");
  if (document.fullscreenElement) await document.exitFullscreen();
  else if (el.requestFullscreen) await el.requestFullscreen().catch(() => el.classList.toggle("enlarged"));
  else el.classList.toggle("enlarged");
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden && playing && !busy) pause();
});
window.addEventListener("pagehide", release);
window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") $("player").classList.remove("enlarged");
  if ($("guide").open || ["INPUT", "SELECT"].includes(e.target.tagName) || e.metaKey || e.altKey || e.ctrlKey)
    return;
  if (e.code === "Space") {
    e.preventDefault();
    toggle();
  }
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    jump(at + (e.key === "ArrowLeft" ? -1 : 1));
  }
});
controls();
api("library")
  .then((data) => {
    library = data;
    if (data.app === "mingju-companion-v1.3") {
      document.title = "明局 · AI 陪打 v1.3";
      document.querySelector(".brand span").textContent = "AI 陪打 v1.3";
      const note = document.createElement("p");
      note.textContent = "「可补张」是摸牌后的可选动作。杠后会继续记牌，暂停弃牌建议。「补记」表示转头回来后核实的历史弃牌。";
      $("guide").querySelector(".keys").before(note);
    }
    switchMode(data.clips.some((c) => c.replay) ? "replay" : "live");
  })
  .catch(error);

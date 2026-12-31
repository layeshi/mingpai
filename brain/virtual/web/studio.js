import { prepare, draw } from "./preview.js";
const $ = (id) => document.getElementById(id);
const names = ["东", "南", "西", "北"],
  rules = { cs: "长沙经典", sc: "四川血战到底" };
const actions = {
  RISE: "升牌",
  FIRST: "庄家先打",
  DICE: "开杠掷骰",
  PAIR: "开杠双张",
  CANNON: "杠上炮响应",
  SEA: "海底漫游",
  DECLINE: "不要海底",
  TAKE: "要海底",
  SORT: "理牌",
  DEAL: "抓牌",
  DRAW: "摸牌",
  PLAY: "打出",
  PENG: "碰",
  CHI: "吃",
  OPEN: "开杠",
  GANG: "杠",
  BU: "补张",
  HU: "和牌",
  SELF: "自摸",
  BIRD: "扎鸟",
  OFFER: "申报补杠",
  UPGRADE: "补杠",
  ROB: "被抢杠",
  LACK: "定缺",
  SWAP: "换三张",
  SHOW: "亮牌",
  END: "摊牌",
};
const keys = ["rule", "seat", "room", "style", "layout", "light"];
const seeds = ["seed", "motion", "camera", "visual"];
let p,
  t = 0,
  playing = false,
  busy = false,
  source = null,
  previous,
  rangeAll = false;
function showError(message) {
  $("error").hidden = !message;
  $("error").textContent = message;
  if (message) $("error").scrollIntoView({ block: "nearest" });
}
async function request(url, data) {
  const r = await fetch(
    "/" + url,
    data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        }
      : {},
  );
  if (!r.ok && !r.headers.get("content-type")?.includes("application/json"))
    throw Error("本机服务响应异常 " + r.status);
  const x = await r.json();
  if (x.error) throw Error(x.error);
  return x;
}
function time(x) {
  return (
    String(Math.floor(x / 60)).padStart(2, "0") +
    ":" +
    String(Math.floor(x % 60)).padStart(2, "0")
  );
}
function describe(e) {
  const s = e.seat < 0 ? "" : names[e.seat] + "家 · ";
  if (e.action === "DICE") return "掷骰 " + e.die + " 点";
  if (e.action === "PAIR")
    return s + "开杠双张 " + e.codes.map((c) => c[1] + ({ W: "万", B: "筒", T: "条" })[c[0]]).join("、");
  const card =
    e.code && !(e.action === "DRAW" && e.seat !== p.config.seat)
      ? " " +
        (e.code[1] || "") +
        ({ W: "万", B: "筒", T: "条" }[e.code[0]] || "")
      : "";
  return s + (actions[e.action] || e.action) + card;
}
for (const [i, key] of seeds.entries())
  $("advanced").insertAdjacentHTML(
    "beforeend",
    "<label>" +
      ["牌局种子", "动作种子", "镜头种子", "人物种子"][i] +
      '<input id="' +
      key +
      '" type="number" min="0" max="2147483647"></label>',
  );
for (let i = 0; i < 4; i++)
  $("advanced").insertAdjacentHTML(
    "beforeend",
    "<label>" +
      ["佩戴者", "右侧", "对面", "左侧"][i] +
      '<select id="person' +
      i +
      '">' +
      [0, 1, 2, 3, 4, 5]
        .map((n) => '<option value="' + n + '">人物 0' + (n + 1) + "</option>")
        .join("") +
      "</select></label>",
  );
function showConfig(cfg) {
  for (const k of keys.concat(seeds)) $(k).value = cfg[k];
  if (cfg.version === "cs-v1") $("rule").value = "cs-v1";
  $("policy").value = cfg.policy || "replay";
}
function newPolicy() {
  if ($("policy").value === "replay") return $("rule").value === "cs" ? "CS2" : "B11";
  return $("policy").value;
}
function config() {
  const obj = Object.fromEntries(
    keys.map((k) => [k, k === "seat" ? +$("seat").value : $(k).value]),
  );
  for (const k of seeds) obj[k] = $(k).value === "" ? null : Number($(k).value);
  obj.cast = names.map((_, i) => +$("person" + i).value);
  obj.policy = newPolicy();
  if (p && obj.visual !== p.config.visual) delete obj.cast;
  return obj;
}
function pause() {
  playing = false;
  $("play").textContent = "▶";
}
function seek(v) {
  if (!p) return;
  t = Math.max(0, Math.min(v, p.duration));
  $("scrub").value = t;
  $("clock").textContent = time(t);
  const e = p.events.findLast((a) => a.time <= t) || p.events[0];
  $("step").textContent = describe(e);
  $("counter").textContent = time(t) + " / " + time(p.duration);
  draw(p, t);
}
function tick(now) {
  if (playing && !busy) {
    seek(t + Math.min(0.12, (now - previous) / 1000) * Number($("rate").value));
    if (t >= p.duration) pause();
  }
  previous = now;
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
function updateRange() {
  if (!p) return;
  const a = Math.min(p.duration, Math.max(0, +$("start").value));
  const d = rangeAll
    ? p.duration
    : Math.min(p.duration - a, +$("length").value);
  $("segment").style.left = (100 * a) / p.duration + "%";
  $("segment").style.width = (100 * d) / p.duration + "%";
  $("whole").textContent = rangeAll ? "改选片段" : "选整盘";
  const rate = { full: 30, small: 15, proof: 8 }[$("quality").value];
  const n = Math.max(1, +$("count").value);
  $("estimate").textContent =
    "本盘 " +
    d.toFixed(1) +
    " 秒 · " +
    Math.round(d * rate) +
    " 帧。" +
    (n > 1 ? "其余 " + (n - 1) + " 盘重新随机。" : "") +
    "离线渲染，整盘可能需要数小时。";
  $("render").textContent = "生成 " + n + " 段视频";
}
function cut(a, len, all = false) {
  rangeAll = all;
  $("start").value = +a.toFixed(2);
  $("length").value = +len.toFixed(2);
  updateRange();
}
async function plan(cfg, keep = false, record = source, id = null) {
  if (busy) return;
  busy = true;
  pause();
  showError("");
  $("waiting").hidden = false;
  $("render").disabled = true;
  document
    .querySelectorAll("aside select,aside button,aside input,.title button")
    .forEach((e) => (e.disabled = true));
  try {
    let next = id
      ? await request("load", { id })
      : await request("plan", { config: cfg, source: record });
    await prepare(next);
    const before = p;
    p = next;
    source = id
      ? await (await fetch("/runs/" + id + "/record.json")).json()
      : record;
    showConfig(p.config);
    $("cast").replaceChildren();
    p.config.cast.forEach((v, i) => {
      $("person" + i).value = v;
      const b = document.createElement("b");
      b.textContent = "0" + (v + 1);
      $("cast").append(b);
    });
    $("seedtag").textContent = "#" + p.config.seed;
    $("caption").textContent =
      p.config.version + " · " + $("policy").selectedOptions[0].textContent +
      " · " + names[p.config.seat] + "家 / 走位预览";
    $("scrub").max = p.duration;
    $("total").textContent = time(p.duration);
    $("marks").replaceChildren();
    $("jump").innerHTML = '<option value="">选择动作…</option>';
    for (const e of p.events) {
      const mark = document.createElement("i");
      mark.style.left = (100 * e.time) / p.duration + "%";
      mark.style.height =
        (["DRAW", "PLAY", "DEAL"].includes(e.action) ? 38 : 88) + "%";
      $("marks").append(mark);
      if (!["SORT", "DEAL", "DRAW"].includes(e.action))
        $("jump").add(new Option(time(e.time) + " " + describe(e), e.time));
    }
    if (!keep) {
      const special =
        p.events.find(
          (e) =>
            e.seat === p.config.seat &&
            ["PENG", "GANG", "CHI", "BU", "OPEN"].includes(e.action),
        ) ||
        p.events.find((e) => e.action === "PLAY" && e.seat === p.config.seat);
      const start = Math.min(
        Math.max(0, p.duration - 15),
        Math.max(0, (special?.time || 32) - 3),
      );
      cut(start, Math.min(15, p.duration - start));
      seek(start);
    } else {
      // Follow the same decision when a new performance changes its timing.
      const rebase = (seconds) => {
        const i = before.events.findLastIndex((e) => e.time <= seconds);
        if (i < 0 || !p.events[i]) return 0;
        const a = before.events[i].time,
          b = p.events[i].time;
        const span = (before.events[i + 1]?.time ?? before.duration) - a;
        const range = (p.events[i + 1]?.time ?? p.duration) - b;
        return b + ((seconds - a) / span) * range;
      };
      const anchor = Math.min(p.duration - 0.2, rebase(+$("start").value));
      if (rangeAll) cut(0, p.duration, true);
      else cut(anchor, Math.min(+$("length").value, p.duration - anchor));
      seek(rebase(t));
    }
  } catch (e) {
    showError(e.message);
    if (p) {
      showConfig(p.config);
      p.config.cast.forEach((v, i) => ($("person" + i).value = v));
    }
  } finally {
    busy = false;
    $("waiting").hidden = true;
    document
      .querySelectorAll("aside select,aside button,aside input,.title button")
      .forEach((e) => (e.disabled = false));
    $("policy").disabled = $("rule").value !== "cs" || $("policy").value === "replay";
    $("render").disabled = !p;
  }
}
$("play").onclick = () => {
  if (!p) return;
  if (playing) return pause();
  if (t >= p.duration) seek(0);
  playing = true;
  $("play").textContent = "Ⅱ";
};
$("scrub").oninput = (e) => {
  pause();
  seek(+e.target.value);
};
$("prev").onclick = () => {
  pause();
  if (p) seek(p.events.findLast((e) => e.time < t - 0.05)?.time || 0);
};
$("next").onclick = () => {
  pause();
  if (p) seek(p.events.find((e) => e.time > t + 0.05)?.time || p.duration);
};
$("from").onclick = () => {
  if (p)
    cut(
      Math.min(t, p.duration - 0.2),
      Math.min(
        rangeAll ? 15 : +$("length").value,
        Math.max(0.2, p.duration - t),
      ),
    );
};
$("whole").onclick = () => {
  if (p)
    rangeAll ? cut(Math.min(t, p.duration - 15), 15) : cut(0, p.duration, true);
};
$("jump").onchange = (e) => {
  if (e.target.value !== "") {
    pause();
    seek(+e.target.value);
    $("from").click();
  }
};
for (const k of ["start", "length", "count", "quality"])
  $(k).oninput = () => {
    if (["start", "length"].includes(k)) rangeAll = false;
    updateRange();
  };
$("random").onclick = () =>
  plan(
    {
      rule: $("rule").value,
      policy: newPolicy(),
      seat: +$("seat").value,
      room: "random",
      style: "random",
      light: "random",
      layout: $("layout").value,
    },
    false,
    null,
  );
$("reshot").onclick = () => plan({ ...p.config, motion: null }, true);
$("recast").onclick = () =>
  plan({ ...p.config, visual: null, cast: null }, true);
$("recam").onclick = () => plan({ ...p.config, camera: null }, true);
$("apply").onclick = () => {
  const cfg = config();
  plan(cfg, false, cfg.seed === p.config.seed ? source : null);
};
for (const k of keys)
  $(k).onchange = () => {
    if (k === "rule") $("policy").value = $("rule").value === "cs" ? "CS2" : "B11";
    plan(config(), k !== "rule", k === "rule" ? null : source);
  };
$("policy").onchange = () => plan(config(), false, null);
$("import").onclick = () => $("file").click();
$("file").onchange = async (e) => {
  try {
    const file = e.target.files[0];
    if (!file) return;
    if (file.size > 240000) throw Error("请选择单盘明局 JSON");
    const data = JSON.parse(await file.text());
    await plan({ rule: data.rule }, false, data);
  } catch (err) {
    showError(err.message);
  } finally {
    e.target.value = "";
  }
};
$("render").onclick = async () => {
  if (!p || busy) return;
  showError("");
  pause();
  try {
    const start = rangeAll ? 0 : +$("start").value,
      length = rangeAll ? 0 : +$("length").value;
    if (!rangeAll && !(length >= 0.1)) throw Error("请填写导出时长");
    $("render").disabled = true;
    await request("render", {
      key: p.key,
      start,
      length,
      count: +$("count").value,
      quality: $("quality").value,
    });
    await jobs();
    $("history").scrollIntoView({ behavior: "smooth" });
  } catch (err) {
    showError(err.message);
  } finally {
    $("render").disabled = false;
  }
};
function watch(url, title) {
  pause();
  $("viewtitle").textContent = title;
  const video = document.querySelector("video");
  video.src = url;
  $("viewer").showModal();
  video.play().catch(() => {});
}
$("sample").onclick = () => watch("/sample.mp4", "长沙碰九万 · 原样片");
$("close").onclick = () => $("viewer").close();
$("viewer").onclose = () => {
  const v = document.querySelector("video");
  v.pause();
  v.removeAttribute("src");
  v.load();
};
let prevJobs = "";
async function jobs() {
  try {
    const info = await request("jobs");
    const current = JSON.stringify(info);
    if (current === prevJobs) return;
    prevJobs = current;
    $("disk").textContent = "可用 " + info.free + " GiB";
    const items = $("jobs");
    items.innerHTML = info.jobs.length
      ? ""
      : "<p>尚未导出。先预览一盘，再选你要的片段。</p>";
    const states = {
      queued: "排队",
      running: "渲染中",
      paused: "暂停",
      failed: "失败",
      done: "已完成",
    };
    const pending = info.jobs.filter((j) =>
      ["queued", "running"].includes(j.state),
    ).length;
    $("queue").textContent = "导出记录" + (pending ? " · " + pending : "");
    for (const row of info.jobs) {
      const box = document.createElement("div");
      box.className = "job";
      items.append(box);
      const name = rules[row.rule] + " · " + (row.rule_version || row.rule + "-v1") +
        " · " + row.length.toFixed(1) + " 秒";
      const dir = "/runs/" + row.id + "/";
      const text = document.createElement("div");
      text.className = "space";
      box.append(text);
      text.textContent = name + "　" + states[row.state];
      const meta = document.createElement("small");
      text.append(meta);
      meta.textContent =
        new Date(row.created * 1000).toLocaleString("zh-CN") +
        " · " +
        row.format[1] +
        "p · #" +
        row.seed +
        "　" +
        (row.error || "");
      function button(label, fn) {
        const b = document.createElement("button");
        b.textContent = label;
        b.onclick = fn;
        box.append(b);
      }
      if (row.state === "done") {
        button("播放", () => watch(dir + "video.mp4", name));
        for (const [f, label] of [
          ["video.mp4", "保存视频"],
          ["frames.jsonl", "逐帧标注"],
          ["events.json", "动作"],
          ["record.json", "牌谱"],
        ]) {
          const a = document.createElement("a");
          a.href = dir + f;
          a.download = row.id + "-" + f;
          a.textContent = label;
          box.append(a);
        }
      } else {
        const progress = document.createElement("progress");
        progress.max = row.total;
        progress.value = row.done;
        box.append(progress, " " + row.done + "/" + row.total);
        const running = ["running", "queued"].includes(row.state);
        button(running ? "暂停" : "续做", async () => {
          try {
            await request(running ? "pause" : "resume", { id: row.id });
            await jobs();
          } catch (e) {
            showError(e.message);
          }
        });
      }
      button("复现", async () => {
        if (busy) return;
        await plan({}, false, null, row.id);
        $("quality").value = row.quality;
        $("count").value = 1;
        cut(row.start, row.length);
        seek(row.start);
        scrollTo(0, 0);
      });
    }
  } catch (e) {
    $("disk").textContent = "本机服务未连接";
  }
}
$("path").textContent =
  "本机保存至 outputs/virtual-table/runs，关闭页面仍会继续。";
plan({ rule: "cs", room: "random", style: "random" });
jobs();
setInterval(jobs, 2200);

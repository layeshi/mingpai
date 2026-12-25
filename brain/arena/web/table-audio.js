import { code } from "./faces.js";

// One second per word, in the order defined by pack_voices.py. Male first,
// then female. Each language contains the same 40 words for both speakers.
const WORDS = 40;
const calls = new Map([
  ["PENG", 34],
  ["GANG", 35],
  ["OPEN", 35],
  ["UPGRADE", 35],
  ["HU", 36],
  ["SELF", 37],
]);
const alternating = "mfmf";

export function voiceSlot(events, { rule, claimed, order, voices = alternating } = {}) {
  // Only a confirmed discard supplies a tile name. Never speak the tiles for
  // a draw, exchange, pending kong, private self-draw or proposed response.
  for (const [seat, action] of events) {
    const [op, tile] = action.split(" ");
    let word = calls.get(op);
    if (op === "PLAY" && /^[WBT][1-9]$/.test(tile)) word = code(tile);
    if (rule === "sc") {
      if (op === "UPGRADE" || (op === "GANG" && claimed >= 0)) word = 38; // 刮风
      if (op === "GANG" && claimed === -1) word = 39; // 下雨
    }
    // For simultaneous wins play one 胡 in the first winner's voice.
    if (word !== undefined) return word + (voices[order?.[seat] ?? seat] === "f" ? WORDS : 0);
  }
  return -1;
}

async function loadPack(ctx, language) {
  const response = await fetch("/voices/" + language + ".mp3");
  if (!response.ok) throw Error("voice pack");
  const buffer = await ctx.decodeAudioData(await response.arrayBuffer());
  if (Math.abs(buffer.duration - 2 * WORDS) > 0.1) throw Error("incomplete voice pack");
  // Ignore silence around each word without altering the pitch or speed.
  const pcm = buffer.getChannelData(0);
  const rate = buffer.sampleRate;
  const clips = Array.from({ length: 2 * WORDS }, (_, i) => {
    let start = i * rate,
      end = Math.min(pcm.length, start + rate);
    while (start < end && Math.abs(pcm[start]) < 0.003) start++;
    while (end > start && Math.abs(pcm[end - 1]) < 0.003) end--;
    if (end === start) throw Error("empty voice slot");
    const offset = Math.max(i, start / rate - 0.025);
    return { offset, duration: Math.min(i + 1, end / rate + 0.025) - offset };
  });
  return { buffer, clips };
}

function tone(ctx, op, volume, track) {
  const emphasis = ["PENG", "CHI", "GANG", "HU", "SELF", "OPEN", "BU"].includes(op);
  for (let i = 0; i < (emphasis ? 2 : 1); i++) {
    const start = ctx.currentTime + i * 0.095;
    const o = ctx.createOscillator(),
      g = ctx.createGain();
    o.frequency.value = (op === "DRAW" ? 480 : emphasis ? 1020 : 780) + i * 185;
    o.frequency.exponentialRampToValueAtTime(225, start + 0.045);
    g.gain.setValueAtTime(0.0001, start);
    g.gain.exponentialRampToValueAtTime(volume, start + 0.003);
    g.gain.exponentialRampToValueAtTime(0.0001, start + 0.07);
    o.connect(g).connect(ctx.destination);
    track(o);
    o.start(start);
    o.stop(start + 0.08);
  }
}

const pref = "mingju.table.voice";
function read(key, fallback) {
  try {
    return localStorage.getItem(key) || fallback;
  } catch {
    return fallback;
  }
}
function remember(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Browsers can disable storage. Keep the in-memory setting.
  }
}

export function tableAudio(select, cast, updateButton, report, preview) {
  const packs = new Map();
  const active = new Set();
  let ctx,
    pack,
    freeAt = 0,
    revision = 0;
  let previous = read(pref, "zh");
  if (![...select.options].some((o) => o.value === previous)) previous = "zh";
  select.value = "";
  let seats = read(pref + ".seats", alternating);
  if (!/^[mf]{4}$/.test(seats)) seats = alternating;
  cast.value = read(pref + ".cast", "seats");
  if (!cast.value) cast.value = "seats";
  const voices = () => (cast.value === "seats" ? seats : cast.value.repeat(4));

  function update() {
    cast.hidden = !select.value || select.value === "fx";
    document
      .getElementById("players")
      .classList.toggle("voiced", !cast.hidden && cast.value === "seats");
    updateButton(!!select.value);
  }

  function track(node) {
    active.add(node);
    node.onended = () => active.delete(node);
  }

  function stop() {
    revision++;
    for (const node of active) node.stop();
    active.clear();
    freeAt = 0;
  }

  function play(events, info = {}) {
    if (!select.value || document.hidden || ctx?.state !== "running") return;
    const slot = voiceSlot(events, { ...info, voices: voices() });
    const now = ctx.currentTime;
    const op = events.at(-1)[1].split(" ")[0];
    if (!pack || slot < 0) {
      tone(ctx, op, freeAt > now ? 0.045 : 0.17, track);
      return;
    }
    // Bound the queue during rapid manual play. Never speed up a recording.
    if (freeAt - now > 1) stop();
    const source = ctx.createBufferSource();
    source.buffer = pack.buffer;
    source.connect(ctx.destination);
    track(source);
    const start = Math.max(freeAt, now);
    const { offset, duration } = pack.clips[slot];
    source.start(start, offset, duration);
    freeAt = start + duration;
  }

  function audition(seat = 0) {
    if (preview()) play([[seat, "PLAY W3"]]);
  }

  function seatSelect(seat, wind) {
    const input = document.createElement("select");
    input.className = "speaker";
    input.setAttribute("aria-label", wind + "家报牌声音");
    input.add(new Option("男声", "m"));
    input.add(new Option("女声", "f"));
    input.value = seats[seat];
    input.onchange = () => {
      seats = seats.slice(0, seat) + input.value + seats.slice(seat + 1);
      remember(pref + ".seats", seats);
      stop();
      audition(seat);
    };
    return input;
  }

  async function choose(value) {
    stop();
    pack = null;
    select.value = value;
    update();
    if (!value) return;
    const ticket = revision;
    try {
      ctx ??= new AudioContext();
      await ctx.resume();
      if (select.value !== value) return;
      if (value !== "fx") {
        if (!packs.has(value)) packs.set(value, loadPack(ctx, value));
        const decoded = await packs.get(value);
        if (select.value !== value) return;
        pack = decoded;
      }
      previous = value;
      remember(pref, value);
      if (ticket === revision) audition();
    } catch {
      packs.delete(value);
      if (select.value !== value) return;
      select.value = ctx?.state === "running" ? "fx" : "";
      update();
      report(
        select.value
          ? "语音包加载失败，已切为仅音效。可重新选择语言重试。"
          : "浏览器未能开启声音，请重试。",
      );
    }
  }

  select.onchange = () => choose(select.value);
  cast.onchange = () => {
    stop();
    remember(pref + ".cast", cast.value);
    update();
    audition();
  };
  // Draw animations may start during the tail of a call. Limit how far
  // automatic play can run ahead of the voice at high viewing speeds.
  const delay = () => (pack ? Math.max(0, freeAt - ctx.currentTime - 0.35) * 1000 : 0);
  return { play, stop, delay, seatSelect, toggle: () => choose(select.value ? "" : previous) };
}

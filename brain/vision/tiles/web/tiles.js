"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("frame"),
  ctx = canvas.getContext("2d"),
  video = $("video");
const clean = document.createElement("canvas");
const reasons = {
  private: "他家手牌",
  carried: "移动待核对",
  truncated: "部分出画",
  small: "牌面太小",
  occluded: "疑似遮挡",
  uncertain: "牌名不确定",
  clear: "清晰",
};
const labels = { W: "万", B: "筒", T: "条" };
const help = "点选牌名或画面中的框，可核对位置和模型分数。";
let revision = 0,
  objectURL = null,
  result = null,
  running = false,
  selected = -1,
  task = null,
  timer;
const nameOf = (t) =>
  t.code
    ? t.code[1] + labels[t.code[0]]
    : t.surface === "back"
      ? "牌背"
      : reasons[t.state];
const kind = (t) =>
  t.code ? "faces" : t.surface === "back" ? "backs" : "review";
const pct = (val) => Math.round(val * 100) + "%";
const point = (t) =>
  [0, 1].map((k) => t.quad.reduce((sum, p) => sum + p[k] / 4, 0));
const sides = ["本人", "右家", "对家", "左家"];
const zones = {
  hand: "手牌",
  river: "牌河",
  meld: "副露",
  moving: "移动中",
  unknown: "区域待定",
  wall: "牌墙",
};
const groupName = (t) =>
  (["hand", "river", "meld"].includes(t.zone)
    ? sides[t.seat] || "座位待定"
    : "") + zones[t.zone];
const groupKey = (t) => t.zone + "-" + t.seat;
let session = null,
  focusId = null,
  scope = null,
  log = [],
  events = [],
  paths = new Map(),
  partial = false;
const uncertainDraws = new Set();
const trackLabel = (id) => String(id) + (uncertainDraws.has(id) ? "？" : "");
const previews = new Set();
function clearSource() {
  for (const preview of previews) {
    preview.onloadedmetadata = preview.onseeked = preview.onerror = null;
    preview.removeAttribute("src");
    preview.load();
  }
  previews.clear();
  $("sourcePanel").hidden = true;
  $("deskView").hidden = true;
  $("deskView").open = false;
  for (const desk of [$("firstDesk"), $("lastDesk")]) {
    desk.width = desk.height = 0;
    desk.parentElement.hidden = true;
    desk.nextElementSibling.textContent = "";
  }
  for (const box of [$("sourceCrop"), $("arrivalCrop")]) {
    box.hidden = true;
    box.getContext("2d").clearRect(0, 0, box.width, box.height);
  }
  $("source").textContent = "";
}
// Use the selected file in a separate decoder. Seeking the main player would
// reset the observation stream, and re-running inference would change its state.
function inspectSource(t, info) {
  pause();
  clearSource();
  $("sourcePanel").hidden = false;
  $("source").textContent = info;
  loadCrop(t, $("sourceCrop"), info);
  if (t.move) loadCrop({ id: t.id, ...t.move }, $("arrivalCrop"), info);
}
function compareButton(
  parent,
  label,
  earlier,
  firstId,
  later,
  lastId,
  explanation,
) {
  if (!earlier || !later) return;
  const button = document.createElement("button");
  button.textContent = label;
  button.onclick = () =>
    inspectSource(
      {
        id: firstId,
        frame: earlier.frame,
        ms: earlier.t_ms,
        move: { id: lastId, frame: later.frame, ms: later.t_ms },
      },
      explanation +
        (earlier.frame === later.frame
          ? " · 同帧不同位置 · " + seconds(earlier.t_ms)
          : " · " + seconds(earlier.t_ms) + " → " + seconds(later.t_ms)),
    );
  parent.append(button);
}
function showLocation(desk, player, row, tile) {
  // Keep the original orientation and scale the outline with the source.
  desk.width = Math.min(1024, player.videoWidth);
  desk.height = Math.round(
    (desk.width * player.videoHeight) / player.videoWidth,
  );
  const g = desk.getContext("2d");
  g.drawImage(player, 0, 0, desk.width, desk.height);
  const [x, y] = point(tile);
  const sx = desk.width / row.size[0],
    sy = desk.height / row.size[1];
  const radius =
    Math.max(
      0.03 * desk.width,
      ...tile.quad.map(([a, b]) => Math.hypot((a - x) * sx, (b - y) * sy)),
    ) +
    0.008 * desk.width;
  g.beginPath();
  g.arc(x * sx, y * sy, radius, 0, Math.PI * 2);
  g.lineWidth = desk.width * 0.009;
  g.strokeStyle = "#152d28";
  g.stroke();
  g.lineWidth = desk.width * 0.005;
  g.strokeStyle = "#ffd957";
  g.stroke();
  desk.nextElementSibling.textContent = seconds(row.t_ms) + " · #" + tile.id;
  desk.parentElement.hidden = false;
  $("deskView").hidden = false;
}
function loadCrop(t, box, info) {
  const row = log.findLast((f) => f.frame === t.frame && f.t_ms === t.ms);
  const tile = row?.tiles.find((item) => item.id === t.id);
  const unavailable = () => {
    $("source").textContent = info + " · 来源画面暂时无法读取";
  };
  if (!row && log.length && t.frame < log[0].frame) {
    $("source").textContent = info + " · 来源已超出最近 1200 帧的回看范围";
    return;
  }
  if (!tile || !objectURL) return unavailable();
  const player = document.createElement("video");
  previews.add(player);
  player.muted = true;
  player.playsInline = true;
  player.onerror = unavailable;
  player.onloadedmetadata = () => {
    player.currentTime = t.ms / 1000;
  };
  player.onseeked = () => {
    if (!previews.has(player)) return;
    const [x, y] = point(tile);
    const d =
      2.6 *
      Math.max(
        ...tile.quad.map(([a, b]) =>
          Math.max(Math.abs(a - x), Math.abs(b - y)),
        ),
      );
    const sx = player.videoWidth / row.size[0],
      sy = player.videoHeight / row.size[1];
    box
      .getContext("2d")
      .drawImage(
        player,
        (x - d / 2) * sx,
        (y - d / 2) * sy,
        d * sx,
        d * sy,
        0,
        0,
        box.width,
        box.height,
      );
    showLocation(
      box === $("sourceCrop") ? $("firstDesk") : $("lastDesk"),
      player,
      row,
      tile,
    );
    box.hidden = false;
    $("sourcePanel").scrollIntoView({ block: "nearest" });
  };
  player.src = objectURL;
}
function clearInventory() {
  clearSource();
  $("memoryWarning").hidden = true;
  $("memoryWarning").textContent = "";
  $("updates").hidden = $("handPending").hidden = true;
  $("updateList").replaceChildren();
  $("sampling").hidden = true;
  $("inventory").hidden =
    $("reviewNotice").hidden =
    $("withheld").hidden =
      true;
  $("withheld").replaceChildren();
  $("riverReview").replaceChildren();
  $("riverReview").hidden = true;
  $("memoryRows").replaceChildren();
  $("source").textContent = $("reviewNotice").textContent = "";
}
const seconds = (ms) => (ms / 1000).toFixed(2) + " 秒";
const showCodes = (codes) => codes.map((code) => nameOf({ code })).join("、");
function transferText(t) {
  return (
    sides[t.move.source] +
    "牌河 " +
    seconds(t.ms) +
    " → " +
    sides[t.seat] +
    "副露 " +
    seconds(t.move.ms)
  );
}
const frameAt = (n) => log.findLast((f) => f.frame === n);
function compareMove(parent, label, origin, dest, note) {
  const from = frameAt(origin.frame),
    to = frameAt(dest.frame);
  if (!from || !to) {
    parent.append(" · 来源超出当前回看范围");
    return;
  }
  compareButton(parent, label, from, origin.id, to, dest.id, note);
}

function moveUpdate(li, u, row) {
  const at = seconds(u.ms) + "　";
  if (u.kind === "transfer_pending") {
    const info =
      sides[u.source] +
      nameOf(u) +
      "原位保留，" +
      sides[u.seat] +
      "的两次读数都没有牌名";
    li.textContent = at + info;
    if (u.origin_frame != null)
      compareMove(li, "核对编号", { frame: u.origin_frame, id: u.id }, u, info);
  } else if (u.kind === "called_set") {
    const info =
      sides[u.seat] +
      "三处实读与取牌相符，复核为" +
      showCodes(u.arrivals.map((t) => t.code));
    li.textContent = at + info;
    compareMove(
      li,
      "对照小牌",
      { id: u.origin.id, frame: u.origin.origin_frame },
      u.arrivals[0],
      info,
    );
  } else if (u.kind === "face_dispute") {
    const info = sides[u.seat] + "小牌读数冲突，暂保留原副露";
    li.textContent = at + info;
    compareMove(li, "比较读数", u.prior[0], u.arrivals[0], info);
  } else if (u.kind === "hand_separated") {
    const info = "本人手牌已离手，副露旁有第四个独立位置，是否成杠仍需核对";
    li.textContent = at + info;
    compareMove(
      li,
      "核对离手",
      u.removed[0],
      { frame: u.frame, id: u.positions[0].ids[0] },
      info,
    );
  } else if (u.kind === "kong_pending") {
    const extra = u.arrivals.find((t) => !u.previous_set.ids.includes(t.id));
    const info =
      sides[u.previous_set.seat] +
      nameOf(u.arrivals[0]) +
      "的第四张待核对，暂时保留碰牌";
    li.textContent = at + info;
    if (extra) compareMove(li, "比较碰牌和候选", u.prior[0], extra, info);
  } else if (u.kind === "fourth_checked") {
    const info =
      sides[u.observation.seat] + nameOf(u.observation) + "的第四个位置已确认";
    li.textContent = at + info;
    compareMove(
      li,
      "对照第四张",
      { frame: u.first_frame, id: u.observation.id },
      { frame: u.frame, id: u.observation.id },
      info +
        (u.mode === "positions"
          ? " · 两次看到四个位置，遮挡时保留原读数"
          : " · 分别读到同一张牌"),
    );
  } else if (u.kind === "kong_reverted") {
    const info =
      sides[u.removed.seat] +
      nameOf(u.removed) +
      "恢复为碰，第四张连续读为" +
      nameOf(u.contrary.at(-1));
    li.textContent = at + info;
    compareMove(li, "核对撤销依据", u.removed, u.contrary.at(-1), info);
  } else if (u.kind === "additional_set") {
    const other = u.occupied.at(-1);
    const info =
      "本人另有一组副露 " +
      showCodes(u.arrivals.map((t) => t.code)) +
      "，原组保留";
    li.textContent = at + info;
    compareMove(
      li,
      "核对两组位置",
      { frame: other.frame, id: other.ids[0] },
      u.arrivals[0],
      info + " · 两组没有共用同一位置，来源单独核对",
    );
  } else if (u.kind === "staggered_set") {
    const info =
      sides[u.seat] + "的" + nameOf(u.arrivals[0]) + "分次看清三个位置";
    li.textContent = at + info;
    u.pairs.forEach(([a, b], i) =>
      compareMove(
        li,
        "同框 " + (i + 1),
        a,
        b,
        info + " · 三对同框位置相互核对",
      ),
    );
  } else if (u.kind === "chow_taken") {
    const info =
      sides[u.seat] +
      "吃进" +
      sides[u.origin.seat] +
      "的" +
      nameOf(u.origin) +
      "，原牌河扣除一张";
    li.textContent = at + info;
    compareMove(
      li,
      "查看原位和顺子",
      u.removed,
      u.arrivals.find((t) => t.code === u.origin.code),
      info + " · 原位有遮挡和移动，另两张从手牌区移入",
    );
  } else if (u.kind === "exchange_row") {
    const info = "重新看清换牌后的整排手牌";
    li.textContent =
      at + info + " · " + showCodes(u.removed) + " 换入 " + showCodes(u.added);
    compareMove(
      li,
      "换牌前后",
      u.prior.find((t) => u.removed.includes(t.code)),
      u.arrivals.find((t) => u.added.includes(t.code)),
      info + " · 只核对两次牌面，未判断是哪张实体牌换入",
    );
  } else if (u.kind === "edge_return" || u.kind === "held_departure") {
    const info =
      nameOf(u.origin) +
      (u.kind === "edge_return"
        ? "在手牌中重新看清，同名牌分别保留"
        : "从手牌移入本人牌河");
    li.textContent = at + info;
    compareMove(
      li,
      u.kind === "edge_return" ? "核对重新入镜" : "查看离手和落点",
      u.origin,
      u.observation,
      info,
    );
  } else if (u.kind === "separate_groups") {
    const info = sides[u.seat] + "的顺子与刻子各有" + nameOf(u) + "，保留两组";
    li.textContent = at + info;
    compareMove(
      li,
      "分开核对两组",
      u.chow.find((t) => t.code === u.code),
      u.pung[0],
      info + " · 六张牌分别可见，没有把顺子中的同名牌计为杠",
    );
  } else if (u.kind === "separate_row") {
    const info =
      "本人副露 " +
      showCodes(u.arrivals.map((t) => t.code)) +
      " · 与手牌之间有明显间隔";
    li.textContent = at + info;
    compareMove(
      li,
      "比对两排位置",
      u.arrivals[0],
      { frame: u.frame, id: u.hand },
      info + "。连续看清整组，未据此认定取自哪家",
    );
  } else if (u.kind === "brief_arrival") {
    const info =
      sides[u.removed.seat] +
      "牌河移出 " +
      nameOf(u.removed) +
      " · " +
      sides[u.seat] +
      "已看到整组";
    li.textContent = at + info;
    compareMove(
      li,
      "核对短暂停留",
      u.removed,
      u.arrivals[0],
      info + "。原位置有两次读数，未补报弃牌，单张去向待确认",
    );
  } else if (u.kind === "edge_read") {
    const info =
      sides[u.observation.seat] +
      "副露旁的小牌读成" +
      nameOf(u.observation) +
      "，暂不计入";
    li.textContent = at + info;
    compareMove(
      li,
      "查看组外读数",
      u.support[0],
      u.observation,
      info + " · 与刚确认的同组牌面不一致，未补猜第四张",
    );
  } else if (u.kind === "pending_hand_edge") {
    const info =
      "本人手牌短暂少见一张" + nameOf(u.observation) + "，沿用先前读数";
    li.textContent = at + info;
    const button = document.createElement("button");
    button.textContent = "看原手牌";
    button.onclick = () => inspectSource(u.observation, info);
    li.append(button);
  } else if (u.kind === "group_arrival") {
    const src = u.removed;
    const info =
      sides[src.seat] +
      "牌河移出 " +
      nameOf(src) +
      " · " +
      sides[u.seat] +
      "同时看清两张同名副露";
    li.textContent = at + info;
    compareMove(
      li,
      "查看接收方",
      src,
      u.arrivals.at(-1),
      info + "。原牌不再可见，仅核对张数，尚未确认单张去向",
    );
  } else if (u.kind === "hand_arrival") {
    const info = "本人副露看清三张" + nameOf(u.arrivals[0]) + "，手牌移出两张";
    li.textContent = at + info;
    u.removed.forEach((src, index) =>
      compareMove(
        li,
        "复核手牌 " + (index + 1),
        src,
        u.arrivals[index],
        info + " · 仅核对手牌数量，未确认单张去向",
      ),
    );
  } else if (u.kind === "river_reaffirmed") {
    const info =
      sides[u.origin.seat] +
      "牌河 " +
      nameOf(u.origin) +
      " · 连续 " +
      u.frames.length +
      " 帧确认原座位";
    li.textContent = at + info;
    compareMove(
      li,
      "复核原落点",
      u.origin,
      u.observation,
      info + "，未重复报出",
    );
  } else if (u.kind === "source_vacated") {
    const src = u.removed;
    const label = sides[src.seat] + "牌河移出 " + nameOf(src);
    const why =
      u.vacancy.length >= 2
        ? u.vacancy.length + " 帧显示原位置已空"
        : "原牌被遮挡，随后同时看清两张同名副露";
    li.textContent = at + label + " · " + sides[u.seat] + "副露可见";
    compareMove(
      li,
      "查看取牌依据",
      src,
      u.arrivals.at(-1),
      label + " · " + why + "。仅核对张数，单张去向待确认",
    );
  } else if (u.kind === "source_restored") {
    const info = nameOf(u.observation) + " · 在原牌河再次看清，恢复计数";
    li.textContent = at + info;
    compareMove(li, "查看恢复依据", u.removed, u.observation, info);
  } else if (u.kind === "pack_overlap") {
    const t = u.observation;
    const info = nameOf(t) + " · 与本人已确认副露的排列重合，未再计入手牌";
    li.textContent = at + info;
    const pack = { frame: u.reference_frame, id: u.reference_id };
    compareMove(
      li,
      "比对副露与手牌",
      pack,
      t,
      info + "。对照同组牌，不推断实体编号",
    );
  } else if (u.kind === "isolated_meld") {
    const t = u.observation;
    const info =
      sides[t.seat] + " " + nameOf(t) + " · 与同席副露距离和大小不符，暂不计入";
    li.textContent = at + info;
    compareMove(
      li,
      "查看同席位置",
      { frame: u.frame, id: u.support[0] },
      t,
      info,
    );
  } else if (u.kind === "occupied_river") {
    const info =
      sides[u.origin.seat] +
      "牌河 " +
      nameOf(u.origin) +
      " · 同一位置又读到" +
      nameOf(u.observation) +
      "，暂沿用原读数";
    li.textContent = at + info;
    compareMove(li, "核对冲突读数", u.origin, u.observation, info);
  } else if (u.kind === "river_retained") {
    const src = u.source;
    const where = sides[src.seat] + "牌河 " + nameOf(src);
    li.textContent =
      at + where + " · 已超过 30 秒，最近看清于 " + seconds(src.ms);
    compareMove(
      li,
      "核对保留依据",
      { frame: u.play_frame, id: src.id },
      src,
      where +
        " · 出牌后共 " +
        u.reads.length +
        " 帧清晰读数，右图为最后一次看清",
    );
    const later = frameAt(u.next_frame);
    const next = later?.changes.find((e) => e.kind === "discard");
    if (next)
      compareMove(
        li,
        "看下一次出牌",
        { frame: u.play_frame, id: src.id },
        { frame: u.next_frame, id: next.id },
        where + " · 随后" + sides[next.seat] + "打出 " + nameOf(next),
      );
  } else if (u.kind === "river_released") {
    li.textContent =
      at +
      sides[u.source.seat] +
      "牌河 " +
      nameOf(u.source) +
      (u.reason === "another_copy"
        ? " · 出现同名牌，停止沿用"
        : " · 位置证据变化，停止沿用");
  } else if (u.kind === "hand_return") {
    li.textContent =
      at + nameOf(u.current) + " · 在本人手牌中再次看清，撤回临时牌河记录";
    compareMove(
      li,
      "核对手牌回归",
      u.source,
      u.current,
      "连续两次在本人手牌中读到同一编号",
    );
  } else if (u.kind === "river_split") {
    li.textContent = at + nameOf(u.current) + " · 两处同时看清，分别计数";
    compareMove(
      li,
      "核对两张同名牌",
      u.sibling,
      u.current,
      "同一画面，两张同名牌分别在" +
        sides[u.sibling.seat] +
        "和" +
        sides[u.current.seat] +
        "牌河",
    );
  } else if (u.kind === "river_taken") {
    const src = u.removed;
    const info =
      sides[src.seat] +
      "牌河移出 " +
      nameOf(src) +
      " · " +
      sides[u.seat] +
      "副露 " +
      showCodes(u.codes);
    li.textContent = at + info + "（按张数核对）";
    compareMove(
      li,
      "核对移牌",
      src,
      u.arrival,
      info + " · 两处分别读到，未确认同一张实体牌",
    );
  } else if (u.kind === "hand_to_pack") {
    const info =
      "本人手牌扣除 " +
      showCodes(u.removed.map((t) => t.code)) +
      " · 已列入副露";
    li.textContent = at + info;
    for (const [i, src] of u.removed.entries()) {
      const target = row.memory.items.find(
        (t) => t.pack === u.pack && t.code === src.code,
      );
      if (target)
        compareMove(
          li,
          "手牌来源" + (u.removed.length > 1 ? " " + (i + 1) : ""),
          src,
          target,
          info + " · 仅核对数量，未确认同一张实体牌",
        );
    }
  } else if (u.kind === "river_seat_kept") {
    const info =
      nameOf(u.origin) +
      " · 画面位置变化，沿用" +
      sides[u.origin.seat] +
      "牌河";
    li.textContent = at + info;
    compareMove(
      li,
      "复核原座位",
      u.origin,
      u.observation,
      info + " · 此帧曾识别为" + sides[u.observation.seat],
    );
  } else if (u.kind === "pack_reacquired") {
    const previous = row.memory.updates.filter(
      (x) => x.kind === u.kind && x.pack === u.pack,
    );
    if (u !== previous[0]) return false;
    const info =
      sides[u.seat] + "副露换号 · 去掉 " + previous.length + " 张重复记录";
    li.textContent = at + info;
    const target = row.memory.items.find(
      (t) => t.pack === u.pack && t.code === u.removed.code,
    );
    if (target)
      compareMove(
        li,
        "核对换号",
        u.removed,
        target,
        info + " · 比较同组同名牌，未确认单张对应关系",
      );
  } else return false;
  return true;
}

const reviewLabels = {
  possible_take: "与上一家弃牌同名，可能正在被取走，暂缓报出",
  old_pair: "此前已经看清两张同名牌，转头后未重复报出",
  simultaneous_faces: "两张牌先后翻开，暂不计入弃牌",
  same_spot: "旧牌重新入镜，未重复报出",
  paired_flips: "相邻翻牌，未确认是弃牌",
  successive_flips: "同一座位接连翻牌，暂不计入弃牌",
  lost_proposal: "后续画面未确认，未计入弃牌",
};
function showRiverReview() {
  const box = $("riverReview");
  box.replaceChildren();
  const row = log.findLast((r) =>
    r.reviews?.some((n) => reviewLabels[n.reason]),
  );
  box.hidden = !row;
  if (!row) return;
  const notes = row.reviews.filter((n) => reviewLabels[n.reason]);
  const note = notes.at(-1),
    prior = note.prior;
  const names = notes.map(nameOf).join("、");
  const message =
    (sides[note.seat] || "座位待核") +
    " · " +
    names +
    " · " +
    reviewLabels[note.reason];
  box.textContent = seconds(row.t_ms) + "　" + message;
  if (note.reason === "possible_take") {
    compareMove(box, "对照前次弃牌", prior, note, message);
  } else if (note.reason === "old_pair") {
    const earlier = frameAt(note.prior_frames.at(-1));
    const seen = earlier?.tiles.find(
      (t) => t.zone === "river" && t.seat === note.seat && t.code === note.code,
    );
    if (seen)
      compareButton(
        box,
        "对照两张旧牌",
        earlier,
        seen.id,
        row,
        note.id,
        message + " · 请展开整桌位置核对",
      );
    else box.append(" · 来源超出当前回看范围");
  } else if (note.reason === "same_spot") {
    compareMove(
      box,
      "对照原位置",
      prior,
      note,
      message +
        " · 两次核对分别使用 " +
        prior.before.markers.length +
        "、" +
        prior.after.markers.length +
        " 张周围的牌",
    );
  } else if (note.reason === "lost_proposal") {
    const button = document.createElement("button");
    button.textContent = "核对候选";
    button.onclick = () => inspectSource(prior, message);
    box.append(button);
  } else compareMove(box, "核对翻牌", prior, note, message);
}

function showUpdates(m) {
  $("handPending").hidden = !m.hand_pending;
  showRiverReview();
  const list = $("updateList");
  list.replaceChildren();
  if (m.updates) {
    for (let i = log.length - 1; i >= 0 && list.children.length < 8; i--) {
      for (const update of log[i].memory.updates) {
        if (update.kind === "hand_unsettled") continue;
        const li = document.createElement("li");
        if (list.children.length >= 8) break;
        if (moveUpdate(li, update, log[i])) {
          list.append(li);
          continue;
        }
        if (update.kind === "pack_reacquired") continue;
        if (update.kind === "hand_confirmed") {
          li.textContent =
            seconds(update.ms) +
            "　本人手牌复核为 " +
            update.count +
            " 张" +
            (update.retained.length ? "，其中一张沿用同一编号的近期读数" : "");
        } else if (update.kind?.startsWith("pack_")) {
          const verb = {
            pack_confirmed: "确认副露",
            pack_upgraded: "看清第四张，记为杠",
            pack_corrected: "更正副露",
            pack_disputed: "副露读数不一致，保留原记录",
          }[update.kind];
          if (!verb) continue;
          li.textContent =
            seconds(update.ms) +
            "　" +
            sides[update.seat] +
            verb +
            " · " +
            (update.previous.length
              ? showCodes(update.previous) +
                (update.kind === "pack_disputed" ? "，新读数为 " : " → ")
              : "") +
            showCodes(update.codes);
        } else if (update.kind === "hand_replaced") {
          li.textContent =
            seconds(update.ms) +
            "　手牌变化 · 少了 " +
            showCodes(update.removed) +
            "，多了 " +
            showCodes(update.added);
        } else if (update.kind === "hand_to_meld_count") {
          li.textContent =
            seconds(update.ms) +
            "　本人副露增加，手牌少计一张" +
            nameOf(update) +
            " · 仅调整张数，未确认同一张牌";
        } else if (update.kind === "river_to_meld") {
          const { id, source, seat, code, frame, ms } = update;
          li.textContent =
            seconds(ms) +
            "　" +
            sides[source] +
            "牌河 → " +
            sides[seat] +
            "副露 · " +
            nameOf(update) +
            "　#" +
            id;
          const earlier = log.findLast((f) => f.frame === update.origin_frame);
          if (earlier) {
            const linkRow = log.findLast(
              (f) =>
                f.frame > earlier.frame &&
                f.frame <= frame &&
                f.tiles.some(
                  (t) =>
                    t.id === id &&
                    ["river_gap", "slot_swap"].includes(t.link_reason),
                ),
            );
            const link = linkRow?.tiles.find((t) => t.id === id);
            const note = link
              ? " · 换号接续 #" + link.old_id + " → #" + id + "，待核对"
              : "";
            li.textContent += note;
            const t = {
              id,
              code,
              seat,
              frame: earlier.frame,
              ms: earlier.t_ms,
              move: { source, frame, ms },
            };
            const button = document.createElement("button");
            button.textContent = "对照画面";
            button.onclick = () =>
              inspectSource(t, nameOf(t) + "　" + transferText(t) + note);
            li.append(button);
            if (link?.probe_frame != null) {
              compareButton(
                li,
                "复查小牌",
                log.findLast((f) => f.frame === link.probe_frame),
                link.probe_id,
                linkRow,
                id,
                nameOf(t) + " · 两次局部复查读数一致，换号仍需人工核对",
              );
            }
          }
        } else continue;
        list.append(li);
      }
    }
  }
  $("updates").hidden = !list.children.length;
}
function markConflicts(m) {
  const warning = $("memoryWarning");
  warning.hidden = !m.conflict;
  warning.textContent = "";
  const groups = new Map();
  const conflicts = new Set();
  if (!m.conflict) return conflicts;
  for (const t of m.items) {
    const zone = groupName(t);
    if (!groups.has(t.code)) groups.set(t.code, new Map());
    const locations = groups.get(t.code);
    locations.set(zone, 1 + (locations.get(zone) || 0));
  }
  const lines = [];
  for (const [code, locations] of groups) {
    const total = Array.from(locations.values()).reduce((s, n) => s + n, 0);
    if (total <= 4) continue;
    conflicts.add(code);
    lines.push(
      nameOf({ code }) +
        " 共 " +
        total +
        " 张，" +
        Array.from(locations, ([zone, n]) => zone + " " + n + " 张").join("、"),
    );
  }
  warning.textContent =
    lines.join("。") + "。同种牌最多四张，请点选红框中的牌核对来源。";
  return conflicts;
}
function showInventory(data) {
  const m = data.memory;
  if (!m) return clearInventory();
  $("inventory").hidden = $("sampling").hidden = false;
  $("memoryCounts").textContent =
    m.items.length + " 张 · 其中 " + m.stale + " 张沿用旧记录";
  const conflicts = markConflicts(m);
  showUpdates(m);
  const pending = data.tiles.filter((t) => t.pending_landing).length;
  const recent = log.findLast(
    (f) => data.t_ms - f.t_ms <= 4000 && f.reviews?.length,
  );
  const notice = recent?.reviews
    .map((r) => {
      if (reviewLabels[r.reason]) return "";
      switch (r.reason) {
        case "continuous_hand":
          return "连续两帧看清完整手牌，已核对边缘的 " + r.ids.length + " 张";
        case "paired_landing":
        case "same_seat_landing":
          return "已区分两张同名牌，可在弃牌记录中查看原位置";
        case "unconfirmed_source":
          return "";
        case "seat_unseen":
        case "seat_conflict": {
          if (!data.tiles.some((t) => t.id === r.id && t.seat_pending))
            return "";
          return (
            (r.reason === "seat_unseen"
              ? "暂未看到对应座位的手牌"
              : "座位读数不一致") +
            "，正在复核 #" +
            r.id
          );
        }
        case "batch":
          return r.count + " 张手牌同时移出，疑似摊牌，暂缓记录";
        case "cluster":
          return r.count + " 张相邻牌同时出现，未记作弃牌";
        case "multiple":
          return sides[r.seat] + "有多张牌接连落下，未记作弃牌";
        default:
          return sides[r.seat] + "疑似摊牌，新出现的牌待核对";
      }
    })
    .filter(Boolean)
    .join("。");
  const missing = log.findLast((f) =>
    f.reviews?.some((r) => r.reason === "unconfirmed_source"),
  );
  const hold = $("withheld");
  hold.hidden = !missing;
  hold.replaceChildren();
  if (missing) {
    for (const r of missing.reviews.filter(
      (r) => r.reason === "unconfirmed_source",
    )) {
      const line = document.createElement("div");
      const note =
        seconds(missing.t_ms) +
        "　" +
        nameOf(r) +
        (r.nearby_id != null
          ? " · 手里另有同名牌，邻近的翻牌也待核对，未计入弃牌"
          : " · 未确认从手牌移出，未计入弃牌");
      line.textContent = note;
      const button = document.createElement("button");
      button.textContent = "查看来源";
      button.onclick = () =>
        inspectSource(
          { id: r.id, frame: missing.frame, ms: missing.t_ms },
          note,
        );
      line.append(button);
      if (r.nearby_id != null) {
        const prior = log.findLast(
          (f) =>
            f.frame < missing.frame &&
            f.reviews?.some(
              (item) =>
                item.reason === "unconfirmed_source" && item.id === r.nearby_id,
            ),
        );
        compareButton(
          line,
          "比较相邻牌",
          prior,
          r.nearby_id,
          missing,
          r.id,
          "两次翻牌来源待核对，均未计入弃牌",
        );
      }
      hold.append(line);
    }
  }
  $("reviewNotice").textContent = [
    m.turn?.state === "pending"
      ? "手牌暂时被遮挡，保留上次整手，等待离手依据。"
      : m.turn?.state === "stale"
        ? "旧手牌未能再次确认，暂不用于教学。"
        : "",
    notice,
    data.tiles.some((t) => uncertainDraws.has(t.id))
      ? "带问号的编号无法确认牌墙来源"
      : "",
    pending ? pending + " 张疑似弃牌，等待后续画面" : "",
  ]
    .filter(Boolean)
    .join("。");
  $("reviewNotice").hidden = !$("reviewNotice").textContent;
  const rows = $("memoryRows");
  rows.replaceChildren();
  if (!m.items.length) {
    rows.textContent = "还没有连续确认的牌，请继续识别。";
    return;
  }
  function addRow(title, items, pack) {
    if (!items.length) return;
    const label = document.createElement("span");
    label.textContent = title;
    const list = document.createElement("div");
    if (pack) {
      list.dataset.pack = pack.pack;
      list.classList.add("pack");
      if (pack.disputed) list.classList.add("disputed");
    }
    for (const t of items.sort(
      (a, b) => a.code.localeCompare(b.code) || a.id - b.id,
    )) {
      const button = document.createElement("button");
      button.textContent = nameOf(t);
      const old = t.ms < data.t_ms;
      button.classList.toggle("past", old);
      button.classList.toggle("conflict", conflicts.has(t.code));
      let info = t.move
        ? nameOf(t) + "　" + transferText(t)
        : label.textContent +
          " · " +
          nameOf(t) +
          "　#" +
          trackLabel(t.id) +
          "　记录于 " +
          (t.ms / 1000).toFixed(2) +
          " 秒" +
          (old
            ? " · 距当前 " + ((data.t_ms - t.ms) / 1000).toFixed(1) + " 秒"
            : " · 当前帧");
      if (t.retained_river) {
        const proof = t.retained_river;
        button.classList.add("retained");
        button.textContent += " · 保留";
        info +=
          " · 已超过 30 秒，出牌时有 " +
          proof.reads.length +
          " 帧清晰读数，随后看到另一家出牌";
        const next = frameAt(proof.next_frame);
        if (next) info += "（" + seconds(next.t_ms) + "）";
      }
      button.title = info;
      button.setAttribute(
        "aria-label",
        (conflicts.has(t.code) ? "张数冲突 · " : "") + info,
      );
      const renewed =
        t.zone === "river" &&
        frameAt(t.frame)?.tiles.find((a) => a.id === t.id)?.renewed_read;
      if (renewed) {
        button.classList.add("renewed");
        button.textContent += " · 复核";
        const note = info + " · 重现读数与原座位一致，未重复报出";
        button.title = note;
        button.setAttribute(
          "aria-label",
          (conflicts.has(t.code) ? "张数冲突 · " : "") + note,
        );
        button.onclick = () =>
          inspectSource({ ...renewed.origin, move: t }, note);
      } else button.onclick = () => inspectSource(t, info);
      list.append(button);
    }
    if (pack) {
      const note = document.createElement("small");
      note.textContent = pack.disputed
        ? "读数有分歧 · 保留原记录，请核对"
        : pack.ms === data.t_ms
          ? "本帧已核对 · 点牌看来源"
          : "上次核对距今 " + ((data.t_ms - pack.ms) / 1000).toFixed(1) + " 秒";
      list.append(note);
    }
    rows.append(label, list);
  }
  for (const zone of ["hand", "river", "meld"]) {
    for (const [seat, side] of sides.entries()) {
      const items = m.items.filter((t) => t.zone === zone && t.seat === seat);
      if (!items.length) continue;
      const sets =
        zone === "meld" ? (m.packs || []).filter((g) => g.seat === seat) : [];
      for (const pack of sets) {
        const kind = { pung: "碰", chow: "吃", kong: "杠" }[pack.kind];
        addRow(
          side + " · " + kind,
          items.filter((t) => t.pack === pack.pack),
          pack,
        );
      }
      addRow(
        side + zones[zone] + (sets.length ? "散牌" : ""),
        items.filter((t) => t.pack == null),
      );
    }
  }
}
const practice =
  typeof DesktopResumeBook !== "undefined"
    ? new DesktopResumeBook()
    : typeof RecheckedBook !== "undefined"
      ? new RecheckedBook()
      : typeof TurnBook !== "undefined"
        ? new TurnBook()
        : typeof ReplayBook !== "undefined"
          ? new ReplayBook()
          : typeof PracticeBook === "undefined"
            ? null
            : new PracticeBook();
const teaching =
  typeof PriorityReview !== "undefined"
    ? new PriorityReview(practice)
    : typeof ResumeReview !== "undefined"
      ? new ResumeReview(practice)
      : typeof ContinuityReview !== "undefined"
        ? new ContinuityReview(practice)
        : typeof TurnReview !== "undefined"
          ? new TurnReview(practice)
          : typeof Teaching === "undefined"
            ? null
            : new Teaching(practice);
let lastBoard = "";
function closePracticeEditor() {
  $("practiceEditor").hidden = true;
  $("practiceEditor").replaceChildren();
  $("practiceEditor").onsubmit = null;
}
function resetPractice(clearRecords = true) {
  if (clearRecords) practice?.reset();
  teaching?.reset();
  lastBoard = "";
  closePracticeEditor();
  $("practice").hidden = true;
  for (const id of [
    "practiceList",
    "practiceHint",
    "practiceCount",
    "practiceState",
    "practiceFeedback",
  ])
    $(id).replaceChildren();
  $("practiceOnly").checked = false;
  $("practice").querySelector("details").open = false;
  $("practiceUndo").disabled =
    $("practiceRedo").disabled =
    $("practiceSave").disabled =
      true;
}
function actionName(e) {
  const who = sides[e.seat] ?? "";
  const codes = showCodes(e.codes || []);
  if (e.basis === "chow_source")
    return "从右家吃牌追认本人打出 " + codes + "（时点待核对）";
  if (e.basis === "paired_pan")
    return who + "打出 " + codes + "（转头前后相邻两张复核）";
  if (e.type === "play")
    return (
      who +
      "打出 " +
      codes +
      (e.basis === "river_reads"
        ? "（牌河复读补记）"
        : e.basis === "manual"
          ? "（人工补记）"
          : "")
    );
  if (e.type === "move") return who + "取牌 " + codes;
  if (e.type === "gap" || e.type === "check")
    return [who, codes, e.reason].filter(Boolean).join(" · ");
  return (
    who +
    (e.type === "change" ? "更正为" : "") +
    (PracticeBook.meld(e.codes) || "副露") +
    " " +
    codes
  );
}
function practiceButton(text, fn) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = text;
  button.onclick = fn;
  return button;
}
function practiceChange(msg) {
  closePracticeEditor();
  renderPractice();
  $("practiceFeedback").textContent = msg;
}
function editPractice(item, items) {
  pause();
  teaching?.invalidate();
  closePracticeEditor();
  const form = $("practiceEditor");
  form.hidden = false;
  $("practiceFeedback").textContent = "";
  const title = document.createElement("b");
  title.textContent = seconds(item.ms) + " · " + actionName(item);
  form.append(title);
  const fields = document.createElement("div");
  fields.className = "practiceFields";
  fields.classList.add("practiceInputs");
  form.append(fields);
  function field(name, options, value) {
    const label = document.createElement("label");
    label.append(name);
    const sel = document.createElement("select");
    sel.setAttribute("aria-label", name);
    for (const [k, v] of options) sel.add(new Option(v, k));
    sel.value = String(value);
    label.append(sel);
    if (name === "来源弃牌") label.classList.add("practiceSource");
    fields.append(label);
    return sel;
  }
  const controls = document.createElement("div");
  controls.className = "practiceFields";
  const commit = (patch, msg) => {
    practice.edit(item.editKey ?? item.key, patch);
    practiceChange(msg);
  };
  const pendingSeat = item.basis === "seat_pending";
  if (["play", "set", "change"].includes(item.type) || pendingSeat) {
    const seat = field(
      "座位",
      [
        ...(pendingSeat ? [["", "选择座位"]] : []),
        ...sides.map((v, k) => [k, v]),
      ],
      item.seat ?? "",
    );
    const tileOptions = Object.keys(labels).flatMap((s) =>
      Array.from({ length: 9 }, (_, i) => [
        s + (i + 1),
        nameOf({ code: s + (i + 1) }),
      ]),
    );
    const codes = item.codes.map((c, i) =>
      field(
        item.codes.length === 1 ? "牌名" : "第" + (i + 1) + "张",
        tileOptions,
        c,
      ),
    );
    let from;
    if (item.type === "set") {
      const choices = items
        .filter(
          (e) =>
            e.type === "play" &&
            !e.ignored &&
            !e.resolved &&
            e.frame <= item.frame,
        )
        .reverse()
        .map((e) => [e.key, seconds(e.ms) + " " + actionName(e)]);
      if (item.codes.length === 4) choices.unshift(["self", "已确认自行成杠"]);
      from = field(
        "来源弃牌",
        [["", "来源待核对"], ...choices],
        item.from ?? "",
      );
    }
    const save = document.createElement("button");
    save.type = "submit";
    save.className = "primary";
    save.textContent =
      pendingSeat && !item.accepted ? "确认弃牌并重算" : "保存并重算";
    controls.append(save);
    const warning = document.createElement("span");
    warning.setAttribute("role", "alert");
    form.append(warning);
    form.onsubmit = (event) => {
      event.preventDefault();
      const values = codes.map((el) => el.value);
      if (values.length > 1 && !PracticeBook.meld(values)) {
        warning.textContent = "请核对牌名，这几张牌无法组成吃、碰或杠。";
        return;
      }
      if (seat.value === "") {
        warning.textContent = "请先回看画面，选择实际打出这张牌的座位。";
        return;
      }
      const patch = { seat: Number(seat.value), codes: values, ignored: false };
      if (pendingSeat) patch.accepted = true;
      if (from) patch.from = from.value;
      commit(patch, "已按更正内容重算本段牌谱。");
    };
  } else if (item.type === "check") {
    controls.append(
      practiceButton("已核对，保留原记录", () =>
        commit({ checked: true }, "已记录核对结果。"),
      ),
    );
  }
  if (item.type !== "gap") {
    controls.append(
      practiceButton(item.ignored ? "恢复记录" : "标为误报", () =>
        commit(
          { ignored: !item.ignored },
          item.ignored ? "已恢复并重算。" : "已排除误报并重算。",
        ),
      ),
    );
  }
  controls.append(practiceButton("取消", closePracticeEditor));
  form.append(controls);
  form.querySelector("select,button").focus();
  form.scrollIntoView({ block: "nearest" });
}
function renderPractice() {
  const record = practice.replay();
  teaching?.reconcile(record);
  teaching?.refresh();
  const { items, pending, blocked, counts, rivers, melds } = record;
  $("practice").hidden = false;
  $("practiceUndo").disabled = !practice.undoStack.length;
  $("practiceRedo").disabled = !practice.redoStack.length;
  $("practiceSave").disabled = !items.length && !teaching;
  const visible = items.filter((e) => !e.resolved && !e.used);
  const plays = visible.filter(
    (e) => e.type === "play" && !e.ignored && !e.pending,
  );
  $("practiceCount").textContent =
    plays.length +
    " 次弃牌 · " +
    melds.flat().length +
    " 组副露 · " +
    pending +
    " 项待核对";
  const last = plays.at(-1);
  const hint = $("practiceHint");
  hint.classList.toggle("wait", !!blocked);
  if (blocked)
    hint.textContent =
      "复盘提示已暂停 · " + blocked + "。请查看待核对记录或重新播放。";
  else if (last) {
    const code = last.codes[0];
    hint.textContent =
      "复盘提示 · " +
      actionName(last) +
      "。本段牌河与副露共记录 " +
      counts[code] +
      " 张" +
      nameOf({ code }) +
      "，被取走的牌只算一次。";
  } else
    hint.textContent =
      "连续识别后在此查看弃牌与吃碰杠。点「更正」可暂停、改牌和撤销。";
  $("practiceState").replaceChildren(
    ...sides.map((side, i) => {
      const p = document.createElement("div");
      p.textContent =
        side +
        "　牌河 " +
        (showCodes(rivers[i]) || "—") +
        "　副露 " +
        (melds[i].map((m) => m.kind + " " + showCodes(m.codes)).join(" / ") ||
          "—");
      return p;
    }),
  );
  const list = $("practiceList");
  const rows = visible
    .filter((e) => !$("practiceOnly").checked || e.pending)
    .reverse();
  list.replaceChildren(
    ...rows.map((e) => {
      const li = document.createElement("li");
      if (e.pending) li.className = "pending";
      const time = document.createElement("time");
      time.textContent = seconds(e.ms);
      const main = document.createElement("span");
      const state = e.ignored
        ? "误报已排除"
        : e.pending
          ? e.reason === e.pending
            ? "待核对"
            : e.pending
          : e.checked
            ? "已核对"
            : practice.edits.has(e.editKey ?? e.key)
              ? "已更正"
              : e.taken
                ? "已取走"
                : "";
      main.textContent =
        (e.sourceOnly ? "追认来源 · " : "") +
        actionName(e) +
        (state ? " · " + state : "");
      li.append(time, main);
      const src = items.find((p) => p.key === e.from && !p.resolved);
      if (e.ref)
        li.append(
          practiceButton(src?.ref ? "对照来源" : "看画面", () => {
            const proof = src?.ref ? { ...src.ref, move: e.ref } : e.ref;
            inspectSource(
              proof,
              (src?.ref ? actionName(src) + " → " : "") +
                actionName(e) +
                " · " +
                seconds(e.ms),
            );
          }),
        );
      if (e.type !== "gap" && !e.sourceOnly)
        li.append(
          practiceButton(e.type === "check" ? "核对" : "更正", () =>
            editPractice(e, items),
          ),
        );
      return li;
    }),
  );
  if (!rows.length && $("practiceOnly").checked)
    list.textContent = "没有待核对的记录。";
}
function recordPractice(row) {
  if (
    !practice ||
    !["v17", "v18", "v182", "v183", "v184", "v19", "v20", "v21"].includes(
      row.profile,
    ) ||
    row.duplicate
  )
    return;
  if (practice.rule != null && teaching?.request) teaching.invalidate();
  const before = practice.entries;
  practice.ingest(row);
  if (practice.entries !== before) resetPractice(false);
  teaching?.observeEstimate?.(row);
  const signature = [practice.entries.length, practice.blocked].join("/");
  if (
    signature !== lastBoard ||
    (teaching && (!running || row.frame % 5 === 0))
  ) {
    $("practiceFeedback").textContent = "";
    renderPractice();
    lastBoard = signature;
  }
}
$("practiceUndo").onclick = () => {
  pause();
  practice.undo();
  practiceChange("已撤销上次更正。");
};
$("practiceRedo").onclick = () => {
  pause();
  practice.redo();
  practiceChange("已重做更正。");
};
$("practiceOnly").onchange = () => {
  closePracticeEditor();
  renderPractice();
};
$("practiceSave").onclick = () => {
  pause();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(practice.export(), null, 2)], {
      type: "application/json",
    }),
  );
  link.download = teaching
    ? "mingju-practice-v18.json"
    : "mingju-practice-v17.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

function forget() {
  resetPractice();
  clearInventory();
  if (session) {
    fetch("/forget", {
      method: "POST",
      headers: { "Content-Type": "image/jpeg", "X-Session": session },
      keepalive: true,
    }).catch(() => {});
  }
  session = null;
  paths.clear();
  uncertainDraws.clear();
  log = [];
  events = [];
  partial = false;
  scope = null;
  focusId = null;
  $("events").replaceChildren();
  $("export").disabled = true;
  $("continuity").textContent =
    "打开录像并连续播放后记录轨迹，拖动进度会重新编号。";
}
function record(data) {
  if (data.reset || running) clearSource();
  if (data.reset || (log.length && data.segment !== log.at(-1).segment)) {
    paths.clear();
    uncertainDraws.clear();
    log = [];
    events = [];
    focusId = null;
    scope = null;
    partial = true;
  }
  if (!data.duplicate) {
    log.push(data);
    if (log.length > 1200) {
      log.shift();
      partial = true;
    }
    for (const t of data.tiles) {
      if (t.link_reason === "wall_gap") {
        // Keep the raw observer record for auditing, but never draw an
        // unverified link from a wall back to a player's hand.
        uncertainDraws.add(t.id);
        paths.delete(t.id);
        if (focusId === t.id) focusId = null;
      }
      const trail = paths.get(t.id) || [];
      trail.push({ p: point(t), time: data.t_ms });
      if (trail.length > 60) trail.shift();
      paths.set(t.id, trail);
    }
    for (const [id, trail] of paths)
      if (data.t_ms - trail.at(-1).time > 4000) paths.delete(id);
    for (const e of data.changes) if (e.kind === "discard") events.push(e);
    if (events.length > 100) events.shift();
  }
  showInventory(data);
  recordPractice(data);
  $("export").disabled = !log.length;
  $("continuity").textContent =
    (partial ? "记录已分段 · " : "") +
    "已跟踪 " +
    log.length +
    " 帧 · 候选弃牌 " +
    events.length +
    " 次。保留最近 1,200 帧，拖动会重新开始。";
  $("events").replaceChildren(
    ...events
      .slice()
      .reverse()
      .map((e) => {
        const li = document.createElement("li");
        li.textContent =
          (e.t_ms / 1000).toFixed(2) +
          " 秒　" +
          sides[e.seat] +
          "可能打出 " +
          nameOf(e) +
          "　#" +
          trackLabel(e.id) +
          (e.reported_ms !== undefined
            ? "　" + (e.reported_ms / 1000).toFixed(2) + " 秒报出"
            : "");
        const basis = {
          paired_landing: "两张同名牌分开后，以原位置核对座位",
          same_seat_landing: "同座同名牌连续同框，新牌来自手牌方向",
          moving_seat: "画面转动前有两帧落点支持",
          returning_neighbour: "相邻旧牌重新入镜，旁边另有新弃牌",
          pair_checked: "已等待一帧核对旁边的候选",
          seat_after_turn: "转头后连续两帧确认落座",
          count_increase: "两次同时看清原牌与新增同名牌",
          hand_pan: "转头前手内有两张同名牌，随后看清新落点",
          changed_read: "解除遮挡后两帧读数一致，已更正牌面",
          released_copy: "核对了手牌离开和此前两帧空位",
          claim_seat: "根据副露接收座位和多帧落点复核",
          interrupted_read: "前后两次读数一致，并核对了原空位",
          carried_copy: "看清移动牌，落位时另有一张同名牌",
          retried_landing: "手牌离手后换号，连续两帧确认落位",
          edge_landing: "从画面边缘入镜，连续两帧确认",
          covered_arrival: "遮挡解除后连续两帧看清牌面",
          separate_copies: "同时看清两张同名牌",
          clear_spot: "对照此前三帧空位，连续两帧看清",
          pan_landing: "转头入镜后连续读到",
          masked_landing: "遮挡结束后连续读到",
          hand_reappeared: "手牌移出后换号",
          source_rechecked: "追加一帧确认来源",
        }[e.basis];
        if (basis) li.append("　" + basis);
        const atReport = log.findLast((f) => f.t_ms === e.reported_ms);
        if (atReport) {
          const dest = { frame: atReport.frame, id: e.id };
          if (["paired_landing", "same_seat_landing"].includes(e.basis)) {
            compareMove(li, "区分两张同名牌", e.companion, dest, basis);
            compareMove(
              li,
              "回看原位置",
              e.proof.origin,
              e.basis === "paired_landing" ? e.companion : dest,
              basis,
            );
          }
          if (e.basis === "moving_seat")
            compareMove(
              li,
              "核对转头前位置",
              { frame: e.vote_frames[0], id: e.id },
              dest,
              basis + sides[e.seat] + "，按当前时间报出",
            );
          if (e.basis === "returning_neighbour")
            compareMove(
              li,
              "核对相邻新牌",
              e.origin,
              dest,
              basis + " · 两张牌在落位时同时可见",
            );
          if (e.basis === "pair_checked")
            compareMove(
              li,
              "核对相邻候选",
              { frame: e.proposal_frame, id: e.id },
              dest,
              basis,
            );
          if (e.basis === "seat_after_turn")
            compareMove(
              li,
              "核对转头后落点",
              { frame: e.proposal_frame, id: e.id },
              dest,
              "初始候选为" +
                sides[e.proposal_seat] +
                "，连续两帧支持" +
                sides[e.seat],
            );
          if (e.basis === "changed_read")
            compareMove(
              li,
              "核对遮挡后读数",
              { frame: e.prior_frame, id: e.prior_id },
              dest,
              basis,
            );
          if (e.basis === "count_increase")
            compareMove(
              li,
              "查看新增同名牌",
              e.existing,
              dest,
              basis + " · 展开整桌位置可同时看到两张牌",
            );
          if (e.basis === "released_copy" || e.basis === "hand_pan")
            compareMove(
              li,
              "对照手牌和落点",
              e.origin || e.held[0],
              dest,
              basis + " · 未确认同一张实体牌",
            );
        }
        if (e.basis === "claim_seat" && atReport) {
          compareMove(
            li,
            "比对报出座位",
            { frame: e.vote_frames[0], id: e.id },
            { frame: atReport.frame, id: e.id },
            nameOf(e) +
              " · 初始候选为" +
              sides[e.proposal_seat] +
              "，结合刚才的副露和 " +
              e.vote_frames.length +
              " 帧落点，改记" +
              sides[e.seat],
          );
        }
        const retry = atReport?.tiles.find((t) => t.id === e.id)?.landing_retry;
        if (retry && e.basis !== "retried_landing")
          li.append("　换号后重新核对落位");
        if (e.departure || retry) {
          const d = e.departure || retry;
          compareMove(
            li,
            "核对手牌移出",
            { frame: d.held_frame, id: d.id },
            d,
            nameOf(d) + " · 先前从手牌移动到牌河，换号后仍需核对",
          );
        }
        if (atReport && ["edge_landing", "separate_copies"].includes(e.basis)) {
          compareMove(
            li,
            "核对离手落点",
            e.origin,
            { frame: atReport.frame, id: e.id },
            nameOf(e) + " · 本人手牌与牌河读数对照，未确认同一实体",
          );
        }
        if (atReport && e.basis === "covered_arrival")
          compareMove(
            li,
            "查看遮挡",
            { frame: e.mask_frame, id: e.id },
            { frame: atReport.frame, id: e.id },
            "遮挡前后的牌面以看清时为准，未从牌背推断牌名",
          );
        if (atReport && e.basis === "clear_spot") {
          const ref = e.empty_views.at(-1).first;
          const earlier = frameAt(ref.frame);
          const anchor = earlier?.tiles.find(
            (t) =>
              t.zone === "river" &&
              t.code &&
              atReport.tiles.some(
                (v) =>
                  v.id === t.id &&
                  v.zone === "river" &&
                  v.code === t.code &&
                  v.seat === t.seat,
              ),
          );
          if (anchor)
            compareMove(
              li,
              "回看原桌面",
              { frame: ref.frame, id: anchor.id },
              { frame: atReport.frame, id: e.id },
              "请展开整桌对照，前图圈出参照牌，后图圈出新落点 · " +
                ref.anchors +
                " 个参照点",
            );
        }
        if (e.basis === "seat_review") {
          const earlier = log.findLast((f) => f.frame === e.proposal_frame);
          const after = log.findLast((f) => f.t_ms === e.reported_ms);
          const verdict =
            e.seat === e.proposal_seat
              ? "复核后仍为" + sides[e.seat]
              : sides[e.proposal_seat] + "改为" + sides[e.seat];
          const note = verdict + " · " + e.vote_frames.length + " 帧支持";
          li.append(document.createTextNode("　" + note));
          compareButton(
            li,
            "复核座位",
            earlier,
            e.id,
            after,
            e.id,
            nameOf(e) + " · " + note,
          );
        }
        if (e.superseded_id != null) {
          compareButton(
            li,
            "比较候选",
            log.findLast((f) => f.frame === e.superseded_frame),
            e.superseded_id,
            log.findLast((f) => f.t_ms === e.reported_ms),
            e.id,
            "先前的单帧候选 #" +
              e.superseded_id +
              " 已消失，连续读到 " +
              nameOf(e) +
              " #" +
              e.id,
          );
        }
        if (e.basis === "after_claim") li.append("　移牌后连续读到");
        if (e.basis === "interrupted_landing")
          li.append("　遮挡后换号 · 原编号 #" + e.prior_id);
        if (e.support_frame != null) {
          const before = log.findLast((f) => f.frame === e.support_frame);
          const after = log.findLast((f) => f.t_ms === e.reported_ms);
          if (before && after) {
            const button = document.createElement("button");
            button.textContent = "核对两帧";
            button.onclick = () =>
              inspectSource(
                {
                  id: e.id,
                  frame: before.frame,
                  ms: before.t_ms,
                  move: { frame: after.frame, ms: after.t_ms },
                },
                nameOf(e) +
                  "　#" +
                  e.id +
                  " · " +
                  seconds(before.t_ms) +
                  " 读到牌面，" +
                  seconds(after.t_ms) +
                  " 报出 · " +
                  sides[e.seat] +
                  "疑似弃牌",
              );
            li.append(button);
          }
        }
        return li;
      }),
  );
}
function filterGroups() {
  const el = $("zones");
  el.replaceChildren();
  $("all").setAttribute("aria-pressed", String(!scope));
  $("filterLabel").textContent = scope ? "选中区域" : "检测结果";
  if (!result) return;
  function text(tag, content) {
    const n = document.createElement(tag);
    n.textContent = content;
    el.append(n);
    return n;
  }
  function option(g, content) {
    const b = text("button", content);
    b.setAttribute("aria-label", groupName(g) + " " + (g.visible || 0) + " 张");
    b.setAttribute("aria-pressed", String(scope === groupKey(g)));
    b.disabled = !g.visible;
    b.onclick = () => {
      scope = scope === groupKey(g) ? null : groupKey(g);
      if (scope)
        for (const t of result.tiles)
          if (groupKey(t) === scope) $(kind(t)).checked = true;
      focusId = null;
      display();
    };
    return b;
  }
  for (const h of ["相对座位", "手牌", "牌河", "副露"]) text("small", h);
  for (let side = 0; side < 4; side++) {
    text("strong", sides[side]);
    for (const zone of ["hand", "river", "meld"]) {
      const group = result.groups.find(
        (g) => g.zone === zone && g.seat === side,
      );
      option(
        group || { zone, seat: side },
        group ? String(group.visible) : "—",
      );
    }
  }
  for (const g of result.groups)
    if (g.seat === null)
      option(g, groupName(g) + "　" + g.visible + " 张").className = "other";
}
$("all").onclick = () => {
  scope = null;
  focusId = null;
  display();
};
$("ids").onchange = () => {
  if (result) paint();
};
$("export").onclick = () => {
  if (!log.length) return;
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([log.map((r) => JSON.stringify(r)).join("\n") + "\n"], {
      type: "application/x-ndjson",
    }),
  );
  link.download = "mingju-tracks.jsonl";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};

const drawOrder = () =>
  result.tiles
    .map((t, i) => [t, i])
    .filter(([t]) => $(kind(t)).checked && (!scope || groupKey(t) === scope));
function paint() {
  if (!result) return;
  ctx.drawImage(clean, 0, 0);
  for (const [t, i] of drawOrder()) {
    const active = i === selected;
    const color = active
      ? "#fff"
      : ["#34ecc2", "#83baff", "#ffc256"][
          ["faces", "backs", "review"].indexOf(kind(t))
        ];
    ctx.strokeStyle = color;
    ctx.lineWidth = ((active ? 4 : 1.8) * canvas.width) / 1152;
    ctx.beginPath();
    t.quad.forEach(([x, y], j) => (j ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.stroke();
    if (active && paths.has(t.id)) {
      const trail = paths.get(t.id);
      ctx.strokeStyle = "#ffe381";
      ctx.lineWidth = (3 * canvas.width) / 1152;
      ctx.beginPath();
      trail.forEach(({ p, time }, idx) => {
        if (idx === 0 || time - trail[idx - 1].time > 300) ctx.moveTo(...p);
        else ctx.lineTo(...p);
      });
      ctx.stroke();
    }
    if (active || t.code || $("ids").checked) {
      const [x, y] = point(t);
      const text = $("ids").checked ? "#" + trackLabel(t.id) : nameOf(t),
        size = canvas.width / 86;
      ctx.font = "bold " + size + "px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const w = ctx.measureText(text).width + size * 0.5;
      ctx.fillStyle = active ? "#fff" : "#00362eeb";
      ctx.fillRect(x - w / 2, y - size * 0.65, w, size * 1.3);
      ctx.fillStyle = active ? "#0d4438" : "#fff";
      ctx.fillText(text, x, y);
    }
  }
}
function select(index) {
  selected = selected === index ? -1 : index;
  for (const b of $("results").children)
    b.setAttribute("aria-pressed", String(+b.dataset.id === selected));
  const t = result?.tiles[selected];
  focusId = t?.id ?? null;
  $("crop").hidden = !t;
  if (t) {
    const [x, y] = point(t);
    const d =
      2.6 *
      Math.max(
        ...t.quad.map(([a, b]) => Math.max(Math.abs(a - x), Math.abs(b - y))),
      );
    const local = $("crop").getContext("2d");
    local.clearRect(0, 0, 168, 168);
    local.drawImage(clean, x - d / 2, y - d / 2, d, d, 0, 0, 168, 168);
  }
  $("detail").textContent = t
    ? "#" +
      trackLabel(t.id) +
      " · " +
      groupName(t) +
      " · " +
      nameOf(t) +
      " · " +
      t.seen +
      " 帧" +
      (uncertainDraws.has(t.id)
        ? " · 牌墙来源未核实"
        : ["river_gap", "slot_swap", "restored_slot"].includes(t.link_reason)
          ? " · 原编号 #" + t.old_id + "，换号待核对"
          : t.inferred_link
            ? " · 推测续接"
            : "") +
      (t.distant_read
        ? " · 远端小牌复读" +
          (t.previous_code
            ? "，此前为" + nameOf({ code: t.previous_code })
            : "")
        : t.strip_read
          ? " · 副露中间位置放大复查"
          : t.zoom_read
            ? " · 副露局部复查"
            : t.consistent_reads
              ? " · " + t.consistent_reads + " 次读数支持"
              : "") +
      (t.seat_rechecked ? " · 已复核弃牌座位" : "") +
      (t.seat_pending ? " · 座位待复核" : "") +
      (t.pending_landing ? " · 疑似弃牌，等待后续画面" : "") +
      (t.event_uncertain ? " · 动作待核对，未记入弃牌" : "") +
      (t.region_conflict ? " · 区域与历史冲突，已跳过该变化" : "") +
      " · " +
      (t.multi_frame
        ? "远端小牌，多帧读数一致"
        : t.border && t.state === "clear"
          ? "边缘入画，请核对"
          : reasons[t.state]) +
      " · 检测分数 " +
      pct(t.score) +
      (t.confidence === null ? "" : " · 分类分数 " + pct(t.confidence)) +
      "。分数不代表实际正确率。"
    : help;
  paint();
}
function display() {
  filterGroups();
  $("results").replaceChildren();
  $("save").disabled = !result;
  $("crop").hidden = true;
  $("crop").getContext("2d").clearRect(0, 0, 168, 168);
  $("detail").textContent = help;
  selected = -1;
  $("counts")
    .querySelectorAll("b")
    .forEach((b, i) => {
      b.textContent = result
        ? result.tiles.filter(
            (t) => kind(t) === ["faces", "backs", "review"][i],
          ).length
        : "—";
    });
  if (!result) return;
  const items = drawOrder().sort(
    ([a], [b]) =>
      Number(!!b.code) - Number(!!a.code) || point(a)[0] - point(b)[0],
  );
  for (const [t, i] of items) {
    const b = document.createElement("button");
    b.textContent = nameOf(t);
    b.title = groupName(t) + " · #" + trackLabel(t.id);
    b.dataset.id = i;
    b.onclick = () => select(i);
    if (kind(t) === "review") b.className = "warn";
    $("results").append(b);
  }
  if (!items.length)
    $("results").textContent = result.tiles.length
      ? "当前筛选没有结果"
      : "未找到牌面，请换个角度或时刻。";
  if (focusId !== null) {
    const index = items.find(([t]) => t.id === focusId);
    if (index) {
      select(index[1]);
      return;
    }
    $("detail").textContent =
      "#" + trackLabel(focusId) + " 当前不可见或已被筛选。";
  }
  paint();
}
canvas.onclick = (e) => {
  if (!result) return;
  const rect = canvas.getBoundingClientRect();
  const x = ((e.clientX - rect.left) * canvas.width) / rect.width,
    y = ((e.clientY - rect.top) * canvas.height) / rect.height;
  const found = drawOrder().find(([t]) => {
    const poly = new Path2D();
    t.quad.forEach(([a, b], j) => (j ? poly.lineTo(a, b) : poly.moveTo(a, b)));
    poly.closePath();
    return ctx.isPointInPath(poly, x, y);
  });
  if (found) select(found[1]);
};
function pause() {
  const wasRunning = running;
  if (running && (task || video.seeking)) {
    // Finish the requested frame before making the paused log downloadable.
    $("status").textContent = "正在完成当前帧…";
    $("export").disabled = true;
  }
  running = false;
  video.pause();
  clearTimeout(timer);
  $("play").textContent = "连续识别";
  if (wasRunning && teaching && practice.last) renderPractice();
}
function cancel() {
  revision++;
  task?.abort();
  task = null;
  result = null;
  display();
}
function reset() {
  forget();
  pause();
  cancel();
  video.onloadeddata = video.onseeked = video.onerror = video.onended = null;
  video.removeAttribute("src");
  video.load();
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = null;
  $("controls").hidden = true;
  $("file").value = "";
  $("name").textContent = "尚未载入";
  $("status").textContent = "已清空";
  canvas.width = 1152;
  canvas.height = 648;
  clean.width = clean.height = 0;
}
function fail(msg) {
  forget();
  pause();
  cancel();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("status").textContent = msg;
}
async function infer(source) {
  const version = ++revision;
  const started = performance.now();
  task?.abort();
  const controller = (task = new AbortController());
  const w = source.videoWidth || source.width,
    h = source.videoHeight || source.height;
  const factor = Math.min(1, 1920 / Math.max(w, h));
  const time = source === video ? source.currentTime : null;
  if (time !== null) {
    $("time").value = time;
    $("clock").textContent =
      time.toFixed(2) + " / " + video.duration.toFixed(2) + " s";
  }
  const capture = document.createElement("canvas");
  capture.width = Math.round(w * factor);
  capture.height = Math.round(h * factor);
  capture
    .getContext("2d")
    .drawImage(source, 0, 0, capture.width, capture.height);
  if (!running) {
    result = null;
    display();
    canvas.width = capture.width;
    canvas.height = capture.height;
    ctx.drawImage(capture, 0, 0);
    $("status").textContent = "识别中…";
  }
  try {
    const jpeg = await new Promise((resolve) =>
      capture.toBlob(resolve, "image/jpeg", 0.97),
    );
    if (version !== revision) return;
    const response = await fetch("/read", {
      method: "POST",
      body: jpeg,
      headers:
        time === null
          ? {}
          : {
              "X-Time": String(Math.round(time * 1000)),
              "X-Session": session ?? (session = crypto.randomUUID()),
            },
      signal: controller.signal,
    });
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (version !== revision) return;
    task = null;
    if (time !== null) record(data);
    result = { ...data, time };
    clean.width = canvas.width = capture.width;
    clean.height = canvas.height = capture.height;
    clean.getContext("2d").drawImage(capture, 0, 0);
    display();
    $("version").textContent =
      data.profile === "v07"
        ? "V07 · 本机双模型"
        : data.profile === "v184"
          ? "V18.4 · 本机识别"
          : data.profile === "v183"
            ? "V18.3 · 本机识别"
            : data.profile === "v182"
              ? "V18.2 · 本机识别"
              : (data.profile || "v06").toUpperCase() + " · 本机识别";
    $("status").textContent = data.ms + " ms · 本机推理";
    if (running) {
      if (nextSample() >= video.duration - 0.0005) pause();
      else
        timer = setTimeout(
          advance,
          Math.max(
            0,
            Number($("sampling").value) - (performance.now() - started),
          ),
        );
    }
  } catch {
    if (version === revision) fail("读取失败，请检查本机服务或重新选取文件。");
  }
}
async function imageInput(blob, version) {
  const img = await createImageBitmap(blob);
  if (version === revision) await infer(img);
  img.close();
}
async function demo(blue = false) {
  reset();
  const version = revision;
  $("name").textContent = blue ? "蓝背样例 · 佩戴视角" : "绿背样例 · 佩戴视角";
  if (blue) $("backs").checked = true;
  try {
    await imageInput(
      await (await fetch(blue ? "/blue.jpg" : "/example.jpg")).blob(),
      version,
    );
  } catch {
    if (version === revision) fail("样例读取失败");
  }
}
$("demo").onclick = () => demo();
$("blue").onclick = () => demo(true);
$("choose").onclick = () => $("file").click();
$("file").onchange = async () => {
  const f = $("file").files[0];
  if (!f) return;
  reset();
  const version = revision;
  $("name").textContent = f.name;
  $("status").textContent = "正在解码…";
  if (f.type.startsWith("video/")) {
    video.onerror = () => fail("录像无法解码，请换用 MP4。");
    video.onloadeddata = () => {
      if (!Number.isFinite(video.duration)) return fail("无法获取录像时长");
      $("controls").hidden = false;
      $("time").max = video.duration;
      infer(video);
    };
    video.onseeked = () => infer(video);
    video.src = objectURL = URL.createObjectURL(f);
  } else {
    try {
      await imageInput(f, version);
    } catch {
      if (version === revision) fail("请选择可读取的图片或录像。");
    }
  }
};
// Advance by video time only after the previous observation has arrived.
// Busy hosts can slow down playback without dropping the middle of a transfer.
function nextSample() {
  const interval = Number($("sampling").value);
  if (interval < 100)
    return (
      ((Math.round((video.currentTime * 1000) / interval) + 1) * interval) /
      1000
    );
  return Math.round(video.currentTime * 1000 + interval) / 1000;
}
function advance() {
  if (!running) return;
  // The end timestamp is exclusive. Seeking exactly there decodes the
  // final picture again and gives it a second observation time.
  const next = nextSample();
  if (next >= video.duration - 0.0005) pause();
  else video.currentTime = next;
}
$("play").onclick = () => {
  if (running) {
    pause();
    return;
  }
  clearSource();
  closePracticeEditor();
  running = true;
  if (teaching) {
    $("adjust").open = false;
    teaching.refresh();
  }
  $("play").textContent = "暂停识别";
  if (task || video.seeking) return;
  if (nextSample() >= video.duration - 0.0005) {
    forget();
    video.currentTime = 0;
  } else advance();
};
$("time").oninput = () => {
  forget();
  pause();
  cancel();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $("status").textContent = "定位画面…";
  video.currentTime = +$("time").value;
};
for (const id of ["faces", "backs", "review"]) $(id).onchange = display;
$("save").onclick = () => {
  if (!result) return;
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }),
  );
  link.download = "mingju-tiles.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
$("clear").onclick = reset;
window.addEventListener("pagehide", reset);
demo();

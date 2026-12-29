"use strict";
// Only the visible, processed segment is in scope. The order of these prompts
// is independent of any answers, player policy, or later unobserved actions.
function rankReviews(book, rule, missing, mode = "impact") {
  if (
    !["cs-v1", "cs-v2", "sc-v1"].includes(rule) ||
    (rule === "sc-v1" && !["W", "B", "T"].includes(missing))
  )
    return [];
  const issues = new Map();
  for (const play of book.plays()) {
    const d = book.decision(play.key, rule, missing),
      q = d.record;
    if (!d.blocked || !q) continue;
    const tasks = new Map();
    for (const item of q.items) {
      if (!item.pending || item.ignored || item.resolved) continue;
      tasks.set(item.key, {
        key: item.key,
        frame: item.frame,
        reason: item.pending,
        type: item.type,
      });
    }
    for (const gap of q.gaps || []) {
      const key = ["interval", gap.start, gap.frame, gap.reason].join("/");
      tasks.set(key, {
        key,
        frame: gap.frame,
        start: gap.start,
        type: "interval",
        reason: gap.reason,
      });
    }
    for (const task of tasks.values()) {
      if (
        !book.frames.has(task.frame) ||
        (task.start != null && !book.frames.has(task.start))
      )
        continue;
      if (!issues.has(task.key))
        issues.set(task.key, { ...task, keys: [], sole: 0 });
      const issue = issues.get(task.key);
      const only =
        tasks.size === 1 &&
        !q.invalidOrder &&
        !q.differences?.length &&
        !d.at?.blocked;
      if (!issue.keys.includes(play.key)) {
        if (only) issue.sole++;
        issue.keys.push(play.key);
        if (issue.keys.length === 1 || (only && issue.sole === 1))
          issue.play = play.key;
      }
    }
  }
  return [...issues.values()].sort(
    (a, b) =>
      (mode === "impact" &&
        (b.sole - a.sole || b.keys.length - a.keys.length)) ||
      a.frame - b.frame ||
      a.key.localeCompare(b.key),
  );
}

function coverageChange(before, after) {
  return {
    added: after.filter((k) => !before.includes(k)).length,
    lost: before.filter((k) => !after.includes(k)).length,
  };
}
if (typeof module !== "undefined")
  module.exports = { rankReviews, coverageChange };

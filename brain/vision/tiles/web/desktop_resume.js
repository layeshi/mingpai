"use strict";
// Only the desktop reviewer can attest to what happened before tracking resumed.
// A rule change must not carry a Sichuan opening confirmation into another book.
const DesktopLedger =
  typeof module !== "undefined"
    ? require("./public_actions.js")
    : typeof PublicBook === "undefined"
      ? ResumeBook
      : PublicBook;
class DesktopResumeBook extends DesktopLedger {
  reset() {
    super.reset();
    this.landingHints = [];
    this.uncertain = new Map();
  }
  ingest(row) {
    super.ingest(row);
    if (!this.receipts || row.duplicate) return;
    // Keep uncertain zoning out of the ledger, even if one card disappeared
    // from a complete hand. The viewer can replay this interval explicitly.
    const next = new Map();
    for (const t of row.tiles) {
      if (
        t.zone !== "unknown" ||
        !t.code ||
        t.state !== "clear" ||
        t.confidence < 0.97 ||
        t.border ||
        !Number.isInteger(t.id) ||
        this.ids.has("play-" + t.id)
      )
        continue;
      const first = this.uncertain.get(t.id);
      next.set(t.id, { frame: row.frame, ms: row.t_ms, code: t.code });
      if (
        !first ||
        first.code !== t.code ||
        t.inferred_link ||
        this.landingHints.some((h) => h.id === t.id)
      )
        continue;
      const held = [];
      for (let n = first.frame - 1; n >= 0; n--) {
        const at = this.frames.get(n);
        if (!at || first.ms - at.ms > 3000) break;
        if (
          !at.blocked &&
          at.turn?.state === "ready" &&
          at.hand.some((h) => h.id === t.id && h.code === t.code)
        )
          held.push(at);
      }
      if (held.length < 2) continue;
      const cards = held[0].hand.map((h) => h.code).sort();
      const previous = held[1].hand.map((h) => h.code).sort();
      if (
        cards.join() !== previous.join() ||
        cards.filter((c) => c === t.code).length !== 1
      )
        continue;
      cards.splice(cards.indexOf(t.code), 1);
      const remainder = this.current.hand.map((h) => h.code).sort();
      if (
        cards.join() !== remainder.join() ||
        this.entries.some(
          (e) => e.type === "play" && e.seat === 0 && e.frame >= held[0].frame,
        )
      )
        continue;
      this.landingHints.push({
        ...first,
        id: t.id,
        before: held[0].frame,
        confirmed: row.frame,
      });
    }
    this.uncertain = next;
  }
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

if (typeof module !== "undefined") module.exports = DesktopResumeBook;

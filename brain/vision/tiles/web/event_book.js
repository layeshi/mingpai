"use strict";

const EventParent = typeof module === "undefined" ? PublicBook : require("./public_actions.js");
const revisionFields = [
  "revision_id",
  "kind",
  "target_key",
  "occurred_frame",
  "evidence_frame",
  "payload",
  "invalidated_by",
  "basis",
];

// Only the upstream verifier can attest identity, continuity and seat. A
// tracker vote, including a change in memory.items, is never a revision.
// invalidated_by lists additional action keys on which that proof depends.
function verified(r, segment) {
  return (
    r?.basis?.verified === true &&
    typeof r.revision_id === "string" &&
    r.revision_id.length > 0 &&
    typeof r.target_key === "string" &&
    r.target_key.length > 0 &&
    (r.segment ?? segment) === segment &&
    Number.isSafeInteger(r.occurred_frame) &&
    r.occurred_frame >= 0 &&
    Number.isSafeInteger(r.evidence_frame) &&
    r.evidence_frame >= r.occurred_frame &&
    Array.isArray(r.invalidated_by) &&
    r.invalidated_by.every((k) => typeof k === "string") &&
    r.payload &&
    typeof r.payload === "object" &&
    ["seat_rechecked", "claim_origin_resolved", "seat_exit_resolved", "hand_candidate", "revoke", "conflict"].includes(r.kind)
  );
}

// Pre-discard input checks. The inherited decision still has the final say
// on the reported discard, including its timing and the player's lack suit.
function legal(q, hand, rule, missing) {
  const sc = rule === "sc-v1";
  if (sc ? !["W", "B", "T"].includes(missing) : rule !== "cs-v1" || missing !== "") return false;
  if (
    hand.length + 3 * q.melds[0].length !== 14 ||
    q.melds.some((groups) => groups.length > 4 || (sc && groups.some((g) => g.kind === "吃"))) ||
    q.melds[0].some((g) => (sc ? g.codes.some((c) => c[0] === missing) : g.kind === "杠"))
  )
    return false;
  const counts = { ...q.counts };
  for (const c of hand) {
    if (!/^[WBT][1-9]$/.test(c)) return false;
    counts[c] = (counts[c] || 0) + 1;
  }
  return Object.values(counts).every((n) => n <= 4);
}

class EventBook extends EventParent {
  reset() {
    super.reset();
    this.revisions = new Map();
    this.inProgress = new Set();
    this.confirmations = new Map();
  }

  // ReplayBook calls this after segment reset and before its first replay.
  observeTurn(row) {
    super.observeTurn(row);
    const { frame, segment, memory } = row;
    if (
      row.action_in_progress ||
      memory.action_in_progress ||
      memory.turn?.action_in_progress ||
      memory.hand_stale ||
      memory.turn?.stale ||
      row.changes.some((c) => c.kind === "discard")
    )
      this.inProgress.add(frame);
    const messages = [...(row.revisions ?? [])];
    const h = row.hand_candidate;
    if (h?.verified && h.frame === frame && h.segment === segment)
      messages.push({
        kind: "hand_candidate", target_key: "hand-" + frame, segment,
        revision_id: h.revision_id ?? "hand/" + segment + "/" + frame,
        occurred_frame: frame, evidence_frame: frame, payload: h,
        basis: {verified: h.verified}, invalidated_by: h.invalidated_by ?? [],
      });
    for (const r of messages) {
      if (!verified(r, segment) || this.revisions.has(r.revision_id)) continue;
      // Import evidence only. Receipt and interval boundaries are local.
      const evidence = Object.fromEntries(revisionFields.map((k) => [k, r[k]]));
      this.revisions.set(r.revision_id, {
        ...structuredClone(evidence),
        segment,
        received_frame: frame,
      });
    }
    for (const r of this.revisions.values()) {
      if (r.evidence_frame > frame || r.effective_frame != null || r.invalidated_frame != null)
        continue;
      r.effective_frame = frame;
      if (r.kind === "seat_rechecked") this.applySeat(r);
      else if (["revoke", "conflict"].includes(r.kind))
        this.invalidate(r.target_key, r.kind, r.payload.revision_id);
      else this.bind(r);
    }
    const c = row.visual_confirmation;
    if (c?.verified === true && c.frame === frame && c.segment === segment)
      this.confirmations.set(frame, c.revision_id);
    for (const u of memory.updates) {
      if (u.kind === "seat_rechecked") this.invalidate("play-" + u.origin.id, "seat_rechecked");
    }
  }

  // Only bind an upstream proof to immutable local keys. No search or
  // inference here. A second, incompatible binding suspends both proofs.
  bind(r) {
    const p = r.payload, f = r.effective_frame;
    const e = p.supplement && r.kind === "claim_origin_resolved"
      ? this.supplement(r, this.entries)
      : [...this.entries, ...this.reveals].find(x => x.key === r.target_key);
    const play = key => this.entries.find(x => x.type === "play" && x.key === key);
    const available = n => n === f || this.frames.has(n);
    if ([r.target_key, ...r.invalidated_by].some(k => this.edits.has(k))) return;
    if (r.kind === "hand_candidate") {
      if (r.occurred_frame !== f || r.target_key !== "hand-" + f ||
          !Array.isArray(p.hand) || !p.hand.every(c => /^[WBT][1-9]$/.test(c)) ||
          this.inProgress.has(f) || this.holds.has(f) || this.blocked) return;
    } else {
      if (!e || e.frame !== r.occurred_frame || e.seat !== p.seat) return;
      if (r.kind === "claim_origin_resolved") {
        const s = p.source, src = play(s?.key);
        if (!s || e.type !== "set" || e.pack !== p.pack || !Array.isArray(p.codes) ||
            e.codes.join() !== p.codes.join() || !e.codes.includes(s.code) ||
            s.seat === e.seat || ![0,1,2,3].includes(s.seat) || s.key !== "play-" + s.id ||
            !(s.frame < p.action && p.action <= e.frame) || !available(p.action) ||
            (s.short ? src || !this.frames.has(s.frame) :
              !src || src.seat !== s.seat || src.id !== s.id ||
              src.frame !== s.frame || src.codes[0] !== s.code)) return;
      } else if (p.rule !== "sc-v1" || !this.reveals.includes(e) ||
                 !["hu","self"].includes(p.mode) ||
                 (e.kind !== "unknown" && e.kind !== p.mode) ||
                 !(play(p.prior)?.frame < e.frame && play(p.following)?.frame >= e.frame))
        return;
    }
    for (const old of this.active(f, r.kind)) {
      if (old.target_key === r.target_key ||
          (p.source && old.payload.source?.key === p.source.key)) {
        if (old.target_key !== r.target_key || JSON.stringify(p) !== JSON.stringify(old.payload))
          this.invalidate(old.target_key, "conflict");
        return;
      }
    }
    r.applied_frame = f;
  }

  supplement(r, entries) {
    const {seat, pack, codes, supplement, source} = r.payload;
    if (!source || !Array.isArray(codes) || codes.length !== 3 ||
        !Array.isArray(supplement) || new Set(supplement).size !== 3 ||
        ![1,2,3].includes(seat) || pack !== "strip-" + source.key ||
        r.target_key !== pack || !this.frames.has(r.occurred_frame) ||
        entries.some(e => e.type === "set" && (e.seat === seat || e.from === source.key)))
      return;
    return {key:pack, type:"set", pack, seat, codes, ids:supplement, basis:"strip_corroborated",
      frame:r.occurred_frame, ms:this.frames.get(r.occurred_frame).ms};
  }

  *active(frame, kind) {
    for (const r of this.revisions.values())
      if (r.kind === kind && r.applied_frame <= frame && !(r.invalidated_frame <= frame))
        yield r;
  }

  applySeat(r) {
    const p = r.payload;
    const e = this.entries.find((e) => e.key === r.target_key);
    const prior = [...this.revisions.values()].find(
      (a) =>
        a.kind === r.kind && a.target_key === r.target_key && a.applied_frame != null && a.invalidated_frame == null,
    );
    if (
      e?.type !== "play" ||
      e.frame !== r.occurred_frame ||
      e.id !== p.id ||
      e.codes[0] !== p.code ||
      ![e.seat, prior?.payload.seat].includes(p.from_seat) ||
      !Number.isInteger(p.from_seat) ||
      p.from_seat === p.seat ||
      ![0, 1, 2, 3].includes(p.seat) ||
      this.edits.has(e.key) ||
      r.invalidated_by.some((k) => this.edits.has(k))
    ) {
      r.invalidated_frame = r.effective_frame;
      r.reason = "target_mismatch";
      return;
    }
    r.applied_frame = r.effective_frame;
    if (prior && prior.payload.seat !== p.seat) this.invalidate(e.key, "conflict");
  }

  invalidate(key, reason, id) {
    for (const r of this.revisions.values()) {
      if (
        ["revoke", "conflict"].includes(r.kind) ||
        r.invalidated_frame != null ||
        (id != null && id !== r.revision_id) ||
        (r.target_key !== key && !r.invalidated_by.includes(key))
      )
        continue;
      r.invalidated_frame = this.last.frame;
      r.reason = reason;
    }
  }
  edit(key, patch) {
    super.edit(key, patch);
    this.invalidate(key, "edit");
  }
  undo() {
    const op = this.undoStack.at(-1);
    super.undo();
    if (op) this.invalidate(op.key, "undo");
  }
  redo() {
    const op = this.redoStack.at(-1);
    super.redo();
    if (op) this.invalidate(op.key, "redo");
  }

  replay(at = this.current, raw = false, rule = this.rule) {
    if (!this.revisions.size) return super.replay(at, raw, rule);
    const copy = Object.create(this);
    copy.branchRule = rule;
    // A direct, frame-local re-observation may supersede only the stale
    // sample of this exact track. Keep the original memory for inspection.
    const r = this.revisions.get(this.confirmations.get(at?.frame));
    if (r?.kind === "seat_rechecked" && r.applied_frame <= at.frame &&
        !(r.invalidated_frame <= at.frame) && !this.edits.has(r.target_key)) {
      const p = r.payload;
      at = {...at, publicTiles:at.publicTiles.map(t =>
        t.zone === "river" && t.id === p.id && t.code === p.code &&
        t.seat === p.from_seat && t.frame < r.evidence_frame ? {...t,seat:p.seat} : t)};
    }
    return super.replay.call(copy, at, raw, rule);
  }

  departures(at, edits) {
    const out = super.departures(at, edits);
    if (at && this.branchRule !== "cs-v1")
      for (const r of this.active(at.frame, "seat_exit_resolved")) {
        const i = out.findIndex(e => e.key === r.target_key);
        const p = r.payload;
        if (i >= 0) out[i] = {...out[i], kind:p.mode, from:p.mode === "hu" ? p.prior : undefined};
      }
    return out;
  }

  // Project onto ReplayBook's private working list, before ordinary source
  // and order checks. Never mutate an observation or erase a pending item.
  linkCalls(entries, edits, at) {
    if (!this.revisions.size) return super.linkCalls(entries, edits, at);
    const disputed = new Map();
    for (const r of this.revisions.values()) {
      if (r.kind !== "seat_rechecked" || !(r.applied_frame <= at.frame) || edits.has(r.target_key)) continue;
      if (r.invalidated_frame <= at.frame) {
        if (r.reason === "conflict") disputed.set(r.target_key, r.invalidated_frame);
        continue;
      }
      const i = entries.findIndex((e) => e.key === r.target_key);
      if (i >= 0 && !entries[i].rechecked)
        entries[i] = { ...entries[i], seat: r.payload.seat, revision_id: r.revision_id };
    }
    // Falling back to the original seat is not proof that it was correct.
    for (const [key, frame] of disputed) {
      const e = entries.find((e) => e.key === key);
      if (e && !e.revision_id && !e.rechecked)
        entries.push({ type: "check", key: "conflict-" + key, frame, reason: "座位更正证据冲突" });
    }
    super.linkCalls(entries, edits, at);
    for (const r of this.active(at.frame, "claim_origin_resolved")) {
      const p = r.payload, s = p.source;
      if (this.branchRule && p.rules && !p.rules.includes(this.branchRule)) continue;
      if (p.supplement) {
        const group = this.supplement(r, entries);
        if (!group) continue;
        entries.push(group);
        entries.sort((a,b) => a.frame - b.frame);
      }
      const i = entries.findIndex(e => e.key === r.target_key), e = entries[i];
      if (!e || e.resolved || e.from || e.proof ||
          entries.some(x => x.type === "set" && x.from === s.key)) continue;
      entries[i] = {...e, from:s.key, actionFrame:p.action, actionMs:this.frames.get(p.action).ms,
        proof:{basis:r.kind, from:s.key, ms:e.ms, frame:r.applied_frame}};
      if (s.short) entries.splice(i, 0, {key:s.key, type:"play", basis:r.kind, id:s.id,
        seat:s.seat, codes:[s.code], frame:s.frame, ms:this.frames.get(s.frame).ms, sourceOnly:true});
    }
  }

  candidate(f, through = f) {
    const original = this.frames.get(f);
    const r = [...this.active(through, "hand_candidate")].find(x => x.applied_frame === f);
    if (!original || !r) return;
    return {...original, hand:r.payload.hand.map(code => ({code,seat:0,zone:"hand"})),
      turn:{state:"ready",frame:f,ms:original.ms,basis:"hand_candidate"}};
  }

  gates(at, rule, missing, q = this.replay(at, false, rule), hand = at.hand.map((t) => t.code)) {
    const history_resolved =
      !q.pending && !q.invalidOrder && !q.gaps.length && !q.differences.length;
    const current_action_stable =
      at.turn?.state === "ready" &&
      !at.blocked &&
      (at.turn.frame == null || at.turn.frame === at.frame) &&
      !this.inProgress.has(at.frame) &&
      !this.holds.has(at.frame);
    const comparison_allowed =
      history_resolved && current_action_stable && !q.blocked && legal(q, hand, rule, missing);
    return { history_resolved, current_action_stable, comparison_allowed };
  }

  decision(key, rule, missing) {
    let d = super.decision(key, rule, missing);
    if (d.play && !d.view && this.revisions.size) {
      const stop = d.play.ref?.frame ?? d.play.frame;
      const choices = [...this.active(this.last.frame, "hand_candidate")].filter(r =>
        r.applied_frame < stop && d.play.ms - this.frames.get(r.applied_frame).ms <= 3500 &&
        (!d.at || (r.payload.basis === "post_call_ready" && r.applied_frame < d.at.frame &&
                   this.inProgress.has(d.at.frame))));
      if (choices.length === 1) {
        const f = choices[0].applied_frame, copy = Object.create(this);
        copy.frames = new Map(this.frames).set(f, this.candidate(f));
        d = super.decision.call(copy, key, rule, missing);
      }
    }
    if (!d.at)
      return {
        ...d,
        history_resolved: false,
        current_action_stable: false,
        comparison_allowed: false,
      };
    const gates = this.gates(d.at, rule, missing, d.record, d.hand);
    const stop = d.play.ref?.frame ?? d.play.frame;
    const between = (f) => f > d.at.frame && f < stop;
    for (const r of this.revisions.values()) {
      if (r.kind !== "hand_candidate" && r.applied_frame != null && (between(r.applied_frame) || between(r.invalidated_frame)))
        gates.comparison_allowed = false;
    }
    if (!d.view || d.play.revision_id) gates.comparison_allowed = false;
    if (!gates.comparison_allowed && d.view) {
      delete d.view;
      d.blocked = "取证后局面已变化或动作尚未稳定";
    }
    return { ...d, ...gates };
  }
}
if (typeof module !== "undefined") module.exports = EventBook;

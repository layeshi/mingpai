"use strict";

const V22 = typeof module === "undefined" ? EventBook : require("./event_book.js");
const extensions = new Set(["opening_verified", "gap_continuity_resolved",
  "upgrade_origin_inherited", "self_hu_exit_resolved"]);
const endpoint = (e, p) => e?.type === "play" && e.key === p?.key &&
  e.frame === p.frame && e.seat === p.seat && e.codes[0] === p.code;

class V23Book extends V22 {
  supplement(r, entries) {
    if (r.basis?.model !== "strip_v23") return super.supplement(r, entries);
    const {seat,pack,codes,supplement:ids,source} = r.payload;
    const n = {triple_3:3,quad_4:4}[r.basis.layout];
    if (!n || !source || !Array.isArray(codes) || codes.length !== n ||
        !Array.isArray(ids) || ids.length !== n || new Set(ids).size !== n ||
        ![1,2,3].includes(seat) || pack !== "strip-" + source.key || r.target_key !== pack ||
        !this.frames.has(r.occurred_frame) || entries.some(e =>
          e.type === "set" && (e.seat === seat || e.from === source.key))) return;
    return {key:pack,type:"set",pack,seat,codes,ids,basis:"strip_corroborated",
      frame:r.occurred_frame,ms:this.frames.get(r.occurred_frame).ms};
  }

  observeTurn(row) {
    // Let EventBook manage activation, expiry, conflicts and edit dependencies.
    for (const r of row.revisions ?? []) {
      if (!extensions.has(r?.kind) || r.basis?.verified !== true ||
          typeof r.revision_id !== "string" || !r.revision_id ||
          this.revisions.has(r.revision_id) || (r.segment ?? row.segment) !== row.segment ||
          !r.payload || typeof r.target_key !== "string" || !r.target_key ||
          !Number.isSafeInteger(r.occurred_frame) || r.occurred_frame < 0 ||
          !Number.isSafeInteger(r.evidence_frame) || r.evidence_frame < r.occurred_frame ||
          !Array.isArray(r.invalidated_by) || r.invalidated_by.some(k => typeof k !== "string")) continue;
      const {kind, revision_id, target_key, occurred_frame, evidence_frame, payload, basis, invalidated_by} = r;
      this.revisions.set(revision_id, structuredClone({kind, revision_id, target_key, occurred_frame,
        evidence_frame, payload, basis, invalidated_by, segment:row.segment, received_frame:row.frame}));
    }
    super.observeTurn(row);
    const c = row.visual_confirmation;
    if ((c?.retained || c?.exposed) && c.verified === true && row.frame === c.frame && row.segment === c.segment)
      this.confirmations.set(row.frame,structuredClone(c));
  }

  bind(r) {
    if (!extensions.has(r.kind)) return super.bind(r);
    const p = r.payload, f = r.effective_frame;
    const get = key => this.entries.find(e => e.key === key);
    const e = get(r.target_key) ?? this.reveals.find(x => x.key === r.target_key);
    if (!e || e.frame !== r.occurred_frame) return;
    const plays = this.entries.filter(x => x.type === "play");
    let deps;
    switch (r.kind) {
      case "opening_verified":
        if (get("gap")?.frame !== p.segment_start || get("gap")?.type !== "gap" ||
            !endpoint(e, p.first) || this.entries.find(x => ["play","set","change"].includes(x.type)) !== e)
          return;
        deps = ["gap"];
        break;
      case "gap_continuity_resolved": {
        const a = get(p.play_a?.key);
        if (!endpoint(a,p.play_a) || !endpoint(e,p.play_b) || a.frame !== p.start ||
            e.frame !== p.end || plays[plays.indexOf(e)-1] !== a || e.ms-a.ms <= 5000) return;
        deps = [a.key, "interval-" + p.start + "-" + p.end];
        break;
      }
      case "self_hu_exit_resolved": {
        const a = get(p.prior), b = get(p.following);
        if (p.rule !== "sc-v1" || !this.reveals.includes(e) || e.seat !== p.seat ||
            ![1,2,3].includes(e.seat) || e.kind !== "unknown" || a?.type !== "play" ||
            b?.type !== "play" || !(a.frame < e.start && e.frame < b.frame) ||
            plays[plays.indexOf(b)-1] !== a) return;
        deps = [a.key,b.key];
        break;
      }
      case "upgrade_origin_inherited": {
        const old = get(p.prior);
        if (old?.type !== "set" || e.basis !== "pack_upgraded" || e.type !== "change" ||
            old.pack !== p.pack || e.pack !== p.pack || old.seat !== p.seat || e.seat !== p.seat ||
            old.frame >= e.frame || old.codes.length !== 3 || e.codes.length !== 4 ||
            new Set([...old.codes,...e.codes,p.code]).size !== 1 || typeof p.origin !== "string") return;
        const previous = this.frames.get(e.frame-1);
        if (!previous || !["cs-v1","sc-v1"].some(rule => {
          const items = super.replay(previous,false,rule).items;
          return items.some(x => x.key === old.key && !x.pending && x.from === p.origin) &&
            items.some(x => x.key === p.origin && x.taken === old.key);
        })) return;
        deps = [old.key,p.origin];
        break;
      }
    }
    r.invalidated_by = [...new Set([...r.invalidated_by,...deps])];
    if ([e.key,...r.invalidated_by].some(k => this.edits.has(k))) return;
    for (const prior of this.active(f,r.kind)) {
      if (prior.target_key !== e.key) continue;
      if (JSON.stringify(prior.payload) !== JSON.stringify(p)) this.invalidate(e.key,"conflict");
      return;
    }
    r.applied_frame = f;
  }

  // A reconstruction used only to close a call is never a reported throw.
  plays() {
    return super.plays().filter(p => !p.sourceOnly);
  }

  replay(at = this.current, raw = false, rule = this.rule) {
    const c = this.confirmations.get(at?.frame)?.retained;
    if (c?.key && !this.edits.size && !this.activity.edits &&
        this.entries.some(e => endpoint(e,c) && e.id === c.id) &&
        !at.publicTiles.some(t => t.id === c.id))
      at = {...at, publicTiles:[...at.publicTiles,{...c,zone:"river"}]};
    if (at) for (const r of this.active(at.frame,"claim_origin_resolved")) {
      const p = r.payload;
      if (p.rules && !p.rules.includes(rule)) continue;
      const stale = [p.stale,...(p.duplicates ?? [])].filter(Boolean);
      if (stale.length) at = {...at,publicTiles:at.publicTiles.filter(t => !stale.some(s =>
        t.id === s.id && t.zone === s.zone && t.seat === s.seat && t.code === s.code &&
        t.frame === s.frame && t.pack == null))};
    }
    if (!this.revisions.size && this.confirmations.get(at?.frame)?.exposed)
      return super.replay.call(Object.assign(Object.create(this),{branchRule:rule}),at,raw,rule);
    return super.replay(at,raw,rule);
  }

  departures(at, edits) {
    const out = super.departures(at, edits);
    if (at && this.branchRule === "sc-v1")
      for (const r of this.active(at.frame,"self_hu_exit_resolved")) {
        const i = out.findIndex(e => e.key === r.target_key && e.kind === "unknown");
        if (i >= 0) out[i] = {...out[i],kind:"self",from:undefined};
      }
    return out;
  }

  linkCalls(entries, edits, at) {
    super.linkCalls(entries, edits, at);
    if (!at) return;
    const get = k => entries.find(e => e.key === k);
    const project = (e, delta) => { entries[entries.indexOf(e)] = {...e,...delta}; };
    const confirmation = this.confirmations.get(at.frame);
    if (this.branchRule === "sc-v1" && !this.activity.edits)
      for (const s of confirmation?.exposed ?? []) {
        const x = get(s.key);
        if (x?.basis === "seat_pending" && x.frame === s.frame && x.id === s.id &&
            s.rechecked <= at.frame && this.reveals.some(e => e.key === s.exit &&
              e.kind === "hu" && e.seat === s.seat && e.frame < x.frame))
          project(x,{resolved:true});
      }
    for (const r of this.active(at.frame,"opening_verified")) {
      const gap = get("gap");
      if (gap && endpoint(get(r.target_key),r.payload.first)) project(gap,{resolved:true});
    }
    for (const r of this.active(at.frame,"claim_origin_resolved")) {
      const p = r.payload, group = get(r.target_key);
      if (!group || group.from !== p.source.key || (this.branchRule && p.rules && !p.rules.includes(this.branchRule))) continue;
      const check = get(p.overlap);
      if (check?.basis === "kong_pending" && check.pack === group.pack && check.frame === p.check_frame)
        project(check,{resolved:true});
      for (const s of p.duplicates ?? []) {
        const x = get(s.key), pack = get(s.pack_key);
        if (!endpoint(x,s) || x.id !== s.id || pack?.type !== "set" ||
            !pack.codes.includes(s.code) || pack.seat !== x.seat || pack.frame >= x.frame) continue;
        // Quarantine the alias during the call only. Across later actions
        // insist on a replacement landing, so an unseen copy is never debited.
        const later = entries.filter(y => y.type === "play" && y.frame > group.frame);
        if (!later.length || later.some(y => y.seat === x.seat && y.codes[0] === s.code))
          project(x,{resolved:true});
      }
    }
    for (const r of this.active(at.frame,"upgrade_origin_inherited")) {
      const p = r.payload, old = get(p.prior), up = get(r.target_key);
      if (!up || !old || old.from !== p.origin || !get(p.origin) ||
          entries.some(x => x.type === "set" && x !== old && x.from === p.origin)) continue;
      // PracticeBook replaces the pack in place. Keep the one original debit.
      const action = Math.min(up.actionFrame ?? up.frame, p.action ?? up.frame);
      if (!(action > old.frame && action <= up.frame && this.frames.has(action))) continue;
      project(up,{from:old.from, inheritedFrom:old.key, revision_id:r.revision_id,
        actionFrame:action, actionMs:this.frames.get(action).ms});
      const x = get(p.shadow), receiver = get(p.receiver);
      if (x?.type === "play" && x.codes[0] === p.code && x.key !== p.origin &&
          receiver?.type === "set" && receiver.ids.includes(x.id) && receiver.seat === x.seat &&
          x.frame < receiver.frame && receiver.frame < up.frame && !edits.has(x.key))
        project(x,{resolved:true});
    }
  }

  checkOrder(q, at, edits, rule) {
    const prior = q.blocked;
    super.checkOrder(q,at,edits,rule);
    if (!at || !q.gaps.length) return q;
    for (const r of this.active(at.frame,"gap_continuity_resolved")) {
      const p = r.payload, i = q.order.findIndex(e => e.key === r.target_key);
      if (q.order[i-1]?.key !== p.play_a.key) continue;
      const j = q.gaps.findIndex(g => g.start === p.start && g.frame === p.end &&
        g.reason === "弃牌间隔较长，核对是否漏记吃碰杠");
      if (j >= 0) {
        q.gaps.splice(j,1);
        if (!prior) q.blocked = q.gaps[0]?.reason || "";
      }
    }
    return q;
  }
}
if (typeof module !== "undefined") module.exports = V23Book;

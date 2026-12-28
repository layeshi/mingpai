#pragma once
#include "../../src/b15_transition.hpp"

namespace mingju::regional::gold {
using Input = array<float, 256>;

// Only the public player view is available here. A call is conditional on
// winning priority. Summarize the best waits across its possible discards.
inline array<float, 16> opportunities(const View &v, const string &op, const plans::Supply &pool) {
    auto h = v.hand;
    auto p = v.packs;
    bool call = balance::width::call(op);
    int kind = actor::kind(op);
    if (call) {
        auto u = balance::width::postClaim(v, op);
        h = u.hand;
        p = u.packs;
    } else if (kind == actor::Play) {
        --h.at(parse(op.substr(5)));
    } else if (kind == actor::Open || kind == actor::Replacement) {
        int t = parse(op.substr(op.find(' ') + 1));
        int n = v.actor != v.seat ? 3 : h[t] == 4 ? 4 : 1;
        h[t] -= n;
        if (n == 1) {
            for (auto &pack : p)
                if (pack.type == 2 && pack.tile == t) pack.type = 3;
        } else p.push_back({3, t, n == 4 ? 0 : 1});
    }
    bool open = std::all_of(p.begin(), p.end(), [](auto &m) { return m.offer != 0; });
    array<float, 16> best{};
    for (int d = call ? 0 : -1; d < (call ? 27 : 0); d++) {
        if (call && !h[d]) continue;
        if (call) --h[d];
        auto mask = waits::State(h, p).masks();
        array<float, 16> r{};
        r[0] = p.size() / 4.f;
        r[1] = open && p.size() == 4;
        r[2] = open && p.size() == 3;
        r[3] = open && p.size() == 2;
        for (int t = 0; t < 27; ++t) {
            if (!pool.n[t]) continue;
            if (mask.win & (1u << t)) {
                ++h[t];
                int pay = handScore(h, p, -1);
                --h[t];
                r[4] += pool.draw[t];
                r[5] += pool.fast[t];
                r[6] += pool.draw[t] * (pay / 6.f);
                r[7] += pool.fast[t] * (pay / 6.f);
                r[8] += pool.n[t] / 8.f;
                r[9] += pay > 6 ? pool.n[t] / 8.f : 0;
            }
            if (!open || p.size() == 4) continue;
            if (h[t] >= 2) r[10] += pool.fast[t];
            int a = t % 9;
            if ((a >= 2 && h[t - 1] && h[t - 2]) ||
                (a >= 1 && a <= 7 && h[t - 1] && h[t + 1]) ||
                (a <= 6 && h[t + 1] && h[t + 2])) r[11] += pool.chi[t];
            if (h[t]) {
                r[12] = std::max(r[12], pool.fast[t]);
                r[13] = std::max(r[13], pool.draw[t]);
            }
        }
        r[14] = (3 * r[10] + r[11]) * r[2];
        r[15] = (3 * r[10] + r[11]) * r[3];
        for (size_t i = 0; i < r.size(); ++i) best[i] = std::max(best[i], r[i]);
        if (call) ++h[d];
    }
    return best;
}

inline bool eligible(const View &v) {
    if (!v.gold || v.legal.size() < 2 || v.phase == "START" || v.phase == "ROB" ||
        v.phase == "BLOOM" || v.phase == "CANNON") return false;
    bool win = std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end();
    return !win || (v.phase == "PLAY" && v.fan.total == 1);
}

inline vector<Input> features(const View &v) {
    if (!eligible(v)) throw std::invalid_argument("not a cs-v2 choice");
    actor::Observation obs(v);
    auto rows = obs.choices();
    vector<Input> result(rows.size());
    int most = 0;
    for (int s = 0; s < 4; ++s)
        if (s != v.seat)
            most = std::max(most, std::accumulate(v.exposed[s].begin(), v.exposed[s].end(), 0));
    for (size_t i = 0; i < rows.size(); ++i) {
        auto &x = result[i];
        std::copy(rows[i].begin(), rows[i].end(), x.begin());
        auto old = transition::estimate(rows[i], 794);
        std::copy(old.begin(), old.end(), x.begin() + 224);
        x[232] = actor::forward(rows[i], 785)[0];
        x[233] = v.actor == v.dealer;
        x[234] = v.phase == "SEA";
        x[235] = std::accumulate(v.lockedSeats.begin(), v.lockedSeats.end(), 0);
        x[236] = v.lockedSeats[v.seat];
        x[237] = most / 12.f;
        x[238] = v.passedValue[v.seat] > 0;
        x[239] = v.seat == v.dealer;
        auto extra = opportunities(v, v.legal[i], obs.pool);
        std::copy(extra.begin(), extra.end(), x.begin() + 240);
    }
    return result;
}
} // namespace mingju::regional::gold

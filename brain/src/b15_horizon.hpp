#pragma once
#include "b15_target_choice_rank.hpp"
namespace mingju::regional::horizon {
using Input = array<float, 256>;
inline constexpr Balance parent{6, 1, 85, 165, 300, 25, 120, 0, 0, 0, 0, 0,
                                0, 0, 0,  0,   0,   0,  0,   0, 0, 0, 0, 632};
// Hand and melds just after the proposed discard, using the same unseen pool.
inline Input encode(const View &v, const Counts &h, const vector<Pack> &p, const plans::Supply &pool) {
    auto core = pool.describe(v, h, p);
    auto goal = targets::estimate(h, p, pool);
    auto masks = waits::State(h, p).masks();
    Input x{};
    std::copy(core.begin(), core.end(), x.begin());
    int n = 216;
    auto add = [&](float q) { x.at(n++) = q; };
    for (auto *r : {&goal.pungs, &goal.flush, &goal.pairs}) {
        for (int d = 1; d <= 5; d++)
            add(std::log1p(r->sum[d]));
        add(r->value(.6f));
        add(r->value(1.f));
    }
    for (auto mask : {masks.win, masks.high}) {
        float copies = 0, draw = 0, fast = 0, give = 0, types = 0, high = 0;
        for (; mask; mask &= mask - 1) {
            int t = __builtin_ctz(mask);
            if (!pool.n[t])
                continue;
            copies += pool.n[t];
            types++;
            draw += pool.draw[t];
            give += pool.give[t];
            fast += pool.fast[t];
            high = std::max(high, pool.draw[t]);
        }
        for (float z : {copies / 8, types / 4, draw, fast, give, high})
            add(z);
    }
    float danger = 0, threat = 0, dead = 0, ready = 0;
    for (int t = 0; t < 27; t++) {
        danger += pool.draw[t] * pool.risk[t];
        threat = std::max(threat, pool.risk[t]);
        dead += h[t] == 2 && pool.n[t] == 0;
        ready += h[t] == 2 && pool.n[t] == 2;
    }
    add(danger);
    add(threat);
    add(dead / 4);
    add(ready / 4);
    for (int i = 1; i <= 3; i++) {
        auto &a = v.exposed[(v.seat + i) % 4];
        add(std::accumulate(a.begin(), a.end(), 0) / 12.f);
    }
    if (n != 256)
        throw std::logic_error("horizon input width");
    return x;
}
} // namespace mingju::regional::horizon

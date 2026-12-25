#pragma once
#include "cs_outcome.hpp"
namespace mingju::regional::sampled {
using Pair = array<Outcome, 2>;
inline void adjust(Outcome &y, int actor, int winner, int points, int seat, float weight) {
    bool self = actor == winner, big = points == 6;
    if (seat == winner) {
        y[0] += weight * points * (self ? 3 : 1);
        y[1] += weight;
        y[2] += weight * big;
        y[5] += weight * self;
        y[6] += weight * (big && self);
    } else if (self) {
        y[0] -= weight * points;
        y[7] += weight;
    } else if (seat == actor) {
        y[0] -= weight * points;
        y[3] += weight;
        y[4] += weight * points;
    }
}
inline void observe(const regional::Table &g, int seat, Pair &acc) {
    auto v = g.view(seat);
    if (v.phase != "DRAW")
        return;
    int s = v.actor;
    array<View, 4> obs;
    for (int j = 0; j < 4; j++)
        obs[j] = g.view(j);
    int drawn = obs[s].tile;
    --obs[s].hand.at(drawn);
    int total = v.left[0] + 3, check = 0;
    for (int t = 0; t < 27; t++) {
        int n = 4 - v.visible[t];
        for (int j = 0; j < 4; j++)
            n -= obs[j].hand[t] - (j != seat ? g.revealed(j)[t] : 0);
        if (n < 0 || n > 4 || (!n && t == drawn))
            throw std::logic_error("invalid conditional counts");
        if (!n)
            continue;
        check += n;
        float w = float(n) / total - float(t == drawn);
        for (int j = 0; j < 4; j++) {
            int a = (s + j) % 4;
            auto &h = obs[a].hand;
            ++h[t];
            int q = points(h, obs[a].packs, -1);
            --h[t];
            if (!q)
                continue;
            adjust(acc[j != 0], s, a, q, seat, w);
            break;
        }
    }
    if (check != total)
        throw std::logic_error("conditional pool mismatch");
}
} // namespace mingju::regional::sampled

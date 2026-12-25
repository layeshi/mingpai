#pragma once
#include "regional.hpp"
#include <stdexcept>
// Offline labels only. Conditional expectations are taken over draws
// after the recorded choice. Player evaluations never receive this type.
namespace mingju::regional::chance {
using Adjustment = array<array<float, 8>, 3>;
inline void observe(const Table &g, int seat, Adjustment &adj) {
    if (g.retired(seat))
        return;
    auto v = g.view(seat);
    if (v.phase != "DRAW")
        return;
    int owner = v.actor;
    array<View, 4> seats;
    int rivals = 0;
    for (int j = 0; j < 4; j++) {
        seats[j] = g.view(j);
        rivals += j != owner && !v.retired[j];
    }
    auto &draw = seats[owner];
    int drawn = draw.tile;
    --draw.hand.at(drawn);
    int missing = draw.lack[owner];
    bool clear = true;
    for (int k = 9 * missing; k < 9 * missing + 9; k++)
        if (draw.hand[k])
            clear = false;
    int total = v.left[0] + 1, count = 0;
    for (int t = 0; t < 27; t++) {
        int n = 4 - v.visible[t];
        for (auto &who : seats)
            n -= who.hand[t];
        if (n < 0 || n > 4 || (t == drawn && !n))
            throw std::logic_error("invalid wall counts");
        if (!n)
            continue;
        count += n;
        float w = float(n) / total - int(t == drawn);
        if (!clear)
            continue;
        if (t / 9 == missing) {
            // This tile must be cleared. Use the possible win, not
            // knowledge of whether another player will accept it.
            int losersCost = 0, ownWin = 0;
            for (int s = 0; s < 4; s++) {
                if (s == owner || v.retired[s])
                    continue;
                auto &other = seats[s];
                ++other.hand[t];
                int q = points(other.hand, other.packs, v.lack[s]);
                --other.hand[t];
                losersCost += q;
                if (s == seat)
                    ownWin = q;
            }
            auto &z = adj[1];
            if (owner == seat) {
                z[0] -= w * losersCost;
                z[3] += w * (losersCost > 0 && !v.previousLiability);
                z[4] += w * losersCost;
            } else if (ownWin) {
                z[0] += w * ownWin;
                z[1] += w;
                z[2] += w * (ownWin >= 2);
            }
            if (!losersCost && v.left[0] > 0) {
                for (int s = 0; s < 4; s++)
                    if (s != owner && !v.retired[s] && seats[s].hand[t] == 3 && v.lack[s] != t / 9) {
                        float cost = w * 2 * ((s == seat) - (owner == seat));
                        adj[2][0] += cost;
                        adj[2][6] += cost;
                    }
            }
            continue;
        }
        ++draw.hand[t];
        int amount = points(draw.hand, draw.packs, missing);
        --draw.hand[t];
        if (amount) {
            auto &z = adj[0];
            if (owner == seat) {
                z[0] += w * rivals * amount;
                z[1] += w;
                z[2] += w * (amount >= 2);
                z[7] += w;
            } else
                z[0] -= w * amount;
        }
        if (v.left[0]) {
            int q = draw.hand[t] == 3 ? 2 : 0;
            for (auto &p : draw.packs)
                if (p.type == 2 && p.tile == t)
                    q = 1;
            float cost = w * q * (owner == seat ? rivals : -1);
            adj[2][0] += cost;
            adj[2][6] += cost;
        }
    }
    if (total != count)
        throw std::logic_error("incomplete wall counts");
}
} // namespace mingju::regional::chance

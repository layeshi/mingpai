#pragma once
#include "b15_plans.hpp"
#include <cstdint>
#include <stdexcept>
namespace mingju::regional::targets {
using Bits = std::uint64_t;
inline Bits copies(int rank, int n) { return ((Bits(1) << n) - 1) << (4 * rank); }
// Every legal single-suit completion with a pair and up to four melds.
// Seven pairs are counted by the separate pairs recurrence.
struct Flushes {
    array<vector<Bits>, 5> masks;
    void extend(Bits mask, int depth, int after) {
        masks.at(depth).push_back(mask);
        if (depth == 4)
            return;
        for (int group = after; group < 16; group++) {
            Bits next = mask;
            bool valid = true;
            for (int i = 0; i < 3; i++) {
                int t = group < 9 ? group : group - 9 + i;
                int count = __builtin_popcountll(next & copies(t, 4));
                if (count == 4) {
                    valid = false;
                    break;
                }
                next |= copies(t, count + 1);
            }
            if (valid)
                extend(next, depth + 1, group);
        }
    }
    Flushes() {
        for (int i = 0; i < 9; i++)
            extend(copies(i, 2), 0, 0);
        for (auto &v : masks) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        }
    }
};
// Keep the exact one-away set separately from the scores.
struct Mass {
    float sum[6]{};
    unsigned near = 0;
    void add(const Mass &prev, int miss, int t, float weight) {
        if (miss == 0)
            near |= prev.near;
        if (miss == 1 && prev.sum[0] > 0)
            near |= 1u << t;
        for (int i = 0; i + miss <= 5; i++)
            sum[i + miss] += weight * prev.sum[i];
    }
    float value(float factor) const {
        float carry = 0;
        for (int i = 5; i >= 1; i--)
            carry = carry * factor + sum[i];
        return std::log1p(carry);
    }
};
struct Potential {
    Mass flush, pungs, pairs;
    unsigned special = 0;
    unsigned oneAway() const { return flush.near | pungs.near | pairs.near | special; }
};
inline Potential estimate(const Counts &h, const vector<Pack> &p, const plans::Supply &pool) {
    Potential out{};
    bool chow = false, jiang = true, allOpen = p.size() == 4;
    unsigned suits = 0;
    for (auto &m : p) {
        chow |= m.type == 1;
        jiang &= m.type != 1 && m.tile % 3 == 1;
        allOpen &= m.offer != 0;
        suits |= 1u << (m.tile / 9);
    }
    for (int t = 0; t < 27; ++t)
        if (h[t] && t % 3 != 1) jiang = false;
    if (jiang || allOpen)
        for (int t = 0; t < 27; ++t)
            if (pool.n[t] && ((jiang && t % 3 == 1) || (allOpen && h[t])))
                out.special |= 1u << t;
    int k = 4 - int(p.size());
    Mass pong[5][2]{}, pair[8]{};
    pong[0][0].sum[0] = pair[0].sum[0] = 1;
    float same[27][5]{}, take[27][5]{}, trip[27][5]{};
    for (int t = 0; t < 27; t++) {
        int n = pool.n[t];
        float draw = pool.draw[t], release = 1.5f * (pool.give[t] + pool.fast[t]);
        same[t][0] = take[t][0] = trip[t][0] = 1;
        for (int i = 1; i <= n; i++) {
            float left = float(n - i + 1) / n;
            float pick = 1 - std::exp(-5 * draw * left);
            float call = 1 - std::exp(-5 * (draw + release) * left);
            float chi = 1 - std::exp(-5 * (draw + .75f * pool.chi[t] + .10f * release) * left);
            take[t][i] = take[t][i - 1] * pick / i;
            trip[t][i] = take[t][i - 1] * call / i;
            same[t][i] = same[t][i - 1] * chi / i;
        }
        int two = std::max(0, 2 - h[t]), three = std::max(0, 3 - h[t]), four = 4 - h[t];
        if (!chow)
            for (int z = k; z >= 0; z--) {
                if (z < k && three <= n) {
                    for (int e = 0; e < 2; e++)
                        pong[z + 1][e].add(pong[z][e], three, t, trip[t][three]);
                }
                if (two <= n)
                    pong[z][1].add(pong[z][0], two, t, take[t][two]);
            }
        if (p.empty())
            for (int z = 6; z >= 0; z--) {
                if (two <= n)
                    pair[z + 1].add(pair[z], two, t, take[t][two]);
                if (z <= 5 && four <= n)
                    pair[z + 2].add(pair[z], four, t, take[t][four]);
            }
    }
    out.pungs = pong[k][1];
    out.pairs = pair[7];
    static const Flushes catalog;
    for (int suit = 0; suit < 3; suit++) {
        if (suits & ~(1u << suit))
            continue;
        Bits held = 0, available = 0;
        for (int i = 0; i < 9; i++) {
            int t = suit * 9 + i;
            held |= copies(i, h[t]);
            available |= copies(i, h[t] + pool.n[t]);
        }
        if (__builtin_popcountll(held) + 5 < 3 * k + 2)
            continue;
        for (auto mask : catalog.masks[k]) {
            if (mask & ~available)
                continue;
            Bits need = mask & ~held;
            int d = __builtin_popcountll(need);
            if (d > 5)
                continue;
            if (d == 1)
                out.flush.near |= 1u << (suit * 9 + __builtin_ctzll(need) / 4);
            float weight = 1;
            while (need) {
                int i = __builtin_ctzll(need) / 4;
                auto bits = copies(i, 4);
                weight *= same[suit * 9 + i][__builtin_popcountll(need & bits)];
                need &= ~bits;
            }
            out.flush.sum[d] += weight;
        }
    }
    return out;
}
} // namespace mingju::regional::targets

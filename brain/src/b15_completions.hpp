#pragma once
#include "b15_joint.hpp"
#include <map>
#include <cmath>
namespace mingju::regional::balance::completions {
// With at most two concealed groups left, enumerate every completed
// multiset once. No tile order or private hands enter this catalogue.
struct Shape {
    std::array<unsigned char, 7> tile{}, copies{};
    unsigned mask = 0;
    int n = 0;
    bool pung = false, jiang = false;
};
struct Catalogue {
    vector<Shape> by[3][27];
    Catalogue() {
        vector<array<int, 3>> groups;
        for (int t = 0; t < 27; t++) {
            groups.push_back({t, t, t});
            if (t % 9 <= 6)
                groups.push_back({t, t + 1, t + 2});
        }
        for (int k = 0; k <= 2; k++) {
            using Hand = std::array<unsigned char, 27>;
            std::map<Hand, Shape> unique;
            int size = int(groups.size());
            for (int i = 0; i < (k ? size : 1); i++)
                for (int j = 0; j < (k == 2 ? i + 1 : 1); j++)
                    for (int eye = 0; eye < 27; eye++) {
                        Hand h{};
                        h[eye] = 2;
                        bool pung = true;
                        for (int a = 0; a < k; a++) {
                            auto &set = groups[a == 0 ? i : j];
                            for (auto t : set)
                                ++h[t];
                            pung &= set[0] == set[1];
                        }
                        if (*std::max_element(h.begin(), h.end()) > 4)
                            continue;
                        auto &s = unique[h];
                        s.pung |= pung;
                        s.jiang |= eye % 3 == 1;
                    }
            for (auto &[h, flags] : unique) {
                for (int t = 0; t < 27; t++)
                    if (h[t]) {
                        Shape r = flags;
                        for (int i = 0; i < 27; i++)
                            if (h[i]) {
                                r.mask |= 1u << (i / 9);
                                int n = h[i] - (i == t);
                                if (n) {
                                    r.tile.at(r.n) = i;
                                    r.copies.at(r.n++) = n;
                                }
                            }
                        by[k][t].push_back(r);
                    }
            }
        }
    }
};
inline double chooseCount(int n, int k) {
    if (k < 0 || k > n)
        return 0;
    double z = 1;
    for (int i = 1; i <= k; i++)
        z = z * (n - i + 1) / i;
    return z;
}
// A combinatorial baseline, not a posterior. Model training learns how the
// actual opponent's discards change this estimate. Counts may undershoot
// in Changsha when tiles have been revealed at the opening.
inline std::array<float, 18> describe(const View &v, int s, int t) {
    std::array<float, 18> stats{};
    if (v.retired[s] || v.lack[s] == t / 9)
        return stats;
    int groups = 0, m = v.lack[s], total = 0, known = 0;
    unsigned shown = 0;
    Counts available{}, mandatory{};
    for (int i = 0; i < 27; i++) {
        int n = v.exposed[s][i];
        if (n) {
            if (n < 3)
                return stats;
            ++groups;
            shown |= 1u << (i / 9);
        }
        if (i / 9 == m)
            continue;
        int next = (v.seat + 1) % 4;
        int sent = std::max(0, v.exchanged.sent[i] - v.exposed[next][i] - v.discarded[next][i]);
        available[i] = std::max(0, 4 - v.hand[i] - v.visible[i] - sent);
        mandatory[i] = next == s ? sent : 0;
        total += available[i];
        known += mandatory[i];
    }
    if (groups < 2 || groups > 4)
        return stats;
    static const Catalogue table;
    static constexpr int ways[5][5] = {{1}, {1, 1}, {1, 2, 1}, {1, 3, 3, 1}, {1, 4, 6, 4, 1}};
    int k = 4 - groups;
    double denom = chooseCount(total, 3 * k + 1 - known);
    int any = 0, high = 0, pure = 0, weighted = 0, big = 0, flush = 0, pung = 0, eye = 0, match = 0;
    for (auto &h : table.by[k][t]) {
        if (m >= 0 && (h.mask & (1u << m)))
            continue;
        unsigned suits = h.mask | shown;
        bool clean = !(suits & (suits - 1)), rich = clean || h.pung;
        if (m < 0 && !rich && !h.jiang)
            continue;
        int mult = 1, left = known;
        for (int j = 0; j < h.n; j++) {
            int tile = h.tile[j], need = h.copies[j] - mandatory[tile];
            if (need < 0 || need > available[tile]) {
                mult = 0;
                break;
            }
            mult *= ways[available[tile]][need];
            left -= mandatory[tile];
        }
        if (!mult || left)
            continue;
        ++any;
        high += rich;
        pure += clean;
        weighted += mult;
        big += mult * rich;
        flush += mult * clean;
        pung += mult * h.pung;
        eye += mult * h.jiang;
        match += mult * (h.mask == shown);
    }
    float p = denom > 0 ? float(weighted / denom) : 0, norm = 1.f / std::max(1, weighted);
    stats = {1.f,
             float(!any),
             float(!high),
             float(!pure),
             std::log1p(float(any)) * .2f,
             std::log1p(float(weighted)) * .1f,
             std::log1p(1000 * p) * .2f,
             std::sqrt(p),
             big * norm,
             flush * norm,
             pung * norm,
             eye * norm,
             match * norm,
             float(k == 0),
             float(k == 1),
             float(k == 2),
             known / 3.f,
             float(v.lastDiscard[t] > v.lastTurn[s])};
    return stats;
}
inline Joint features(const View &v, int t) {
    auto x = joint(v, t);
    for (int j = 0; j < 3; j++) {
        auto stats = describe(v, (v.seat + j + 1) % 4, t);
        std::copy(stats.begin(), stats.end(), x.begin() + 60 * j + 23);
    }
    return x;
}
} // namespace mingju::regional::balance::completions

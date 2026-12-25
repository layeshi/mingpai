#pragma once
#include "../actor/returns.hpp"
#include "../switching/switch.hpp"
#include "../../src/suit_fit.hpp"
namespace mingju::regional::closed_suit {
inline int overlap(const View &v, int tile) {
    fit::Suit suits[3]{};
    for (int i = 0; i < 3; i++) {
        int key = 0;
        for (int j = 0; j < 9; j++) {
            int t = i * 9 + j;
            key += (v.hand[t] - (t == tile)) * fit::power[j];
        }
        suits[i] = fit::shapes(key);
    }
    return fit::allocate(suits, 4, -1).held;
}
struct Choice {
    string move;
    int cards = 0, pairs = 0, baseFit = 0, altFit = 0;
    Choice(const View &v, const string &base) : move(base) {
        if (v.lack[v.seat] >= 0 || v.phase != "DRAW" || v.actor != v.seat || v.legal.size() < 2 ||
            !v.packs.empty() || v.fan.total > 0 || v.left[0] <= 0)
            return;
        for (auto &a : v.legal)
            if (a.find("PLAY ") != 0)
                return;
        int t = parse(base.substr(5)), s = t / 9;
        int n[3]{};
        for (int i = 0; i < 27; i++) {
            n[i / 9] += v.hand[i];
            pairs += v.hand[i] >= 2;
        }
        cards = n[s];
        if (cards < 6 || cards <= n[(s + 1) % 3] || cards <= n[(s + 2) % 3])
            return;
        baseFit = overlap(v, t);
        auto rows = actor::Observation(v).choices();
        auto &b = rows.at(actor::indexOf(v, base));
        float best = -1.e30f;
        for (size_t i = 0; i < v.legal.size(); i++) {
            int u = parse(v.legal[i].substr(5));
            if (u / 9 == s || v.hand[u] != 1)
                continue;
            int f = overlap(v, u);
            auto &x = rows[i];
            if (f < baseFit || x[80] < b[80] || x[84] < b[84] || x[85] < b[85] || x[89] < b[89])
                continue;
            float q = transition::score(transition::estimate(x, 794), later::fixed,
                                        actor::forward(x, 785)[0], false);
            if (q > best) {
                best = q;
                altFit = f;
                move = v.legal[i];
            }
        }
    }
};
} // namespace mingju::regional::closed_suit

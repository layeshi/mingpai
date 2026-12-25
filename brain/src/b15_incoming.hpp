#pragma once
#include "b15_exchange.hpp"
#include "b15_dual.hpp"
#include "b15.hpp"
#include <random>
#include <stdexcept>

namespace mingju::regional::exchange {
// Sample ONLY from the 95 tiles not held in our starting hand. The artificial
// upstream player's exchange is computed before it receives any new tiles.
using Gift = array<int, 3>;
inline Gift simulateGift(const Counts &h) {
    int color = -1, best = 10000;
    Gift chosen{};
    for (int s = 0; s < 3; s++) {
        int n = 0;
        int keys[13];
        for (int j = 0; j < 9; j++) {
            int t = s * 9 + j;
            int cost = h[t] + (j ? h[t - 1] : 0) + (j < 8 ? h[t + 1] : 0);
            for (int k = 0; k < h[t]; k++)
                keys[n++] = cost * 32 + t;
        }
        if (n < 3 || 20 * n > best)
            continue;
        std::partial_sort(keys, keys + 3, keys + n);
        int total = n * 20 + keys[0] / 32 + keys[1] / 32 + keys[2] / 32;
        if (total < best) {
            color = s;
            best = total;
            for (int k = 0; k < 3; k++)
                chosen[k] = keys[k] % 32;
        }
    }
    if (color < 0)
        throw std::logic_error("invalid sample for exchange");
    return chosen;
}
inline vector<Gift> distribution(const View &v, int count) {
    if (v.phase != "SWAP" || count < 1 || count > 192)
        throw std::logic_error("not an opening");
    vector<int> bag;
    for (int t = 0; t < 27; t++)
        for (int i = v.hand[t]; i < 4; i++)
            bag.push_back(t);
    if (bag.size() != 95)
        throw std::logic_error("initial hand size");
    // Fixed integration nodes common to all actions, independent of the
    // simulated table's wall seed or PRNG state.
    std::mt19937 rng(415015);
    vector<Gift> sample;
    for (int i = 0; i < count; i++) {
        Counts h{};
        for (int j = 0; j < 13; j++) {
            std::swap(bag[j], bag[j + rng() % (95 - j)]);
            ++h[bag[j]];
        }
        sample.push_back(simulateGift(h));
    }
    return sample;
}
template <size_t N>
inline float forecast(const View &v, const string &action, const vector<Gift> &sample, const Balance &w,
                      const float (&net)[N]) {
    View post = v;
    post.phase = post.request = "LACK";
    post.legal = {"LACK W", "LACK B", "LACK T"};
    for (int pos : {5, 8, 11}) {
        int t = parse(action.substr(pos, 2));
        --post.hand[t];
        ++post.exchanged.sent[t];
    }
    float expected = 0;
    for (auto &gift : sample) {
        for (int t : gift) {
            ++post.hand[t];
            ++post.exchanged.received[t];
        }
        float best = -1e6f;
        for (auto &decl : post.legal) {
            auto y = balance::utility<176>(encode(post, decl), net);
            float u = y[0] + .01f * (w[2] * y[1] + w[4] * y[2] - w[3] * y[3]);
            best = std::max(best, u);
        }
        expected += best;
        for (int t : gift) {
            --post.hand[t];
            --post.exchanged.received[t];
        }
    }
    return expected / sample.size();
}
} // namespace mingju::regional::exchange

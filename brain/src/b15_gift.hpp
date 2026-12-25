#pragma once
#include "b15_exchange.hpp"
#include "b15_dual.hpp"

namespace mingju::regional::gift {
#include "swapDual.inc"
#include "lackDual.inc"
using Input = array<float, 256>;
inline float baseValue(const array<float, 8> &p) {
    return p[0] + .01f * (70 * p[1] + 160 * p[2] - 350 * p[3]);
}
inline float score(const View &v, const string &action, Input *input = nullptr) {
    auto x = exchange::encode(v, action);
    auto y =
        v.phase == "SWAP" ? balance::utility<176>(x, swapDual) : balance::utility<176>(x, lackDual);
    // Reproduce the two-stage interpolation in the original policy.
    float initial = x[103] * 5 + 70 * .01f * x[96] - 350 * .01f * x[101] + 160 * .01f * x[97];
    float original = initial + (baseValue(y) - initial);
    if (!input)
        return original;
    if (v.phase != "SWAP")
        throw std::logic_error("exchange only");
    std::copy(x.begin(), x.end(), input->begin());
    int j = x.size();
    auto add = [&](float f) { input->at(j++) = f; };
    for (float f : y)
        add(f);
    auto keep = v.hand;
    Counts sent{};
    int suit = -1;
    for (int i : {5, 8, 11}) {
        int t = parse(action.substr(i, 2));
        ++sent[t];
        --keep[t];
        suit = t / 9;
    }
    for (int k = 0; k < 3; k++) {
        int s = (suit + k) % 3;
        for (int i = 0; i < 9; i++)
            add(keep[9 * s + i] / 4.f);
    }
    // For each possible completion of the offered tiles count only
    // copies outside our starting hand. No receiver cards are observed.
    for (int i = 0; i < 9; i++) {
        int t = 9 * suit + i;
        int n = 4 - v.hand[t];
        int joined = 0, loose = 0, own = 0;
        for (int a = std::max(0, i - 2); a <= std::min(i, 6); a++) {
            int first = 9 * suit + a + (i == a);
            int last = 9 * suit + a + 2 - (i == a + 2);
            joined += sent[first] && sent[last];
            loose += bool(sent[first]) + bool(sent[last]);
            own += keep[first] && keep[last];
        }
        add(sent[t] * n / 6.f);
        add(joined * n / 8.f);
        add(loose * n / 12.f);
        add(own * n / 8.f);
        add(sent[t] > 0 && keep[t] > 0);
    }
    if (j != 256)
        throw std::logic_error("exchange feature width");
    return original;
}
inline string declare(const View &v) {
    float best = -1e9f;
    string op;
    for (auto &a : v.legal) {
        float q = score(v, a);
        if (q > best) {
            best = q;
            op = a;
        }
    }
    return op;
}
} // namespace mingju::regional::gift

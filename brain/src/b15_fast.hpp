#pragma once
#include "b15_plans.hpp"
namespace mingju::regional::plans {
#include "b13Fast.inc"
#include "b14Fast.inc"
// Complete the handInput features with the same 16 terms used at fitting.
// A hypothetical incoming tile consumes one unobserved copy of its kind.
inline array<float, 64> compact(const HandInput &shape, const Counts &hand, const Supply &p,
                                int incoming) {
    array<float, 64> x{};
    std::copy(shape.begin(), shape.end(), x.begin());
    int triples = 0, pairs = 0, live = 0, twice = 0;
    float cost = 0, safe = 0, bad = 0;
    for (int i = 0; i < 27; i++) {
        if (!hand[i])
            continue;
        int n = p.n[i] - (i == incoming);
        triples += hand[i] >= 3;
        cost += p.risk[i];
        safe += p.risk[i] < .012f;
        bad += p.risk[i] > .08f;
        if (hand[i] > 2 || !n) {
            pairs += hand[i] == 2;
            continue;
        }
        float ratio = float(n) / p.n[i];
        int offset = hand[i] == 2 ? 56 : 59;
        x[offset] += p.draw[i] * ratio;
        x[offset + 1] += p.give[i] * ratio;
        x[offset + 2] += p.fast[i] * ratio;
        if (hand[i] == 1 && i % 3 == 1) {
            x[62] += p.draw[i] * ratio;
            x[63] += p.give[i] * ratio;
        }
        if (hand[i] == 2) {
            ++pairs;
            ++live;
            twice += n == 2;
        }
    }
    x[48] = cost;
    x[49] = safe / 8;
    x[50] = bad / 8;
    x[51] = live / 4.f;
    x[52] = twice / 4.f;
    x[53] = triples / 4.f;
    x[54] = pairs / 6.f;
    x[55] = (shape[3] * 4 - triples - pairs) / 5;
    return x;
}
inline array<float, 8> futureHand(const HandInput &shape, const Counts &hand, const Supply &p,
                                  int incoming, int mode) {
    auto x = compact(shape, hand, p, incoming);
    auto y = infer<8>(x, mode == 501 ? b13Fast : b14Fast);
    if (mode == 503) {
        auto z = changshaParent(shape);
        for (int j = 0; j < 8; j++)
            y[j] = .5f * (y[j] + z[j]);
    }
    return y;
}
} // namespace mingju::regional::plans

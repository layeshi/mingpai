#pragma once
#include "b15_experts.hpp"

namespace mingju::regional::balance::experts {
#include "csResults.inc"
using Distribution = array<float, 9>;
inline Distribution forecastResult(const Input &x) {
    const float *weights = csResults;
    static_assert(sizeof(csResults) / sizeof(float) == 257 * 80 + 81 * 40 + 41 * 9);
    auto h = dense<80>(x, weights, true);
    auto g = dense<40>(h, weights, true);
    auto p = dense<9>(g, weights, false);
    float top = *std::max_element(p.begin(), p.end());
    float sum = 0;
    for (auto &q : p) {
        q = std::exp(q - top);
        sum += q;
    }
    for (auto &q : p)
        q /= sum;
    return p;
}
inline float expectation(const Distribution &p, const Balance &w) {
    float win = p[1] + p[2] + p[3] + p[4];
    float high = p[2] + p[4], loss = p[5] + p[6], cost = p[5] + 6 * p[6], self = p[3] + p[4];
    float paid = p[7] + 6 * p[8];
    float net = p[1] + 6 * p[2] + 3 * p[3] + 18 * p[4] - cost - paid;
    return net + .01f * (w[2] * win + w[3] * high - w[4] * loss - w[5] * cost + w[6] * self +
                         w[7] * p[4] - w[8] * paid);
}
} // namespace mingju::regional::balance::experts

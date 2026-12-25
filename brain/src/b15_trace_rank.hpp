#pragma once
#include "b15.hpp"
#include "b15_trace.hpp"
namespace mingju::regional::trace {
#include "csTraceAdjust.inc"
inline bool enabled(const Balance &w) { return w[23] >= 731 && w[23] <= 733; }
using Estimates = array<float, 4>;
inline Estimates predict(const Row &x) {
    auto y = balance::utility<256>(x, csTraceAdjust);
    for (int k = 0; k < 2; k++) {
        float p = std::clamp(x[k], 1.e-7f, 1.f - 1.e-7f);
        y[k] += std::log(p / (1 - p));
    }
    for (int i = 0; i < 6; i++)
        y[i] = 1.f / (1.f + std::exp(-y[i]));
    return {y[0], y[1], y[2] * y[4], y[3] * y[5]};
}
inline Estimates adjustment(const View &v, int t) {
    Estimates diff{};
    if (t < 0)
        return diff;
    for (int s = 0; s < 4; s++)
        if (s != v.seat) {
            auto x = encode(v, s, t);
            auto y = predict(x);
            for (int i = 0; i < 4; i++)
                diff[i] += y[i] - x[i % 2];
        }
    return diff;
}
inline float penalty(const Balance &w, const Estimates &d) {
    float mix = w[23] == 731 ? 0.f : w[23] == 732 ? 1.f : .5f;
    return .01f * (w[20] * (d[0] + mix * (d[2] - d[0])) + w[21] * (d[1] + mix * (d[3] - d[1])));
}
} // namespace mingju::regional::trace

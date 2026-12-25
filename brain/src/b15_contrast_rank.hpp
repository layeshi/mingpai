#pragma once
#include "b15_cs_contrast.hpp"
namespace mingju::regional::contrast {
#include "csContrast.inc"
inline bool enabled(const Balance &w) { return w[23] == 771; }
inline array<float, 8> estimate(Row x) {
    auto y = balance::utility<256>(x, csContrast);
    for (int i = 0; i < 112; i++)
        x[i] = -x[i];
    auto z = balance::utility<256>(x, csContrast);
    for (int k = 0; k < 8; k++)
        y[k] = .5f * (y[k] - z[k]);
    return y;
}
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    auto base = balanceAction(v, parent).action;
    vector<string> answer(arms.size(), base);
    if (!eligible(v))
        return answer;
    Set set(v, base);
    if (set.ids.empty())
        return answer;
    Context ctx(v);
    auto a = ctx.profile(v, set.list[set.original]);
    vector<float> best(arms.size(), 0.f);
    for (int id : set.ids) {
        auto &option = set.list[id];
        auto b = ctx.profile(v, option);
        auto x = ctx.encode(v, a, b);
        auto y = estimate(x);
        float hit = x[40], large = x[41];
        for (size_t j = 0; j < arms.size(); j++) {
            auto &w = arms[j];
            if (!w[1] || (w[1] == 2 && !v.packs.empty()) || (w[1] == 3 && v.packs.empty()) ||
                (w[1] == 4 && v.phase != "DISCARD") || (w[1] == 5 && v.phase != "DRAW") ||
                (w[12] && hit > .001f * w[12]) || (w[13] && !option.known) || v.left[0] < w[14])
                continue;
            float gain = y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] +
                                        w[6] * y[5] + w[7] * y[6] - w[8] * hit - w[9] * large - w[10] +
                                        w[11] * x[0] - w[15] * y[7]);
            if (gain > best[j]) {
                best[j] = gain;
                answer[j] = option.action;
            }
        }
    }
    return answer;
}
} // namespace mingju::regional::contrast

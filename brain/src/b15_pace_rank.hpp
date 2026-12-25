#pragma once
#include "b15_pace.hpp"
#include "b15_horizon.hpp"
namespace mingju::regional::pace {
#include "csPace.inc"
inline bool enabled(const Balance &w) { return w[23] == 661; }
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    if (!eligible(v))
        return vector<string>(arms.size(), balanceAction(v, horizon::parent).action);
    auto y = infer<8>(encode(v), csPace);
    float time = std::clamp((y[2] + y[3] - .96f) * .95f, -1.f, 1.f);
    float threat = std::clamp((y[5] - .13f) * 6.f, -.75f, 1.f);
    float phase = std::clamp((v.left[0] - 26) / 20.f, -1.f, 1.f);
    vector<Balance> adjusted;
    for (auto &w : arms) {
        Balance next = horizon::parent;
        float s = w[1] == 2 ? phase : time;
        if ((w[1] == 3 && v.actor == v.seat) || (w[1] == 4 && v.actor != v.seat) || !w[1]) {
            adjusted.push_back(next);
            continue;
        }
        for (int i = 2; i <= 8; i++)
            next[i] += int(std::round(w[i] * s + w[i + 7] * threat)) + w[i + 14];
        adjusted.push_back(next);
    }
    return targets::choosePlan(v, adjusted);
}
} // namespace mingju::regional::pace

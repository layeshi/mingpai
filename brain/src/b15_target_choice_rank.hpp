#pragma once
#include "b15_target_choice.hpp"
namespace mingju::regional::targets {
#include "csTargetChoice.inc"
inline bool learned(const Balance &w) { return w[23] >= 631 && w[23] <= 633; }
inline float estimateGain(const Row &x, const Balance &w, bool call) {
    auto &model = csTargetChoice[w[23] - 631 + 3 * call];
    array<float, 8> y{};
    for (int k = 0; k < 8; k++)
        y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
    return y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] + w[6] * y[6] -
                          w[7] * x[17] - w[8] * x[18] - w[9] + w[10] * x[0]);
}
inline vector<string> choosePlan(const View &v, const vector<Balance> &arms) {
    if (v.phase == "START" || v.fan.total || v.left[0] <= 0)
        return vector<string>(arms.size(), balanceAction(v, original).action);
    auto list = assess(v);
    if (list.empty())
        return vector<string>(arms.size(), b14(v).action);
    vector<string> selected(arms.size(), list.front().action);
    vector<float> best(arms.size(), 0);
    for (int id : choices(list)) {
        auto x = difference(v, list.front(), list[id]);
        bool call = x[224];
        x[224] = 1;
        for (size_t j = 0; j < arms.size(); j++) {
            auto &w = arms[j];
            if (!w[1] || (w[1] == 2 && call) || (w[1] == 3 && !call) || (w[11] && !list[id].known))
                continue;
            float gain = estimateGain(x, w, call);
            if (gain > best[j]) {
                selected[j] = list[id].action;
                best[j] = gain;
            }
        }
    }
    return selected;
}
} // namespace mingju::regional::targets

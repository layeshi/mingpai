#pragma once
#include "b15_duel.hpp"
namespace mingju::regional::duel {
#include "csDuel.inc"
inline bool enabled(const Balance &w) { return w[23] >= 671 && w[23] <= 673; }
inline vector<string> select(const View &v, const vector<Balance> &arms) {
    auto d = compare(v);
    vector<string> actions(arms.size(), d.parent);
    if (!d.valid)
        return actions;
    auto &x = d.x;
    bool call = x[224];
    x[224] = 1;
    float high = .5f * (x[73] + x[75] + x[81] - x[1] - x[3] - x[9]);
    float hit = x[88] - x[16], expensive = x[89] - x[17];
    for (size_t j = 0; j < arms.size(); j++) {
        auto &w = arms[j];
        if (!w[1] || (w[1] == 2 && call) || (w[1] == 3 && !call))
            continue;
        if ((w[11] && high < .001f * w[11]) || (w[12] && hit > .001f * w[12]))
            continue;
        auto &model = csDuel[w[23] - 671 + 3 * call];
        array<float, 8> y{};
        for (int k = 0; k < 8; k++)
            y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
        float delta =
            y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] + w[6] * y[5] +
                           w[7] * y[6] - w[8] * hit - w[9] * expensive - w[10] + w[13] * high);
        if (w[1] == 4 || delta > 0)
            actions[j] = d.b14move;
    }
    return actions;
}
} // namespace mingju::regional::duel

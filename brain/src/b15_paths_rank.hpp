#pragma once
#include "b15_paths.hpp"
namespace mingju::regional::paths {
#include "csPaths.inc"
inline bool enabled(const Balance &w) { return w[23] >= 761 && w[23] <= 763; }
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    auto q = options(v);
    vector<string> result(arms.size(), q.parent);
    vector<float> best(arms.size());
    for (int i = 0; i < 2; i++) {
        auto &alt = q.options[i];
        if (!alt.valid)
            continue;
        auto &x = alt.x;
        x[224] = 1;
        for (size_t j = 0; j < arms.size(); j++) {
            const auto &w = arms[j];
            if (!w[1] || (i == 0 && w[1] == 3) || (i == 1 && w[1] == 2) ||
                (v.actor == v.seat && w[1] == 5) || (v.actor != v.seat && w[1] == 4))
                continue;
            auto &model = csPaths[w[23] - 761 + 3 * i];
            array<float, 8> y{};
            for (int k = 0; k < 8; k++)
                y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
            float hit = x[88] - x[16], expensive = x[89] - x[17];
            if (w[12] && hit > .001f * w[12])
                continue;
            float gain =
                y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] + w[6] * y[5] +
                               w[7] * y[6] - w[8] * hit - w[9] * expensive - w[10 + i]);
            if (gain > best[j]) {
                best[j] = gain;
                result[j] = alt.move;
            }
        }
    }
    return result;
}
} // namespace mingju::regional::paths

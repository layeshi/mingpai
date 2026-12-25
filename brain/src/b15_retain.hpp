#pragma once
#include "../lab/continuation/profiles.hpp"
namespace mingju::regional::reach {
#include "csRetain.inc"
inline bool enabled(const Balance &w) { return w[23] == 797; }
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    string parent = actor::historical(v, 5);
    vector<string> out(arms.size(), parent);
    if (!eligible(v))
        return out;
    Decision q(v, parent);
    if (!q.changed())
        return out;
    auto x = profile(v, q);
    x[248] = 1;
    array<array<float, 8>, 2> estimate{};
    for (int j = 0; j < 2; j++)
        for (int i = 0; i < 8; i++)
            estimate[j][i] = std::inner_product(x.begin(), x.end(), csRetain[j][i], 0.f);
    for (size_t i = 0; i < arms.size(); i++) {
        auto &w = arms[i];
        if (!w[1] || (w[9] && q.risk > .001f * w[9]) || (w[10] && q.metric[q.other].family == 1))
            continue;
        auto utility = [&](const auto &a) {
            return a[0] + .01f * (w[2] * a[1] + w[3] * a[2] - w[4] * a[3] - w[5] * a[4] + w[6] * a[5] +
                                  w[7] * a[6] - w[8]);
        };
        float once = utility(estimate[0]), repeat = utility(estimate[1]);
        if (!std::isfinite(once) || !std::isfinite(repeat))
            throw std::logic_error("invalid route estimate");
        if ((w[1] == 1 && once > 0) || (w[1] == 2 && repeat > 0) ||
            (w[1] == 3 && std::min(once, repeat) > 0) || w[1] == 4)
            out[i] = v.legal[q.other];
    }
    return out;
}
} // namespace mingju::regional::reach

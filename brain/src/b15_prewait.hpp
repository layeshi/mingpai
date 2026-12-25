#pragma once
#include "../lab/arrival/two.hpp"
namespace mingju::regional::arrival::two {
#include "csPrewait.inc"
inline bool active(const Balance &w) { return w[23] == 799; }
inline vector<string> select(const View &v, const vector<Balance> &arms) {
    auto base = actor::historical(v, 5);
    vector<string> moves(arms.size(), base);
    Pair q(v, base);
    if (q.alt < 0)
        return moves;
    auto &x = q.features;
    x[248] = 1;
    array<float, 8> delta{};
    for (int i = 0; i < 8; i++)
        delta[i] = std::inner_product(x.begin(), x.end(), csPrewait[0][i], 0.f);
    for (size_t i = 0; i < arms.size(); i++) {
        auto &w = arms[i];
        if (!w[1] || (w[9] && x[184] - x[72] > .001f * w[9]))
            continue;
        float value = delta[0] + .01f * (w[2] * delta[1] + w[3] * delta[2] - w[4] * delta[3] -
                                         w[5] * delta[4] + w[6] * delta[5] + w[7] * delta[6] - w[8]);
        if (!std::isfinite(value))
            throw std::logic_error("invalid pre-wait estimate");
        if ((w[1] == 1 && value > 0) || (w[1] == 2 && x[230] > .01f * w[8]) ||
            (w[1] == 3 && value > 0 && x[230] > 0))
            moves[i] = v.legal.at(q.alt);
    }
    return moves;
}
} // namespace mingju::regional::arrival::two

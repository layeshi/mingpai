#pragma once
#include "b15_commit.hpp"
namespace mingju::regional::commit {
#include "csCommit.inc"
inline bool enabled(const Balance &w) { return w[23] >= 695 && w[23] <= 697; }
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    auto base = balanceAction(v, parent).action;
    vector<string> result(arms.size(), base);
    auto move = alternative(v, base);
    if (move == base)
        return result;
    auto x = encode(v, base, move);
    bool call = x[224];
    x[224] = 1;
    float hit = x[88] - x[16], expensive = x[89] - x[17];
    for (size_t j = 0; j < arms.size(); j++) {
        auto &w = arms[j];
        if (!w[1] || (call && w[1] == 2) || (!call && w[1] == 3) || (w[11] && hit > .001f * w[11]) ||
            x[153] * 14 + .01f < w[12])
            continue;
        auto &model = csCommit[w[23] - 695 + 3 * call];
        array<float, 8> y{};
        for (int k = 0; k < 8; k++)
            y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
        float gain = y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] +
                                    w[6] * y[5] + w[7] * y[6] - w[8] * hit - w[9] * expensive - w[10]);
        if (gain > 0)
            result[j] = move;
    }
    return result;
}
} // namespace mingju::regional::commit

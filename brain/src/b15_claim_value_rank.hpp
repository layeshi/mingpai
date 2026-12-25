#pragma once
#include "b15_claim_value.hpp"
namespace mingju::regional::claimvalue {
#include "csClaimValue.inc"
inline bool enabled(const Balance &w) { return w[23] >= 651 && w[23] <= 653; }
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    auto base = balanceAction(v, horizon::parent).action;
    vector<string> actions(arms.size(), base);
    if (!eligible(v))
        return actions;
    auto a = evaluate(v, base);
    bool pung = a.take == "PENG";
    a.x[224] = 1;
    for (size_t i = 0; i < arms.size(); i++) {
        auto &w = arms[i];
        if (!w[1] || (pung && w[1] == 2) || (!pung && w[1] == 3) || (w[1] == 4 && base == "PASS") ||
            (w[1] == 5 && base != "PASS"))
            continue;
        auto &model = csClaimValue[w[23] - 651 + 3 * pung];
        array<float, 8> y{};
        for (int k = 0; k < 8; k++)
            y[k] = std::inner_product(a.x.begin(), a.x.end(), model[k], 0.f);
        float u = y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] + w[6] * y[5] +
                                 w[7] * y[6] - w[8] * a.x[192] - w[9] * a.x[193] + w[pung ? 12 : 11]);
        if (std::abs(u) > .01f * w[10])
            actions[i] = u > 0 ? a.take : "PASS";
    }
    return actions;
}
} // namespace mingju::regional::claimvalue

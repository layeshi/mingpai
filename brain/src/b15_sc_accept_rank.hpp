#pragma once
#include "b15_sc_accept.hpp"
#include "b15_dual.hpp"
namespace mingju::regional::balance::offerwin {
#include "scAccept.inc"
#include "scRetain.inc"
inline bool nonlinear(const Balance &w) { return w[5] >= 5401 && w[5] <= 5403; }
inline bool enabled(const Balance &w) { return nonlinear(w) || (w[5] >= 5301 && w[5] <= 5303); }
inline vector<string> select(const View &v, const vector<Balance> &arms) {
    vector<Balance> parents;
    for (auto &w : arms) {
        auto base = closingBase();
        base[21] = w[21];
        base[17] = w[17];
        base[18] = w[18];
        if (nonlinear(w)) {
            base[8] = w[22];
            base[9] = w[23];
            base[14] = w[19];
            base[20] = w[20];
        }
        parents.push_back(base);
    }
    auto moves = balanceMoves(v, parents);
    if (!offered(v))
        return moves;
    auto x = encode(v);
    bool high = x[224];
    array<float, 8> forecast{};
    if (std::any_of(arms.begin(), arms.end(), nonlinear)) {
        auto z = utility<256>(x, scRetain);
        for (int k = 0; k < 6; k++)
            z[k] = 1.f / (1.f + std::exp(-z[k]));
        forecast = {2 * v.fan.total * z[6], z[0] - 1, z[1] - high, z[2], 3 * z[7], z[3], z[4], z[5]};
    }
    x[224] = 1;
    for (size_t j = 0; j < arms.size(); j++) {
        auto &w = arms[j];
        if (!w[6] || (w[6] == 2 && high) || (w[6] == 3 && !high) || moves[j] == "PENG")
            continue;
        auto &model = scAccept[w[5] % 100 - 1 + 3 * high];
        array<float, 8> y{};
        for (int k = 0; k < 8; k++)
            y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
        if (nonlinear(w)) {
            for (int k = 0; k < 5; k++)
                y[k] += .01f * w[13] * (forecast[k] - y[k]);
            if (v.previousLiability > 0)
                y[3] = 0;
        }
        float u = y[0] + .01f * (w[7] * std::clamp(y[1], -1.f, 0.f) +
                                 w[8] * std::clamp(y[2], high ? -1.f : 0.f, high ? 0.f : 1.f) -
                                 w[9] * std::clamp(y[3], 0.f, 1.f) - w[10] * std::max(y[4], 0.f) -
                                 w[11] * v.fan.total);
        if (nonlinear(w)) {
            u -= .01f * (w[14] * high * v.fan.total + w[15] * forecast[5] +
                         w[16] * (v.previousLiability == 0));
        }
        if (w[6] == 4 || (w[6] == 5 && u < 0))
            moves[j] = "HU";
        else if (w[6] != 5 && std::abs(u) > .01f * w[12])
            moves[j] = u > 0 ? "PASS" : "HU";
    }
    return moves;
}
} // namespace mingju::regional::balance::offerwin

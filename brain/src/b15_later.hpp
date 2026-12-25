#pragma once
#include "../lab/continue_win/input.hpp"
namespace mingju::regional::later {
#include "csContinueWin.inc"
inline bool enabled(const Balance &w) { return w[23] == 807; }
inline double improvement(const Input &x) {
    const auto &m = csContinueWin[x[224] != 0];
    auto value = [&](int j) {
        double y = m[j][288];
        for (int i = 0; i < 288; i++)
            y += double(m[j][i]) * x[i];
        return y;
    };
    return 1.05 * value(0) + .30 * value(8);
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto base = balanceAction(v, fixed).action;
    vector<string> result(arms.size(), base);
    if ((base != "HU" && base != "PASS") || !accept::offered(v))
        return result;
    auto change = improvement(encode(v));
    if (!std::isfinite(change))
        throw std::logic_error("nonfinite pass estimate");
    for (size_t i = 0; i < arms.size(); i++)
        if (arms[i][1])
            result[i] = change > 0 ? "PASS" : "HU";
    return result;
}
} // namespace mingju::regional::later

#pragma once
#include "../lab/switching/switch.hpp"
namespace mingju::regional::switching {
#include "csSwitching.inc"
inline bool enabled(const Balance &w) { return w[23] == 811; }
inline double margin(const Input &x) {
    auto &m = csSwitching[0];
    auto score = [&](int j) {
        double s = m[j][512];
        for (int i = 0; i < 512; i++)
            s += double(m[j][i]) * x[i];
        return s;
    };
    return .3 * score(0) + 1.05 * score(1);
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto attack = policy(v, false);
    vector<string> result(arms.size(), attack);
    if (v.legal.size() == 1)
        return result;
    auto defend = policy(v, true);
    if (attack == defend)
        return result;
    double q = v.phase == "START" ? 0 : margin(encode(v, {attack, defend}));
    if (!std::isfinite(q))
        throw std::logic_error("invalid switch value");
    for (size_t i = 0; i < arms.size(); i++)
        if (arms[i][1] == 1 || (arms[i][1] == 2 && q > 0))
            result[i] = defend;
    return result;
}
} // namespace mingju::regional::switching

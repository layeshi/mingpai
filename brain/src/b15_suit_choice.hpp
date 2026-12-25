#pragma once
#include "../lab/suit_choice/choice.hpp"
namespace mingju::regional::suit_choice {
#include "csSuitChoice.inc"
inline bool enabled(const Balance &w) { return w[23] == 808; }
using Values = array<array<double, 12>, 2>;
inline Values estimate(const Input &x) {
    Values z{};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 12; j++) {
            auto &row = csSuitChoice[i][j];
            z[i][j] = row[288];
            for (int k = 0; k < 288; k++)
                z[i][j] += double(x[k]) * row[k];
            if (!std::isfinite(z[i][j]))
                throw std::logic_error("suit decision");
        }
    return z;
}
inline double advantage(const array<double, 12> &y, int spec) {
    double score = .3 * y[0] + 1.05 * y[1];
    if (spec == 0)
        return score;
    if (spec == 1)
        return score + 1.5 * y[2] + 4 * y[3] - 6 * y[4] - .6 * y[5] + 1.5 * y[7];
    if (spec == 2)
        return score + 3 * y[2] + 5 * y[3] - 9 * y[4] - y[5] + 2 * y[7] - .05;
    throw std::logic_error("suit preference");
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto original = balanceAction(v, later::fixed).action;
    vector<string> out(arms.size(), original);
    Choice choice(v, original);
    if (!choice.mode)
        return out;
    auto z = estimate(encode(v, original, choice));
    for (size_t i = 0; i < arms.size(); i++) {
        auto &w = arms[i];
        if (!w[1])
            continue;
        double once = advantage(z[0], w[2]), repeated = advantage(z[1], w[2]);
        if ((w[1] == 1 && once > 0) || (w[1] == 2 && repeated > 0) ||
            (w[1] == 3 && std::min(once, repeated) > 0))
            out[i] = choice.alt;
    }
    return out;
}
} // namespace mingju::regional::suit_choice

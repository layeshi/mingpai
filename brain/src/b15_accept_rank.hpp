#pragma once
#include "b15_accept.hpp"
namespace mingju::regional::accept {
#include "csAccept.inc"
inline bool enabled(const Balance &w) { return w[23] >= 571 && w[23] <= 573; }
inline vector<string> select(const View &v, const vector<Balance> &arms) {
    if (!offered(v))
        return vector<string>(arms.size(), balanceAction(v, balance::pursuit::regular).action);
    auto x = encode(v);
    bool big = v.fan.total >= 6;
    x[224] = 1;
    vector<string> moves;
    for (auto &w : arms) {
        if (!w[1] || (w[1] == 2 && big) || (w[1] == 3 && !big)) {
            moves.push_back("HU");
            continue;
        }
        auto &model = csAccept[w[23] - 571 + 3 * big];
        array<float, 8> y{};
        for (int k = 0; k < 8; k++)
            y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
        float delta = y[0] + .01f * (w[2] * std::clamp(y[1], -1.f, 0.f) +
                                     w[3] * std::clamp(y[2], big ? -1.f : 0.f, big ? 0.f : 1.f) -
                                     w[4] * std::clamp(y[3], 0.f, 1.f) -
                                     w[5] * std::clamp(y[4], 0.f, 6.f) - w[6] * v.fan.total);
        moves.push_back(delta > 0 ? "PASS" : "HU");
    }
    return moves;
}
} // namespace mingju::regional::accept

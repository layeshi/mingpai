#pragma once
#include "b15_accept_rank.hpp"
#include "b15_live_wait.hpp"
namespace mingju::regional::livewait {
#include "csLiveWait.inc"
inline bool enabled(const Balance &w) { return w[23] >= 581 && w[23] <= 583; }
inline vector<string> select(const View &v, const vector<Balance> &arms) {
    if (accept::offered(v)) {
        vector<Balance> pass;
        for (auto &w : arms) {
            Balance z{6, w[7], 0, 0, 0, 0, 12};
            z[23] = 572;
            pass.push_back(z);
        }
        return accept::select(v, pass);
    }
    auto base = balanceAction(v, balance::pursuit::regular).action;
    vector<string> result(arms.size(), base);
    auto list = options(v);
    if (!prepare(v, base, list))
        return result;
    vector<float> best(arms.size(), 0);
    for (size_t i = 1; i < list.size(); i++) {
        auto x = difference(list.front(), list[i]);
        bool high = x[224];
        x[224] = 1;
        for (size_t j = 0; j < arms.size(); j++) {
            auto &w = arms[j];
            if (!w[1] || (w[1] == 2 && high) || (w[1] == 3 && !high))
                continue;
            auto &model = csLiveWait[w[23] - 581 + 3 * high];
            array<float, 8> y{};
            for (int k = 0; k < 8; k++)
                y[k] = std::inner_product(x.begin(), x.end(), model[k], 0.f);
            float gain = y[0] + .01f * (w[2] * y[1] + w[3] * y[2] - w[4] * y[3] - w[5] * y[4] - w[6] -
                                        w[8] * x[225]);
            if (gain > best[j]) {
                best[j] = gain;
                result[j] = "PLAY " + code(list[i].t);
            }
        }
    }
    return result;
}
} // namespace mingju::regional::livewait

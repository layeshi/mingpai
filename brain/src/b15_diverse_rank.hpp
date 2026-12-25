#pragma once
#include "b15_diverse.hpp"
namespace mingju::regional::balance::diverse {
#include "csDiverseDual.inc"
inline bool enabled(const Balance &w) { return w[23] == 561; }
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    auto list = nominations(v);
    if (list.empty())
        return vector<string>(arms.size(), b14(v).action);
    if (list.size() == 1)
        return vector<string>(arms.size(), list.front().action);
    vector<float> best(arms.size(), -1.e9f);
    vector<string> moves(arms.size());
    for (auto &o : list) {
        auto y = utility<256>(o.x, csDiverseDual);
        auto [net, win, high, loss, cost, self, large, other] = y;
        for (size_t i = 0; i < arms.size(); i++) {
            auto &w = arms[i];
            if (!o.known && !w[19])
                continue;
            float score = net + .01f * (w[2] * win + w[3] * high - w[4] * loss - w[5] * cost +
                                        w[6] * self + w[7] * large - w[8] * other);
            float value = o.value + .01f * (w[1] * (score - o.value) - w[11] * o.x[4] - w[12] * o.x[5] -
                                            (o.known ? 0 : w[18]));
            if (value > best[i]) {
                best[i] = value;
                moves[i] = o.action;
            }
        }
    }
    return moves;
}
} // namespace mingju::regional::balance::diverse

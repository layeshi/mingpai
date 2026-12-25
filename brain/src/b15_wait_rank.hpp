#pragma once
#include "b15_opportunity.hpp"
namespace mingju::regional::waits {
#include "csWaits.inc"
inline bool enabled(const Balance &w) { return w[23] >= 511 && w[23] <= 516; }
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    auto list = ex::options(v);
    if (list.empty())
        return vector<string>(arms.size(), b14(v).action);
    auto ids = supported(list);
    auto n = ids.size();
    if (std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[19] != 0; })) {
        int second = -1;
        for (int i = 0; i < int(list.size()); i++)
            if (list[i].action != list[ids.front()].action &&
                (second < 0 || teacher(list[i]) > teacher(list[second])))
                second = i;
        if (second >= 0 && teacher(list[second]) > teacher(list[ids.front()]) - .48f &&
            std::find(ids.begin(), ids.end(), second) == ids.end())
            ids.push_back(second);
    }
    if (ids.size() == 1)
        return vector<string>(arms.size(), list[ids.front()].action);
    vector<string> moves(arms.size());
    vector<float> best(arms.size(), -1.e9f);
    plans::Supply pool(v);
    for (size_t j = 0; j < ids.size(); j++) {
        auto &o = list[ids[j]];
        auto x = describe(v, o, pool);
        auto prior = teacher(o);
        for (size_t i = 0; i < arms.size(); i++) {
            auto &w = arms[i];
            if (j >= n && !w[19])
                continue;
            float score = std::inner_product(x.begin(), x.end(), csWaits[w[23] - 511], 0.f);
            float value =
                prior + .01f * (w[1] * (score - prior) + w[2] * x[1] + w[3] * x[2] - w[4] * x[3] -
                                w[5] * x[4] - w[11] * o.x[4] - w[12] * o.x[5] - (j >= n ? w[18] : 0));
            if (value > best[i]) {
                best[i] = value;
                moves[i] = o.action;
            }
        }
    }
    return moves;
}
} // namespace mingju::regional::waits

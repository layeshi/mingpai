#pragma once
#include "b15_flush.hpp"
#include "b15_horizon_rank.hpp"
namespace mingju::regional::flush {
struct Candidate {
    string action;
    HandInput shape;
    horizon::Prediction value;
    Candidate(const View &v, const plans::Supply &pool, const string &op) : action(op) {
        int t = parse(op.substr(5));
        auto h = v.hand;
        --h[t];
        shape = handInput(v, h, v.packs);
        value = horizon::evaluate(v, pool, t);
    }
    float win() const { return value.ron + value.bigRon + value.draw + value.bigDraw; }
    float big() const { return value.bigRon + value.bigDraw; }
    float score() const {
        return value.net + win() + 2 * big() - 3 * value.risk - 5 * value.bigRisk + .25f * shape[5];
    }
};
inline vector<string> flexible(const View &v, const vector<Balance> &arms) {
    auto base = balanceAction(v, horizon::parent).action;
    vector<string> result(arms.size(), base);
    if (v.actor != v.seat || v.fan.total || base.find("PLAY ") != 0)
        return result;
    Route route(v);
    if (route.suit < 0 || route.cards < 7 || !route.off || parse(base.substr(5)) / 9 != route.suit)
        return result;
    auto path = distance(v, route.suit);
    if (path.need > 7 || v.left[0] < path.need * 3)
        return result;
    plans::Supply pool(v);
    Candidate original(v, pool, base);
    if (original.shape[37])
        return result;
    vector<float> best(arms.size(), -1.e9f);
    for (auto &op : v.legal) {
        if (op.find("PLAY ") != 0 || parse(op.substr(5)) / 9 == route.suit)
            continue;
        Candidate next(v, pool, op);
        for (size_t i = 0; i < arms.size(); i++) {
            auto &w = arms[i];
            if (!w[1] || route.cards < w[1] || route.pairs > w[2] || v.left[0] < path.need * w[3])
                continue;
            if (next.shape[34] > original.shape[34] + .001f ||
                next.shape[4] > original.shape[4] + .001f)
                continue;
            if (next.shape[5] * 100 + .001f < original.shape[5] * w[4])
                continue;
            if (next.value.risk > original.value.risk + .001f * w[5] || next.value.risk > .001f * w[6])
                continue;
            if (next.win() < original.win() - .001f * w[7] ||
                next.big() < original.big() + .001f * w[8])
                continue;
            if (next.score() < original.score() - .01f * w[9] || next.score() <= best[i])
                continue;
            best[i] = next.score();
            result[i] = op;
        }
    }
    return result;
}
} // namespace mingju::regional::flush

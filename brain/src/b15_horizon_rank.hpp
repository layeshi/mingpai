#pragma once
#include "b15_horizon.hpp"
namespace mingju::regional::horizon {
#include "csHorizon.inc"
inline bool enabled(const Balance &w) { return w[23] == 641; }
struct Prediction {
    float ron, bigRon, draw, bigDraw, pay, other, cost, net;
    float risk, bigRisk, claim;
    float value(const Balance &w) const {
        float edge = ron + 6 * bigRon + 3 * draw + 18 * bigDraw - cost;
        float joint = edge + .01f * w[6] * (net - edge);
        float hit = std::clamp(risk, 0.f, 1.f);
        float loss = hit + (1 - hit) * pay;
        float expense = hit + 5 * bigRisk;
        float gain = joint + .01f * (w[2] * (ron + bigRon + draw + bigDraw) +
                                     w[3] * (bigRon + bigDraw) + w[7] * draw + w[8] * bigDraw);
        return (1 - hit) * gain - expense - .01f * (w[4] * loss + w[5] * expense + w[9] * claim);
    }
};
inline Prediction evaluate(const View &v, const plans::Supply &pool, int t) {
    auto h = v.hand;
    --h[t];
    auto x = encode(v, h, v.packs, pool);
    auto z = balance::utility<256>(x, csHorizon);
    for (int i = 0; i < 6; i++)
        z[i] = 1.f / (1.f + std::exp(-z[i]));
    auto r = balance::jointPrediction(v, "PLAY " + code(t));
    return {z[0],     z[1], z[2], z[3],       z[4], z[5], std::max(0.f, 6 * z[6]),
            6 * z[7], r[0], r[1], r[3] + r[4]};
}
inline vector<string> rank(const View &v, const vector<Balance> &arms) {
    auto base = balanceAction(v, parent).action;
    vector<string> moves(arms.size(), base);
    if (base.find("PLAY ") != 0 || v.actor != v.seat || v.legal.size() < 2)
        return moves;
    plans::Supply pool(v);
    auto current = evaluate(v, pool, parse(base.substr(5)));
    vector<float> best(arms.size(), 0);
    for (auto &a : v.legal) {
        if (a == base || a.find("PLAY ") != 0)
            continue;
        auto next = evaluate(v, pool, parse(a.substr(5)));
        for (size_t i = 0; i < arms.size(); i++) {
            auto &w = arms[i];
            if (!w[1] || (w[1] == 2 && v.phase == "DISCARD") || (w[1] == 3 && v.phase != "DISCARD"))
                continue;
            float change = next.value(w) - current.value(w) - .01f * w[10];
            if (w[11] && next.bigRon + next.bigDraw < current.bigRon + current.bigDraw + .001f * w[11])
                continue;
            if (w[12] && next.risk > current.risk + w[12] * .001f)
                continue;
            if (change > best[i]) {
                best[i] = change;
                moves[i] = a;
            }
        }
    }
    return moves;
}
} // namespace mingju::regional::horizon

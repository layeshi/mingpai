#pragma once
#include "../lab/arrival/input.hpp"
#include "../lab/actor/pool.hpp"
#include "b15_waits.hpp"
namespace mingju::regional::arrival {
#include "csArrival.inc"
inline bool enabled(const Balance &w) { return w[23] == 798; }
inline array<float, 8> predict(const Input &x) {
    auto z = balance::utility<224>(x, csArrival);
    float pivot = std::max(0.f, *std::max_element(z.begin(), z.end()));
    float sum = std::exp(-pivot);
    for (auto &q : z) {
        q = std::exp(q - pivot);
        sum += q;
    }
    for (auto &q : z)
        q /= sum;
    return z;
}
struct Choice {
    int tile;
    waits::Mask mask;
    float win = 0, high = 0, self = 0, bigSelf = 0, risk = 0, large = 0, late = 0;
    void evaluate(const Inputs &input) {
        auto hazard = balance::jointPrediction(input.v, "PLAY " + code(tile));
        risk = hazard[0];
        large = hazard[1];
        // Convert each tile's first-arrival probabilities to hazards conditional on
        // missing it in the preceding windows. Competing tiles share the window.
        float events[3][4]{};
        for (auto m = mask.win; m; m &= m - 1) {
            int t = __builtin_ctz(m);
            bool big = mask.high & (1u << t);
            auto z = predict(input.encode(t, tile, hazard));
            float left = 1;
            for (int i = 0; i < 3; i++) {
                float p = z[2 * i] + z[2 * i + 1];
                if (p > 0) {
                    float q = std::clamp(p / std::max(left, 1.e-7f), 0.f, .999999f);
                    float factor = -std::log1p(-q) / p;
                    events[i][2 * big] += factor * z[2 * i];
                    events[i][2 * big + 1] += factor * z[2 * i + 1];
                }
                left -= p;
            }
        }
        float survive = 1;
        for (int i = 0; i < 3; i++) {
            auto &r = events[i];
            float rate = r[0] + r[1] + r[2] + r[3];
            if (!rate)
                continue;
            float mass = survive * (-std::expm1(-rate));
            win += mass;
            if (i == 2)
                late = mass;
            high += mass * (r[2] + r[3]) / rate;
            self += mass * (r[0] + r[2]) / rate;
            bigSelf += mass * r[2] / rate;
            survive -= mass;
        }
        if (!std::isfinite(win) || win > 1.00001f || bigSelf > high + 1.e-5f)
            throw std::logic_error("arrival probability");
    }
    float score(const Balance &w) const {
        float net = win + 5 * high + 2 * self + 10 * bigSelf - risk - 5 * large;
        return net + .01f * (w[2] * win + w[3] * high - w[4] * risk - w[5] * (risk + 5 * large) +
                             w[6] * self + w[7] * bigSelf - w[9] * late);
    }
};
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto original = actor::historical(v, 5);
    vector<string> result(arms.size(), original);
    if (original.find("PLAY ") != 0 || v.left[0] <= 0 || v.fan.total > 0 || v.legal.size() < 2)
        return result;
    unsigned live = 0;
    for (int t = 0; t < 27; t++)
        if (v.hand[t] + v.visible[t] < 4)
            live |= 1u << t;
    waits::State state(v.hand, v.packs);
    vector<Choice> choices;
    bool big = false;
    int discard = parse(original.substr(5)), idx = -1;
    for (auto &op : v.legal)
        if (op.find("PLAY ") == 0) {
            int t = parse(op.substr(5));
            state.change(t, -1);
            auto m = state.masks();
            state.change(t, 1);
            m.win &= live;
            m.high &= live;
            if (!m.win)
                continue;
            if (t == discard)
                idx = choices.size();
            choices.push_back({t, m});
            big |= m.high != 0;
        }
    if (idx < 0 || choices.size() < 2)
        return result;
    std::swap(choices.front(), choices[idx]);
    Inputs input(v);
    for (auto &c : choices)
        c.evaluate(input);
    auto &base = choices.front();
    for (size_t j = 0; j < arms.size(); j++) {
        auto &w = arms[j];
        if (!w[1] || (w[1] == 2 && !big) || (w[1] == 3 && big))
            continue;
        float best = base.score(w) + .01f * w[8];
        for (auto &c : choices) {
            if (w[10] && c.risk - base.risk > .001f * w[10])
                continue;
            if (c.score(w) > best) {
                result[j] = "PLAY " + code(c.tile);
                best = c.score(w);
            }
        }
    }
    return result;
}
} // namespace mingju::regional::arrival

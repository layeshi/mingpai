#pragma once
#include "../lab/table_model/position.hpp"
namespace mingju::regional::tablemodel::position {
#include "csPosition.inc"
using Delta = array<float, 8>;
inline bool enabled(const Balance &w) { return w[23] == 802; }
inline Delta estimate(const actor::Features &x, const Context &c, int model) {
    array<float, 256> u{};
    std::copy(x.begin(), x.end(), u.begin());
    std::copy(c.begin(), c.end(), u.begin() + 224);
    u[248] = 1;
    Delta d{};
    for (int k = 0; k < 8; k++)
        d[k] = std::inner_product(u.begin(), u.end(), csPosition[model][k], 0.f);
    return d;
}
struct Effect {
    array<Delta, 2> weighted{}, centered{};
    Effect() = default;
    Effect(const View &v, int t, const actor::Features &x, const Observation &obs,
           const Estimates &prediction) {
        if (t % 3 == 1 || v.hand[t] > 2)
            return;
        auto contexts = context(v, obs, prediction, t);
        // A base rival with three copies chooses a replacement instead. Separate that
        // event from an ordinary call, and allow wins to take priority.
        array<float, 3> probability{};
        float total = 0;
        for (int i = 0; i < 3; i++) {
            auto old = balance::threat(v, (v.seat + 1 + i) % 4, t);
            float call = std::max(0.f, prediction[i][t][6] * (1 - prediction[i][t][1]) - old[3]);
            float p = .5f * (call + old[4]);
            for (int j = 0; j < 3; j++)
                if (i != j)
                    p *= 1 - prediction[j][t][1];
            probability[i] = p;
            total += p;
        }
        float scale = 1.f / std::max(1.f, total);
        for (int i = 0; i < 3; i++) {
            float p = scale * probability[i];
            for (int j = 0; j < 2; j++) {
                auto d = estimate(x, contexts[i], j);
                for (int k = 0; k < 8; k++) {
                    weighted[j][k] += p * d[k];
                    centered[j][k] += (p - scale * total / 3) * d[k];
                }
            }
        }
    }
    float adjust(const Balance &w) const {
        if (!w[10])
            return 0;
        auto &d = (w[12] ? centered : weighted)[w[11] != 0];
        float q = d[0] + .01f * (w[2] * d[1] + w[3] * d[2] - w[4] * d[3] - w[5] * d[4] + w[6] * d[5] +
                                 w[7] * d[6]);
        return .01f * w[10] * std::clamp(q, -.5f, .5f);
    }
};
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto original = actor::historical(v, 5);
    vector<string> result(arms.size(), original);
    if (v.legal.size() < 2)
        return result;
    auto rows = actor::Observation(v).choices();
    vector<Effect> effects(v.legal.size());
    if (v.actor == v.seat && v.left[0] > 0 && v.fan.total <= 0 &&
        (v.phase == "DRAW" || v.phase == "DISCARD")) {
        auto x = encode(v);
        auto y = inferTable(x);
        for (size_t i = 0; i < rows.size(); i++)
            if (v.legal[i].find("PLAY ") == 0)
                effects[i] = Effect(v, parse(v.legal[i].substr(5)), rows[i], x, y);
    }
    vector<float> best(arms.size(), -1.e30f);
    for (size_t i = 0; i < rows.size(); i++) {
        auto base = transition::estimate(rows[i], 794);
        float prior = actor::forward(rows[i], 785)[0];
        for (size_t j = 0; j < arms.size(); j++) {
            auto &w = arms[j];
            if (!w[1])
                continue;
            float score =
                transition::score(base, w, prior, v.legal[i] == original) + effects[i].adjust(w);
            if (!std::isfinite(score))
                throw std::logic_error("invalid turn value");
            if (score > best[j]) {
                best[j] = score;
                result[j] = v.legal[i];
            }
        }
    }
    return result;
}
} // namespace mingju::regional::tablemodel::position

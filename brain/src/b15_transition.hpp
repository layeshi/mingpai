#pragma once
#include "b15_actor.hpp"
#include <optional>
#include "../lab/actor/pool.hpp"

namespace mingju::regional::transition {
#include "csTransition.inc"
#include "csReleaseRaw.inc"
#include "csRelease.inc"
#include "csFutureOne.inc"
#include "csFutureFour.inc"
#include "csBellmanOne.inc"
#include "csBellmanFour.inc"
using Events = array<float, 8>;
inline bool enabled(const Balance &w) {
    return (w[23] >= 794 && w[23] <= 796) || w[23] == 804 || w[23] == 805 ||
           w[23] == 809 || w[23] == 810;
}
inline int index(int version) {
    if (version >= 794 && version <= 796)
        return version - 794;
    if (version == 804 || version == 805)
        return 3 + version - 804;
    if (version == 809 || version == 810)
        return 5 + version - 809;
    throw std::logic_error("invalid transition model");
}
inline Events estimate(const actor::Features &x, int version) {
    static constexpr array<decltype(&csTransition), 7> networks{
        &csTransition, &csReleaseRaw, &csRelease, &csFutureOne, &csFutureFour,
        &csBellmanOne, &csBellmanFour};
    const auto &network = *networks.at(index(version));
    auto z = balance::utility<224>(x, network);
    float top = std::max(0.f, *std::max_element(z.begin(), z.end()));
    float total = std::exp(-top);
    for (float &q : z) {
        q = std::exp(q - top);
        total += q;
    }
    for (float &q : z)
        q /= total;
    return z;
}
inline float score(const Events &p, const Balance &w, float prior, bool keep) {
    auto [ron, bigRon, self, bigSelf, loss, bigLoss, paid, bigPaid] = p;
    float net = ron + 6 * bigRon + 3 * self + 18 * bigSelf - loss - 6 * bigLoss - paid - 6 * bigPaid;
    float win = ron + bigRon + self + bigSelf;
    return net + .01f * (w[2] * win + w[3] * (bigRon + bigSelf) - w[4] * (loss + bigLoss) -
                         w[5] * (loss + 6 * bigLoss) + w[6] * (self + bigSelf) + w[7] * bigSelf +
                         w[8] * prior + w[9] * keep);
}
inline vector<string> moves(const View &v, const vector<Balance> &weights) {
    if (v.legal.size() == 1)
        return vector<string>(weights.size(), v.legal.front());
    auto original = balanceAction(v, actor::routes).action;
    vector<string> result(weights.size(), original);
    const bool passed = original == "PASS" && v.phase == "PLAY" && v.actor != v.seat;
    if (!passed &&
        std::all_of(weights.begin(), weights.end(), [](auto &w) { return w[1] == 0 || w[1] >= 4; }))
        return result;
    auto x = actor::Observation(v).choices();
    // The new policy backs up the action selected by the fixed 794 policy.
    // Its own bonus for following 762 remains internal to that earlier decision.
    string anchor;
    if (std::any_of(weights.begin(), weights.end(), [](auto &w) { return w[23] >= 809; })) {
        constexpr Balance previous{6, 1, 100, 280, 400, 40, 0, 100, 4, 10, 0, 0,
                                   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 794};
        float top = -1.e30f;
        for (size_t i = 0; i < x.size(); i++) {
            auto q = score(estimate(x[i], 794), previous, actor::forward(x[i], 785)[0],
                           v.legal[i] == original);
            if (q > top) {
                top = q;
                anchor = v.legal[i];
            }
        }
        for (size_t j = 0; j < weights.size(); j++)
            if (weights[j][23] >= 809)
                result[j] = anchor;
    }
    vector<float> best(weights.size(), -1.e30f);
    for (size_t i = 0; i < x.size(); i++) {
        array<std::optional<Events>, 7> cache{};
        auto prior = actor::forward(x[i], 785)[0];
        for (size_t j = 0; j < weights.size(); j++) {
            auto &w = weights[j];
            // Opening SHOW is paid immediately and is outside the continuation targets.
            if (w[23] >= 804 && v.phase == "START")
                continue;
            if (!w[1] || (w[1] == 2 && v.actor != v.seat) || (w[1] == 3 && v.actor == v.seat))
                continue;
            if (w[1] >= 4) {
                if (!passed)
                    continue;
                if (v.legal[i] != original) {
                    bool chow = v.legal[i].find("CHI ") == 0 && w[1] != 5;
                    bool pung = v.legal[i] == "PENG" && w[1] != 6;
                    if (!chow && !pung)
                        continue;
                }
            }
            auto &p = cache.at(index(w[23]));
            if (!p)
                p = estimate(x[i], w[23]);
            float q = score(*p, w, prior, v.legal[i] == (w[23] >= 809 ? anchor : original));
            if (!std::isfinite(q))
                throw std::logic_error("nonfinite action value");
            if (q > best[j] || (w[1] >= 4 && q == best[j] && v.legal[i] == original)) {
                best[j] = q;
                result[j] = v.legal[i];
            }
        }
    }
    return result;
}
} // namespace mingju::regional::transition

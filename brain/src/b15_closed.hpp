#pragma once
#include "b15_target_choice.hpp"
namespace mingju::regional::closed {
// Estimate how much of an unopened hand is lost by this discard or first call.
// Public tiles are counted only once when a call takes the previous discard.
inline bool enabled(const Balance &w) { return w[23] == 741; }
struct Opening {
    float terms[10]{};
    explicit Opening(const View &v, const targets::Move &m) {
        int suit[3]{}, pairs = 0;
        for (int t = 0; t < 27; t++) {
            suit[t / 9] += v.hand[t];
            pairs += v.hand[t] >= 2;
        }
        int dominant = std::max_element(suit, suit + 3) - suit;
        float weight = std::clamp((suit[dominant] - 5) / 3.f, 0.f, 1.f);
        auto op = m.action;
        int t = m.discard;
        bool chi = op.find("CHI ") == 0, pung = op == "PENG";
        auto h = v.hand;
        if (chi || pung) {
            auto next = balance::width::postClaim(v, op);
            h = next.hand;
            bool same = v.tile / 9 == dominant;
            terms[5] = chi;
            terms[6] = chi * std::clamp((pairs - 1) / 3.f, 0.f, 1.f);
            terms[7] = (same ? -1 : 1) * weight;
            terms[8] = pung;
            terms[9] = pung && v.tile % 3 == 1;
        } else if (op.find("PLAY ") != 0)
            return;
        if (t < 0 || !h[t])
            return;
        float near = 0;
        for (int k : {-2, -1, 1, 2})
            if (t + k >= 0 && (t + k) / 9 == t / 9)
                near += h[t + k] * (3 - std::abs(k));
        float live = (4 - v.visible[t] - v.hand[t]) * .5f;
        terms[0] = h[t] == 2;
        terms[1] = terms[0] * live;
        terms[2] = (t / 9 == dominant) * weight;
        terms[3] = (t / 9 == dominant) * weight * (near == 0);
        terms[4] = t % 3 == 1 && h[t] == 1;
    }
    float cost(const Balance &w) const {
        float value = 0;
        for (int k = 0; k < 10; k++)
            value += terms[k] * w[9 + k];
        return value;
    }
};
} // namespace mingju::regional::closed

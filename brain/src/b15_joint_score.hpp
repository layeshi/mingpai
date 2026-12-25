#pragma once
#include "b15_joint.hpp"
namespace mingju::regional::balance {
#include "csJoint.inc"
#include "scJoint.inc"
inline array<float, 8> jointPrediction(const View &v, const string &op) {
    if (op.compare(0, 5, "PLAY "))
        return {};
    int t = parse(op.substr(5));
    auto x = joint(v, t);
    auto z = v.lack[v.seat] < 0 ? utility<192>(x, csJoint) : utility<192>(x, scJoint);
    for (int i = 0; i < 6; i++)
        z[i] = 1.f / (1.f + std::exp(-z[i]));
    return z;
}
// Compare the probability of any realized deal-in with the old sum of
// opponent risks. Only the amount-risk term remains after an earlier loss.
inline float exposureAdjustment(bool sc, int mode, const array<float, 8> &y, float original, float high,
                                float paid, float value) {
    float delta = y[0] - original;
    float conditional = sc ? y[1] + 2 * y[2] : 5 * y[1];
    float extra = conditional - high;
    float cost = std::clamp(6 * y[6], 0.f, sc ? 24.f : 6.f);
    float damage = cost - original - high;
    float count = sc ? 4.6f : 2.5f;
    float penalty = (1 - paid) * count * delta + .5f * (extra + delta) + .5f * damage;
    if (mode >= 7) {
        float classified = delta + extra + (sc ? y[5] : 0.f);
        float correction = (1 - paid) * count * delta + classified;
        if (mode == 7)
            return correction;
        if (mode == 8)
            return correction + .5f * (1 - paid) * y[0];
        if (mode == 9)
            return .6f * correction + .4f * (y[0] + conditional);
    }
    if (mode == 1)
        return .5f * penalty;
    if (mode == 2)
        return penalty;
    if (mode == 3)
        return penalty + .7f * y[0] * (1 - paid);
    if (mode == 4)
        return penalty + .6f * cost;
    if (mode == 5)
        return .75f * penalty + .75f * (1 - paid) * y[0] * (1 - std::clamp(value * 3, 0.f, 1.f));
    if (mode == 6)
        return (1 - paid) * count * delta + .25f * (delta + extra) + .08f * y[4] + .5f * y[3];
    return 0;
}
} // namespace mingju::regional::balance

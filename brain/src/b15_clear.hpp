#pragma once
#include "b15_history_eval.hpp"
#include "b14.hpp"
namespace mingju::regional::balance {
// Compare forced discards while more than one tile of the missing suit
// is held. Future exposure is higher for isolated, unseen middle ranks.
inline Decision clearSuit(const View &v, int mode) {
    float best = -1e9f;
    string pick;
    for (const auto &a : v.legal) {
        if (a.compare(0, 5, "PLAY "))
            return b14(v);
        int t = parse(a.substr(5));
        if (t / 9 != v.lack[v.seat])
            return b14(v);
        auto z = updatedRisk(v, t, true);
        int n = 4 - v.visible[t] - v.hand[t];
        float middle = 1.f - std::abs(t % 9 - 4) * .25f;
        float next = .02f * n + .01f * middle;
        float cost = 3.f * z[0] + z[1] + 2 * z[2] + (n == 3 ? 1.5f * z[3] : 0);
        float u = 0;
        switch (mode) {
        case 1:
            u = next - cost - .15f * z[4];
            break;
        case 2:
            u = next + .04f * middle - .1f * cost;
            break;
        case 3:
            u = -cost - .5f * z[4];
            break;
        case 4:
            u = next - cost + .4f * z[4];
            break;
        case 5:
            u = -.03f * n - .3f * cost - .04f * middle;
            break;
        default:
            return b14(v);
        }
        if (u > best) {
            best = u;
            pick = a;
        }
    }
    return {pick, "比较清缺期间的放铳与杠碰风险"};
}
} // namespace mingju::regional::balance

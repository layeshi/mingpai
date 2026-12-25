#pragma once
#include "../lab/claim_reward/choice.hpp"
namespace mingju::regional::claim_reward {
#include "csHighClaim.inc"
inline bool enabled(const Balance &w) { return w[23] == 816; }
inline int group(int from, int to, double cross) {
    int k = 4;
    if (from == actor::Pass && to == actor::Chow)
        k = 0;
    if (from == actor::Pass && to == actor::Pung)
        k = 1;
    if (from == actor::Chow && to == actor::Pass)
        k = 2;
    if (from == actor::Pung && to == actor::Pass)
        k = 3;
    return 2 * k + (cross >= 7);
}
inline double value(int index) {
    if (index < 0 || index >= 10)
        throw std::logic_error("unknown high claim group");
    auto &q = csHighClaim[0][index];
    return .3 * q[0] + 1.05 * q[1] + 1.5 * q[2] + 4. * q[3] - 6. * q[4] - .6 * q[5] + 1.5 * q[7];
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    if (v.legal.size() == 1)
        return vector<string>(arms.size(), v.legal.front());
    auto m = reward_parts::moves(v, {selector(0), selector(1), selector(3), selector(5)});
    string pick = m[2];
    if (m[2] != m[3] && std::any_of(arms.begin(), arms.end(), [](auto &w) { return w[1] == 3; })) {
        array<string, 2> pair{m[2], m[3]};
        auto x = switching::encode(v, pair);
        float cross = threshold(v, pair, x);
        if (value(group(actor::kind(m[2]), actor::kind(m[3]), cross)) > .06)
            pick = m[3];
    }
    m[3] = pick;
    vector<string> out;
    for (auto &w : arms)
        out.push_back(m.at(w[1]));
    return out;
}
} // namespace mingju::regional::claim_reward

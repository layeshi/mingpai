#pragma once
#include "../../src/b15_reward_parts.hpp"
#include "../actor/returns.hpp"
#include "../switching/switch.hpp"
namespace mingju::regional::claim_reward {
inline Balance selector(int k) {
    Balance b{6, k};
    b[23] = 815;
    return b;
}
inline array<string, 2> alternatives(const View &v) {
    if (v.legal.size() == 1)
        return {v.legal[0], v.legal[0]};
    auto q = reward_parts::moves(v, {selector(3), selector(5)});
    if (q[0] != q[1] && (v.phase != "PLAY" || v.actor == v.seat || v.fan.total > 0))
        throw std::logic_error("changed outside claim");
    return {q[0], q[1]};
}
inline double threshold(const View &v, const array<string, 2> &moves, const switching::Input &x) {
    auto ref = actor::historical(v, 5);
    double q[2], high[2];
    for (int j = 0; j < 2; j++) {
        auto start = x.begin() + 256 * j;
        transition::Events p{};
        std::copy_n(start + 224, 8, p.begin());
        q[j] = transition::score(p, later::fixed, start[248], moves[j] == ref);
        high[j] = double(p[1]) + p[3];
    }
    if (high[1] <= high[0])
        throw std::logic_error("expected higher big-hand forecast");
    return 2.8 + (q[0] - q[1]) / (high[1] - high[0]);
}
} // namespace mingju::regional::claim_reward

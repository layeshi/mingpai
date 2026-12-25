#pragma once
#include "../lab/continue_win/input.hpp"
namespace mingju::regional::reward_parts {
inline bool enabled(const Balance &w) { return w[23] == 815; }
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    if (v.legal.size() == 1)
        return vector<string>(arms.size(), v.legal.front());
    auto base = later::fixed;
    auto anchor = base, high = base;
    anchor[1] = 0;
    high[3] = 1400;
    auto actions = transition::moves(v, {anchor, base, high});
    const int stage = std::find(v.legal.begin(), v.legal.end(), "HU") != v.legal.end()
                          ? 4
                          : (v.actor == v.seat ? 1 : 2);
    vector<string> result;
    for (auto &w : arms) {
        int k = w[1];
        if (k < 0 || k > 10)
            throw std::logic_error("invalid high reward mask");
        if (k < 3)
            result.push_back(actions[k]);
        else if (v.phase == "START")
            result.push_back(actions[0]);
        else
            result.push_back(actions[((k - 3) & stage) ? 2 : 1]);
    }
    return result;
}
} // namespace mingju::regional::reward_parts

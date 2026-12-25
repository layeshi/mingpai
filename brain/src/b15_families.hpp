#pragma once
#include "../lab/switching/switch.hpp"
namespace mingju::regional::families {
inline bool enabled(const Balance &w) { return w[23] == 812; }
inline int family(const string &move) {
    switch (actor::kind(move)) {
    case actor::Show:
    case actor::Win:
        return 3;
    case actor::Pung:
    case actor::Open:
    case actor::Replacement:
        return 2;
    case actor::Chow:
        return 1;
    default:
        return 0;
    }
}
inline vector<string> moves(const View &v, const vector<Balance> &arms) {
    auto first = switching::policy(v, false);
    vector<string> out(arms.size(), first);
    if (v.legal.size() == 1)
        return out;
    auto second = switching::policy(v, true);
    if (first == second)
        return out;
    int flag = 1 << std::max(family(first), family(second));
    for (size_t i = 0; i < arms.size(); i++) {
        int rule = arms[i][1];
        if (rule < 0 || rule > 15)
            throw std::logic_error("invalid action selector");
        if (rule & flag)
            out[i] = second;
    }
    return out;
}
} // namespace mingju::regional::families

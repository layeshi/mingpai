#pragma once
#include "../switching/switch.hpp"

namespace mingju::regional::prefix_value {
inline int group(const View &v, const string &base, const string &alt) {
    int x = actor::kind(base), y = actor::kind(alt);
    auto has = [&](int n) { return x == n || y == n; };
    bool open = !v.packs.empty();
    if (has(actor::Show))
        return 0;
    if (has(actor::Win))
        return 1;
    if (has(actor::Replacement) || has(actor::Open))
        return 2;
    if (has(actor::Chow))
        return 3 + open;
    if (has(actor::Pung))
        return 5 + open;
    if (x != actor::Play || y != actor::Play)
        throw std::logic_error("unknown divergence");
    bool chow = open && v.packs.front().type == 1 &&
                std::all_of(v.packs.begin(), v.packs.end(),
                            [&](auto &p) { return p.tile / 9 == v.packs.front().tile / 9; });
    return (!open ? 7 : chow ? 9 : 11) + (v.left[0] < 28);
}
inline string reference(const View &v, int model) {
    if (model == 14)
        return actor::historical(v, 3);
    if (model == 794)
        return switching::policy(v, true);
    throw std::logic_error("invalid model");
}
} // namespace mingju::regional::prefix_value

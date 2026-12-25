#pragma once
#include "../switching/switch.hpp"
#include "../../src/b15_paths.hpp"
namespace mingju::regional::ordinary {
inline bool committed(const View &v) {
    if (v.lack[v.seat] >= 0)
        return false;
    unsigned suits = 0;
    bool chow = false;
    for (auto &p : v.packs) {
        suits |= 1u << (p.tile / 9);
        chow |= p.type == 1;
    }
    return chow && __builtin_popcount(suits) > 1;
}
inline string play(const View &v, int k) {
    if (v.legal.size() == 1)
        return v.legal.front();
    switch (k) {
    case 0:
    case 1:
        return switching::policy(v, k == 1);
    case 2:
    case 3:
        return actor::historical(v, k);
    case 4:
        return balanceAction(v, paths::speed).action;
    default:
        throw std::logic_error("unknown ordinary strategy");
    }
}
} // namespace mingju::regional::ordinary

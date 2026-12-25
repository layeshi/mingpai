#pragma once
#include "../actor/returns.hpp"
#include "../switching/switch.hpp"
namespace mingju::regional::open_flush {
inline bool chow(const string &a) { return a.find("CHI ") == 0; }
inline bool opening(const View &v) {
    return v.lack[v.seat] < 0 && v.phase == "PLAY" && v.actor != v.seat && v.packs.empty() &&
           v.fan.total <= 0 && std::any_of(v.legal.begin(), v.legal.end(), chow);
}
inline bool continuing(const View &v) {
    if (v.lack[v.seat] >= 0 || v.packs.empty() || v.packs.front().type != 1 || v.fan.total > 0)
        return false;
    return std::all_of(v.packs.begin(), v.packs.end(),
                       [&](auto &p) { return p.tile / 9 == v.packs.front().tile / 9; });
}
} // namespace mingju::regional::open_flush

#pragma once
#include "../actor/returns.hpp"
#include "../../src/b15_transition.hpp"
namespace mingju::regional::pair_gate {
using Input = array<float, 512>;
inline int pairs(const View &v) {
    int n = 0;
    for (int k : v.hand)
        n += k / 2;
    return n;
}
inline bool eligible(const View &v, const string &base) {
    return v.lack[v.seat] < 0 && v.phase == "PLAY" && v.actor != v.seat && v.packs.empty() &&
           !v.fan.total && v.hand.at(v.tile) == 2 && (base == "PENG" || base == "PASS") &&
           std::find(v.legal.begin(), v.legal.end(), "PENG") != v.legal.end() && pairs(v) >= 3;
}
inline Input encode(const View &v, const string &base) {
    if (!eligible(v, base))
        throw std::logic_error("expected closed pair choice");
    Input x{};
    auto rows = actor::Observation(v).choices();
    int i = 0;
    for (string move : {"PASS", "PENG"}) {
        auto &row = rows.at(actor::indexOf(v, move));
        for (float z : row)
            x.at(i++) = z;
        for (int version : {794, 810})
            for (float z : transition::estimate(row, version))
                x.at(i++) = z;
    }
    if (i != 480)
        throw std::logic_error("action width");
    int by[3]{}, n = pairs(v);
    for (int t = 0; t < 27; t++) {
        auto h = v.hand[t];
        if (h == 0)
            continue;
        int live = 4 - h - v.visible[t];
        by[t / 9] += h;
        x[480 + (h - 1) * 4 + live]++;
        x[496 + (h - 1)] += t % 3 == 1;
    }
    i = 500;
    for (float z : {float(n), float(n == 3), float(n == 4), float(n == 5), float(n == 6),
                    float(*std::max_element(by, by + 3)), float(by[v.tile / 9]),
                    float(v.tile % 3 == 1), float(v.left[0]) / 54, float(v.left[0] <= 12),
                    float(v.visible[v.tile] == 1), float(base == "PENG")})
        x.at(i++) = z;
    return x;
}
} // namespace mingju::regional::pair_gate

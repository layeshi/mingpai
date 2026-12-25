#pragma once
#include "../continue_win/input.hpp"
namespace mingju::regional::switching {
inline string policy(const View &v, bool defensive) {
    if (v.legal.size() == 1)
        return v.legal.front();
    return defensive ? balanceAction(v, later::fixed).action : actor::historical(v, 5);
}
using Input = array<float, 512>;
inline Input encode(const View &v, const array<string, 2> &moves) {
    auto rows = actor::Observation(v).choices();
    Input x{};
    for (size_t i = 0; i < 2; i++) {
        auto pos = std::find(v.legal.begin(), v.legal.end(), moves[i]) - v.legal.begin();
        const auto &a = rows.at(pos);
        std::copy(a.begin(), a.end(), x.begin() + 256 * i);
        int j = 256 * i + 224;
        for (int model : {794, 805, 810}) {
            auto p = transition::estimate(a, model);
            for (float f : p)
                x.at(j++) = f;
        }
        auto u = actor::forward(a, 785);
        for (float f : u)
            x.at(j++) = f;
    }
    return x;
}
} // namespace mingju::regional::switching

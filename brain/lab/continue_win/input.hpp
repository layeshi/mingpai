#pragma once
#include "../../src/b15_accept.hpp"
#include "../../src/b15_transition.hpp"
namespace mingju::regional::later {
inline constexpr Balance fixed{6, 1, 100, 280, 400, 40, 0, 100, 4, 10, 0, 0,
                               0, 0, 0,   0,   0,   0,  0, 0,   0, 0,  0, 794};
using Input = array<float, 288>;
inline Input encode(const View &v) {
    if (!accept::offered(v))
        throw std::logic_error("not a winning offer");
    auto x = accept::encode(v);
    Input row{};
    std::copy(x.begin(), x.end(), row.begin());
    int j = 256;
    auto rows = actor::Observation(v).choices();
    for (string reply : {"HU", "PASS"}) {
        auto i = std::find(v.legal.begin(), v.legal.end(), reply) - v.legal.begin();
        const auto &a = rows.at(i);
        auto p = transition::estimate(a, 794);
        for (float z : p)
            row.at(j++) = z;
        row.at(j++) = actor::forward(a, 785)[0];
        row.at(j++) = transition::score(p, fixed, 0, false);
    }
    auto m = waits::State(v.hand, v.packs).masks();
    plans::Supply pool(v);
    float hit = 0;
    for (int t = 0; t < 27; t++)
        hit += pool.draw[t] * (t % 9 % 4 == v.seat);
    row.at(j++) = hit;
    for (unsigned bits : {m.win, m.high}) {
        float outside = 0, odd = 0, eye = 0, threat = 0;
        for (; bits; bits &= bits - 1) {
            int t = __builtin_ctz(bits);
            if (!pool.n[t])
                continue;
            outside += pool.draw[t] * (t != v.tile);
            odd += pool.draw[t] * (v.hand[t] == 1);
            eye += pool.draw[t] * (t % 3 == 1);
            threat += pool.draw[t] * pool.risk[t];
        }
        for (float z : {outside, odd, eye, threat})
            row.at(j++) = z;
    }
    for (float z : {v.left[0] / 54.f, v.packs.size() / 4.f, v.legal.size() / 6.f})
        row.at(j++) = z;
    if (j != 288)
        throw std::logic_error("win features");
    return row;
}
} // namespace mingju::regional::later

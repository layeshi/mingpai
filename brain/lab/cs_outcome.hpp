#pragma once
#include "regional.hpp"
namespace mingju::regional::sampled {
// Strip Changsha bird multipliers to reduce label variance. Full payment
// and the original rule engine are used in every scored comparison.
using Outcome = std::array<float, 8>;
inline Outcome utility(const regional::Table &g, int seat) {
    Outcome y{};
    for (const auto &p : g.transfers()) {
        if (p.reason == "SHOW") continue;
        int value = p.beforeBirds();
        y[0] += value * ((p.to == seat) - (p.from == seat));
        if (p.to == seat) {
            y[1] = 1;
            y[2] = p.big;
            y[5] = p.reason == "SELF";
            y[6] = y[5] * y[2];
        } else if (p.from == seat && p.reason != "SELF") {
            y[3] = 1;
            y[4] += value;
        } else if (p.from == seat) y[7] = 1;
    }
    return y;
}
inline Replies opponents(const regional::Table &g, int seat) {
    Replies a;
    for (int i = 0; i < 4; i++)
        if (i != seat)
            a[i] = choose(g.view(i), -1).action;
    return a;
}
} // namespace mingju::regional::sampled

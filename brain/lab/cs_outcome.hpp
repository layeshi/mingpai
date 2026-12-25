#pragma once
#include "regional.hpp"
namespace mingju::regional::sampled {
// Strip Changsha bird multipliers to reduce label variance. Full payment
// and the original rule engine are used in every scored comparison.
using Outcome = std::array<float, 8>;
inline Outcome utility(const regional::Table &g, int seat) {
    int bonus = 1, winner = -1;
    if (!g.events().empty())
        for (auto &p : g.transfers())
            if (p.reason == "HU" || p.reason == "ROB" || p.reason == "SELF")
                winner = p.to;
    for (auto &event : g.events())
        if (event.find("BIRD ") == 0)
            bonus += (parse(event.substr(5, 2)) % 9 % 4 == winner) +
                     (parse(event.substr(8, 2)) % 9 % 4 == winner);
    int net = 0;
    for (auto &p : g.transfers())
        if (p.reason != "SHOW")
            net += p.amount * ((p.to == seat) - (p.from == seat));
    Outcome y{};
    y[0] = float(net) / bonus;
    for (auto &p : g.transfers())
        if (p.reason != "SHOW") {
            if (p.to == seat) {
                y[1] = 1;
                y[2] = p.amount >= 6;
                y[5] = p.reason == "SELF";
                y[6] = y[5] * y[2];
            } else if (p.from == seat && p.reason != "SELF") {
                y[3] = 1;
                y[4] = float(p.amount) / bonus;
            } else if (p.from == seat)
                y[7] = 1;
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

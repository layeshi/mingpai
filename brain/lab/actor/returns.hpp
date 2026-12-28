#pragma once
#include "pool.hpp"
#include "../../src/b15_legal.hpp"
#include "../cs_outcome.hpp"
#include <random>
namespace mingju::regional::actor {
using Events = array<float, 8>;
inline Events classify(const Table &g, int seat) {
    if (!g.done() || std::accumulate(g.scores().begin(), g.scores().end(), 0))
        throw std::logic_error("invalid settlement");
    auto y = sampled::utility(g, seat);
    Events r{};
    if (y[1])
        r[2 * int(y[5]) + int(y[2])] = 1;
    // These eight labels describe event types, not fixed monetary values.
    bool big = false;
    for (const auto &p : g.transfers())
        if (p.from == seat && p.big) big = true;
    if (y[3]) r[4 + int(big)] = 1;
    if (y[7]) r[6 + int(big)] = 1;
    if (std::accumulate(r.begin(), r.end(), 0.f) > 1)
        throw std::logic_error("incomplete settlement");
    return r;
}
inline Seats lineup(int seed) {
    std::mt19937 gen(seed + 71953);
    Seats policies{};
    int seat = seed % 4;
    if (gen() % 10 >= 7) {
        int s = (seat + 1 + gen() % 3) % 4;
        policies[s] = 1 + gen() % 5;
    }
    policies[seat] = 5;
    return policies;
}
inline Replies responses(const Table &g, const Seats &players) {
    Replies r;
    for (int s = 0; s < 4; s++)
        r[s] = historical(g.view(s), players[s]);
    return r;
}
inline size_t indexOf(const View &v, const string &a) {
    auto p = std::find(v.legal.begin(), v.legal.end(), a);
    if (p == v.legal.end())
        throw std::logic_error("teacher action");
    return p - v.legal.begin();
}
} // namespace mingju::regional::actor

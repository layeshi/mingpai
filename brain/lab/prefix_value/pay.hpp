#pragma once
#include "../actor/returns.hpp"
#include "../switching/switch.hpp"
#include "practice.hpp"
#include <chrono>
#include <fstream>
using namespace mingju;
using namespace mingju::regional;
namespace {
using Game = regional::Table;
using Clock = std::chrono::steady_clock;
using Pay = array<int, 16>;
void guard(Clock::time_point start) {
    if (Clock::now() - start >= std::chrono::milliseconds(500))
        throw std::runtime_error("decision timeout");
}
Pay end(const Game &g, const View &v, int seat, const string &op) {
    auto y = sampled::utility(g, seat);
    int cost = 0, credit = 0, selfPaid = 0, bonus = 0;
    for (auto &p : g.transfers()) {
        if (p.reason == "SHOW")
            bonus += p.amount * ((p.to == seat) - (p.from == seat));
        else if (p.to == seat)
            credit += p.amount;
        else if (p.from == seat) {
            if (p.reason == "SELF")
                selfPaid += p.amount;
            else
                cost += p.amount;
        }
    }
    if (g.scores()[seat] != credit + bonus - cost - selfPaid)
        throw std::logic_error("sum");
    int flush = 0;
    if (y[2]) {
        auto h = v.hand;
        if (v.actor != seat)
            ++h[v.tile];
        int mask = 0;
        for (int t = 0; t < 27; t++)
            if (h[t])
                mask |= 1 << (t / 9);
        for (auto &p : v.packs)
            mask |= 1 << (p.tile / 9);
        flush = __builtin_popcount(mask) == 1;
        if (op != "HU" || points(h, v.packs, -1) != 6)
            throw std::logic_error("high");
    }
    int ron = y[2] - y[6];
    int chow = !v.packs.empty() && v.packs.front().type == 1;
    return {g.scores()[seat],
            int(y[0]),
            int(y[1]),
            int(y[2]),
            int(y[3]),
            cost,
            ron,
            int(y[6]),
            int(y[5]),
            int(y[4] == 1),
            int(y[4] == 6),
            flush * ron,
            flush * ron * chow,
            credit,
            selfPaid,
            bonus};
}
} // namespace

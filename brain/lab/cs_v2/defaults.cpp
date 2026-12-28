// Swap only the first B11 in the arena's default roster, on the cs-v2 judge.
// Rotate the entire roster so opponents retain their relative positions.
#include "policy.hpp"
#include "attack.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace mingju;
using namespace mingju::regional;

namespace {
Decision chooseSeat(const View &v, int position, bool cs2) {
    if (position == 0 && cs2)
        return gold::play(v);
    if (position == 2)
        return choose(v, v.lack[v.seat]);
    return attack(v, false, v.lack[v.seat], position != 1);
}

void play(int seed, int seat, bool cs2) {
    regional::Table g(false, shuffleWall(108, seed), Changsha::Gold);
    long long peak = 0;
    int choices = 0, generic = 0, numeric = 0;
    for (int step = 0; !g.done(); ++step) {
        if (step >= 350)
            throw std::runtime_error("incomplete game");
        Replies r;
        for (int s = 0; s < 4; ++s) {
            auto v = g.view(s);
            auto start = Clock::now();
            auto d = chooseSeat(v, (s + 4 - seat) % 4, cs2);
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
            if (us >= 500000)
                throw std::runtime_error("decision timeout");
            if (s == seat && v.legal.size() > 1) {
                peak = std::max<long long>(peak, us);
                ++choices;
                generic += d.reason == "按长沙新版对局估计净分、和牌机会和放铳风险";
                numeric += d.reason.find("结构向听 ") != string::npos;
            }
            r[s] = d.action;
        }
        g.advance(r);
    }
    Seats ledger{};
    bool win = false, high = false;
    int cost = 0;
    for (const auto &p : g.transfers()) {
        ledger[p.from] -= p.amount;
        ledger[p.to] += p.amount;
        if (p.reason == "SHOW")
            continue;
        if (p.to == seat) {
            win = true;
            high |= p.big;
        }
        if (p.from == seat && p.reason != "SELF")
            cost += p.amount;
    }
    if (ledger != g.scores())
        throw std::runtime_error("ledger mismatch");
    std::cout << seed << '\t' << seat << '\t' << cs2 << '\t' << ledger[seat] << '\t' << win << '\t'
              << (cost > 0) << '\t' << cost << '\t' << high << '\t' << choices << '\t' << generic << '\t'
              << numeric << '\t' << peak << '\n';
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    int start = std::stoi(argv[1]), count = std::stoi(argv[2]);
    if (start < 212000000 || count < 1 || count > 4096 || start > 212004096 - count)
        return 2;
    for (int i = start; i < start + count; ++i)
        for (int seat = 0; seat < 4; ++seat)
            for (bool cs2 : {false, true})
                play(i, seat, cs2);
}

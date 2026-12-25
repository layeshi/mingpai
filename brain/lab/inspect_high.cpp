// Replay already scored Changsha wins. Labels never enter the decision function.
#include "b14.hpp"
#include "b15.hpp"
#include "practice.hpp"
#include "regional.hpp"
#include <algorithm>
#include <iostream>
#include <chrono>
#include "continue_win/input.hpp"
#include <stdexcept>
using namespace mingju;
using namespace mingju::regional;
int main() {
    constexpr Balance parent{6, 1, 85, 165, 300, 25, 120, 0, 0, 0, 0, 0,
                             0, 0, 0,  0,   0,   0,  0,   0, 0, 0, 0, 632};
    int seed, s, which, score, self;
    while (std::cin >> seed >> s >> which >> score >> self) {
        if (seed < 180000000 || seed >= 200000000 || s < 0 || s >= 4 ||
            (which != 14 && which != 15 && which != 762 && which != 794))
            return 2;
        regional::Table g(false, shuffleWall(108, seed));
        auto start = g.view(s);
        int pairs = 0;
        for (int i = 0; i < 27; i++)
            pairs += start.hand[i] >= 2;
        int draws = 0, first = 0, steps = 0;
        while (!g.done()) {
            if (++steps > 350)
                return 2;
            auto v = g.view(s);
            draws += v.actor == s && v.phase == "DRAW";
            if (!first && !v.packs.empty())
                first = v.packs.front().type;
            Replies r;
            for (int i = 0; i < 4; i++) {
                auto startTime = std::chrono::steady_clock::now();
                r[i] = (i != s        ? choose(g.view(i), -1)
                        : which == 14 ? b14(v)
                        : which == 762 ? balanceAction(v, actor::routes)
                                      : balanceAction(v, which == 794 ? later::fixed : parent))
                           .action;
                if (std::chrono::steady_clock::now() - startTime >= std::chrono::milliseconds(500))
                    throw std::runtime_error("decision timeout");
            }
            g.advance(r);
            if (!g.done())
                continue;
            if (g.scores()[s] != score || r[s] != "HU" || v.fan.total != 6 ||
                self != (v.actor == s) || g.transfers().empty() || g.transfers().back().to != s)
                throw std::logic_error("inconsistent replay");
            auto h = v.hand;
            if (!self)
                ++h[v.tile];
            bool seven = v.packs.empty(), pung = true;
            int suits = 0, eye = -1;
            for (int i = 0; i < 27; i++)
                if (h[i]) {
                    suits |= 1 << (i / 9);
                    seven &= h[i] % 2 == 0;
                    if (h[i] == 2 && eye < 0)
                        eye = i;
                    else if (h[i] != 3)
                        pung = false;
                }
            for (auto &p : v.packs) {
                suits |= 1 << (p.tile / 9);
                pung &= p.type != 1;
            }
            int mask = 4 * ((suits & (suits - 1)) == 0) + 2 * seven + pung;
            if (!mask || points(h, v.packs, -1) != 6)
                throw std::logic_error("unclassified");
            std::cout << seed << " " << s << " " << which << " " << self << " " << pairs << " "
                      << mask << " " << draws << " " << first << " " << v.packs.size() << " "
                      << (pung && v.tile == eye) << " " << (v.tile % 3 == 1) << "\n";
        }
    }
    return std::cin.eof() ? 0 : 2;
}

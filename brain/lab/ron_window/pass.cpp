#include "../switching/switch.hpp"
#include "../cs_outcome.hpp"
#include "practice.hpp"
#include <chrono>
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
namespace {
void replay(int seed) {
    int seat = seed % 4;
    regional::Table g(false, shuffleWall(108, seed));
    int offers = 0, declines = 0, first = -1, forced = 0, won = 0, shown = 0;
    while (!g.done()) {
        auto start = std::chrono::steady_clock::now();
        auto v = g.view(seat);
        auto r = sampled::opponents(g, seat);
        r[seat] = switching::policy(v, false);
        if (std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(500))
            throw std::runtime_error("decision timeout");
        if (v.actor != seat && v.fan.total == 6 && (v.phase == "PLAY" || v.phase == "ROB")) {
            offers++;
            if (r[seat] != "HU") {
                declines++;
                if (first < 0) {
                    first = v.left[0];
                    shown = g.scores()[seat];
                    auto copy = g;
                    auto q = r;
                    q[seat] = "HU";
                    copy.advance(q);
                    if (!copy.done())
                        throw std::logic_error("not terminal");
                    forced = copy.scores()[seat];
                    won = sampled::utility(copy, seat)[2];
                }
            }
        }
        g.advance(r);
    }
    auto y = sampled::utility(g, seat);
    if (first < 0)
        throw std::logic_error("decline missing");
    std::cout << seed << " " << seat << " " << offers << " " << declines << " " << first << " "
              << shown << " " << forced << " " << won << " " << g.scores()[seat] << " " << y[1]
              << " " << y[2] - y[6] << " " << y[6] << " " << y[3] << "\n";
}
} // namespace
int main() {
    int seed;
    while (std::cin >> seed) {
        if (seed < 157261000 || seed >= 157326536)
            return 2;
        replay(seed);
    }
}

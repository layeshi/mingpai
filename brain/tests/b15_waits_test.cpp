#include "../src/b15_waits.hpp"
#include "practice.hpp"
#include <iostream>
#include <stdexcept>
using namespace mingju;
using namespace mingju::regional;
// Exercise chow restrictions, the 2/5/8 eye, exposed flushes and
// even quads in seven pairs, even if absent in the sampled trajectories.
void fixture(vector<int> cards, vector<Pack> packs, int tile, int expected) {
    Counts h{};
    for (int t : cards)
        ++h.at(t);
    auto m = waits::State(h, packs).masks();
    ++h[tile];
    if (points(h, packs, -1) != expected || bool(m.win & (1u << tile)) != (expected > 0) ||
        bool(m.high & (1u << tile)) != (expected == 6))
        throw std::logic_error("fixed wait");
}
int main() {
    fixture({0, 0, 0, 0, 3, 3, 10, 10, 14, 14, 19, 19, 26}, {}, 26, 6);
    fixture({0, 0, 0, 10, 10, 10, 20, 20, 20, 24}, {{1, 4, 1}}, 24, 0);
    fixture({0, 0, 0, 10, 10, 10, 20, 20, 20, 25}, {{1, 4, 1}}, 25, 1);
    fixture({0, 0, 0, 10, 10, 10, 20, 20, 20, 24}, {{3, 4, 1}}, 24, 6);
    fixture({0, 1, 2, 3, 4, 5, 6, 7, 8, 0}, {{1, 4, 1}}, 0, 6);

    long cases = 0, wins = 0, big = 0;
    for (int seed = 5100; seed < 5228; seed++) {
        regional::Table g(false, shuffleWall(108, seed));
        while (!g.done()) {
            Replies r;
            for (int j = 0; j < 4; j++) {
                auto v = g.view(j);
                r[j] = choose(v, -1).action;
                if (v.seat != v.actor || (v.phase != "DRAW" && v.phase != "DISCARD"))
                    continue;
                auto h = v.hand;
                for (int t = 0; t < 27; t++)
                    if (h[t]) {
                        auto s = waits::State(h, v.packs);
                        s.change(t, -1);
                        auto mask = s.masks();
                        --h[t];
                        for (int k = 0; k < 27; k++)
                            if (h[k] < 4) {
                                ++h[k];
                                int q = points(h, v.packs, -1);
                                --h[k];
                                if (bool(mask.win & (1u << k)) != (q > 0) ||
                                    bool(mask.high & (1u << k)) != (q == 6))
                                    throw std::logic_error("Changsha wait mismatch");
                                ++cases;
                                wins += q > 0;
                                big += q == 6;
                            }
                        ++h[t];
                    }
            }
            g.advance(r);
        }
    }
    if (!big || wins <= big)
        throw std::logic_error("incomplete coverage");
    std::cout << cases << " tiles, " << wins << " wins, " << big << " high\n";
}

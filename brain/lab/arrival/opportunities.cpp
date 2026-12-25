#include "../../src/b15_arrival.hpp"
#include "../cs_outcome.hpp"
#include "practice.hpp"
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    int first = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (first < 153510000 || n < 1 || first > 153514096 - n)
        return 2;
    vector<Balance> arms(8);
    for (auto &w : arms)
        for (auto &x : w)
            if (!(std::cin >> x))
                return 3;
    for (int seed = first; seed < first + n; seed++) {
        int seat = seed % 4;
        regional::Table g(false, shuffleWall(108, seed));
        int count = 0, ready = 0, multiple = 0, high = 0;
        array<int, 8> changed{};
        while (!g.done()) {
            auto v = g.view(seat);
            auto r = sampled::opponents(g, seat);
            r[seat] = actor::historical(v, 5);
            if (v.legal.size() >= 2 && r[seat].find("PLAY ") == 0 && v.left[0] > 0 &&
                v.fan.total <= 0) {
                count++;
                int ways = 0;
                bool chosen = false, big = false;
                unsigned pool = 0;
                for (int t = 0; t < 27; t++)
                    if (v.hand[t] + v.visible[t] < 4)
                        pool |= 1u << t;
                for (auto &op : v.legal)
                    if (op.find("PLAY ") == 0) {
                        auto h = v.hand;
                        --h.at(parse(op.substr(5)));
                        auto mask = waits::State(h, v.packs).masks();
                        if (mask.win & pool) {
                            ways++;
                            big |= bool(mask.high & pool);
                            chosen |= op == r[seat];
                        }
                    }
                ready += chosen;
                if (chosen && ways >= 2) {
                    multiple++;
                    high += big;
                    auto proposed = arrival::moves(v, arms);
                    for (int i = 0; i < 8; i++)
                        changed[i] += proposed[i] != r[seat];
                }
            }
            g.advance(r);
        }
        if (changed[0] || changed[2] > high || changed[3] > multiple - high)
            return 4;
        std::cout << seed << " " << count << " " << ready << " " << multiple << " " << high;
        for (int q : changed)
            std::cout << " " << q;
        std::cout << "\n";
    }
}

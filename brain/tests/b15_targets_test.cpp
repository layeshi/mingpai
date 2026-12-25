#include "../src/b15_targets.hpp"
#include "../src/b15_pursuit.hpp"
#include "practice.hpp"
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
int main() {
    long long checks = 0, hits = 0;
    for (int seed = 134900000; seed < 134900128; seed++) {
        int seat = seed % 4;
        regional::Table g(false, shuffleWall(108, seed));
        while (!g.done()) {
            Replies r;
            for (int s = 0; s < 4; s++) {
                auto v = g.view(s);
                r[s] = s == seat ? balanceAction(v, balance::pursuit::regular).action
                                 : choose(v, -1).action;
                if (s != seat || r[s].find("PLAY ") != 0)
                    continue;
                plans::Supply pool(v);
                for (auto &a : v.legal)
                    if (a.find("PLAY ") == 0) {
                        auto h = v.hand;
                        --h[parse(a.substr(5))];
                        auto z = targets::estimate(h, v.packs, pool);
                        unsigned mask = 0;
                        for (int t = 0; t < 27; t++)
                            if (pool.n[t]) {
                                ++h[t];
                                if (points(h, v.packs, -1) >= 6)
                                    mask |= 1u << t;
                                --h[t];
                                ++checks;
                            }
                        hits += __builtin_popcount(mask);
                        if (mask != z.oneAway()) {
                            std::cerr << seed << " " << mask << " " << z.oneAway() << " "
                                      << v.packs.size() << " " << a << std::endl;
                            throw std::logic_error("bad sets");
                        }
                    }
            }
            g.advance(r);
        }
    }
    if (checks < 5000 || hits < 10)
        throw std::logic_error("low coverage");
    std::cout << checks << " " << hits << "\n";
}

#include "../../src/b15_compound.hpp"
#include "practice.hpp"
#include <fstream>
#include <iostream>
using namespace mingju;
using namespace mingju::regional;
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream out(argv[2], std::ios::binary);
    compound::Input x{};
    array<float, 40> rest{};
    while (in.read(reinterpret_cast<char *>(&x), sizeof(x))) {
        if (!in.read(reinterpret_cast<char *>(&rest), sizeof(rest)))
            return 2;
        auto y = compound::estimate(x);
        out.write(reinterpret_cast<const char *>(&y), sizeof(y));
    }
    if (!in.eof() || !out.good())
        return 2;
    for (int k : {2, 3}) {
        Balance w{6, k};
        w[23] = 813;
        int offered = 0, made = 0;
        for (int seed = 155050000; seed < 155050256; seed++) {
            int seat = seed % 4;
            regional::Table g(false, shuffleWall(108, seed));
            while (!g.done()) {
                auto v = g.view(seat);
                auto r = sampled::opponents(g, seat);
                auto plan = compound::plans(v, {w}).front();
                r[seat] = plan.reply;
                g.advance(r);
                if (!compound::eligible(v) || !balance::width::call(plan.reply))
                    continue;
                offered++;
                if (!g.done()) {
                    auto u = g.view(seat);
                    if (u.actor == seat && u.phase == "DISCARD") {
                        made++;
                        if (balanceAction(u, w).action != plan.discard)
                            throw std::logic_error("different actual discard");
                    }
                }
            }
        }
        if (!made)
            return 2;
        std::cout << k << " " << offered << " " << made << "\n";
    }
}
